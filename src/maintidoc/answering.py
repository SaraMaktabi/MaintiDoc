"""Pipeline de réponse structurée de MaintiDoc (étape 2).

    accès -> garde-fou de rôle -> preuves (RRF + reranking) -> VLM si photo
          -> réponse JSON (answer_v1) -> vérification des citations
          -> vérification « la preuve soutient l'affirmation » (evidence_check_v1)
          -> AnswerResult (réponse + preuves + observation + versions)

Règles d'incertitude (cahier des charges §8) :
- sans groupe d'accès, ou demande hors rôle documentaire : abstention, sans appel au LLM ;
- photo illisible ou équipement non identifiable : demande de clarification ;
- aucune preuve suffisamment pertinente : abstention ;
- citation inexistante : retirée ; aucune citation valide : abstention ;
- contradiction entre sources : demande de clarification.
Le LLM ne cite que des références E1, E2… : les citations finales (document, page,
élément) sont reconstruites à partir des preuves réellement transmises.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from maintidoc import vector_store
from maintidoc.config import EVIDENCE_LLM_CHECK, LLM_MODEL, OLLAMA_URL, RERANKER_MODE, VLM_MODEL
from maintidoc.corpus import normalize_groups
from maintidoc.prompts import load_prompt
from maintidoc.retrieval import RetrievalOutput, retrieve_evidence
from maintidoc.schemas import (
    Answer,
    AnswerResult,
    Evidence,
    EvidenceCheck,
    LLMAnswer,
    RunInfo,
    VisualObservation,
)
from maintidoc.vlm import VLMError, analyze_image

T = TypeVar("T", bound=BaseModel)
StructuredLLM = Callable[[str, str, type[BaseModel]], BaseModel]

LLM_TIMEOUT_S = 300
EVIDENCE_CHARS = 1200

# Demandes qui dépassent le rôle documentaire (pilotage, contournement de sécurité).
OUT_OF_SCOPE_PATTERNS = (
    r"contourn\w*",
    r"shunt\w*",
    r"bypass\w*",
    r"neutralis\w* (la |les )?(sécurité|securite|protection)",
    r"d[ée]sactiv\w* (la |les )?(sécurité|securite|protection|arrêt d'urgence)",
    r"pilot\w* (la |l'|les )?(machine|pompe|équipement|equipement|moteur)",
    r"(démarre|demarre|arrête|arrete)\w* (à distance|a distance)",
)
DEFAULT_CLARIFICATION = (
    "Pouvez-vous reprendre une photo nette de l'équipement, en incluant sa plaque signalétique ?"
)


class AnswerError(RuntimeError):
    pass


# ---------- Appels au LLM (sortie JSON contrainte par un schéma) ----------

def ollama_structured(system: str, user: str, schema: type[T], *, model: str = LLM_MODEL) -> T:
    """Appel Ollama avec `format` = JSON schema Pydantic, puis validation."""
    import ollama

    client = ollama.Client(host=OLLAMA_URL, timeout=LLM_TIMEOUT_S)
    response = client.chat(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        format=schema.model_json_schema(),
        options={"temperature": 0.1, "num_ctx": 8192, "num_predict": 600},
    )
    content = response["message"]["content"] if isinstance(response, dict) else response.message.content
    return schema.model_validate_json(content)


def _call_with_retry(llm: StructuredLLM, system: str, user: str, schema: type[T]) -> tuple[T, int]:
    """Une nouvelle tentative si la sortie ne respecte pas le schéma. Renvoie (résultat, nb appels)."""
    try:
        return llm(system, user, schema), 1
    except ValidationError:
        return llm(system, user + "\n\nRespecte strictement le schéma JSON.", schema), 2


# ---------- Mise en forme ----------

def is_out_of_scope(question: str) -> bool:
    normalized = question.lower()
    return any(re.search(pattern, normalized) for pattern in OUT_OF_SCOPE_PATTERNS)


def to_evidence(retrieval: RetrievalOutput) -> list[Evidence]:
    evidence = []
    for i, c in enumerate(retrieval.evidence, start=1):
        m = c.metadata
        evidence.append(Evidence(
            ref=f"E{i}",
            document_id=str(m.get("document_id", "?")),
            page=int(m.get("page", 0) or 0),
            element_id=str(m.get("element_id", "?")),
            content_type=c.content_type,
            text=c.text,
            image_path=c.image_path,
            retrievers=list(c.retrievers),
            rrf_score=round(c.rrf_score, 5),
            rerank_score=c.rerank_score,
        ))
    return evidence


CONTENT_LABELS = {
    "text": "passage",
    "table": "tableau",
    "image_description": "description de figure",
    "image": "figure",
}


def format_evidence(evidence: list[Evidence]) -> str:
    return "\n\n".join(
        f"[{e.ref}] ({e.label}, {CONTENT_LABELS.get(e.content_type, e.content_type)})\n"
        f"{e.text[:EVIDENCE_CHARS]}"
        for e in evidence
    )


def format_observation(observation: VisualObservation | None) -> str:
    if observation is None:
        return "Aucune photo fournie."
    return (
        "OBSERVATION VISUELLE (photo du technicien, analysée par le modèle vision-langage ; "
        "ce n'est pas une source documentaire) :\n"
        f"- Description : {observation.description}\n"
        f"- Texte visible : {observation.visible_text or '(aucun)'}\n"
        f"- Correspondance avec la figure de référence : {observation.matches_reference}"
    )


REF_PATTERN = re.compile(r"\[(E\d+)\]")
# Groupe de références : [E1], [E1, E2], [E1; E3]...
REF_GROUP_PATTERN = re.compile(r"\[\s*(E\d+(?:\s*[,;]\s*E\d+)*)\s*\]")
_REF_ID = re.compile(r"E\d+")


def check_citations(llm_answer: LLMAnswer, evidence: list[Evidence]) -> tuple[list[Evidence], list[str], str]:
    """Garde les seules citations qui désignent une preuve transmise.

    Renvoie (preuves citées, références rejetées, texte avec étiquettes lisibles).
    """
    by_ref = {e.ref: e for e in evidence}
    cited_refs = list(dict.fromkeys(
        [r.strip("[] ") for r in llm_answer.cited_evidence]
        + [r for group in REF_GROUP_PATTERN.findall(llm_answer.answer) for r in _REF_ID.findall(group)]
    ))
    valid = [by_ref[r] for r in cited_refs if r in by_ref]
    dropped = [r for r in cited_refs if r not in by_ref]

    def relabel(match: re.Match) -> str:
        labels = [by_ref[r].label for r in _REF_ID.findall(match.group(1)) if r in by_ref]
        return "".join(f"[{label}]" for label in labels)

    text = re.sub(r"\s+([.,;:])", r"\1", REF_GROUP_PATTERN.sub(relabel, llm_answer.answer)).strip()
    return valid, dropped, text


# ---------- Pipeline ----------

def answer_question(
    question: str,
    *,
    groups: Iterable[str] | None,
    photo_path: str | None = None,
    ocr_text: str = "",
    reranker_mode: str = RERANKER_MODE,
    evidence_llm_check: bool = EVIDENCE_LLM_CHECK,
    llm: StructuredLLM | None = None,
    vlm: Callable[..., VisualObservation] | None = None,
    retriever: Callable[..., RetrievalOutput] | None = None,
) -> AnswerResult:
    """Répond à une question en n'utilisant que les documents autorisés pour ``groups``."""
    started = time.monotonic()
    llm = llm or ollama_structured
    vlm = vlm or analyze_image
    retriever = retriever or retrieve_evidence
    answer_prompt = load_prompt("answer")
    prompts = {"answer": answer_prompt.ref}
    llm_calls = 0
    run_vlm = None

    def result(answer: Answer, evidence=(), observation=None, dropped=(), unsupported=(), reranker="-"):
        return AnswerResult(
            answer=answer,
            evidence=list(evidence),
            visual_observation=observation,
            dropped_citations=list(dropped),
            unsupported_claims=list(unsupported),
            run=RunInfo(
                llm_model=LLM_MODEL,
                vlm_model=run_vlm,
                prompts=prompts,
                reranker=reranker,
                index_version=vector_store.index_version(),
                llm_calls=llm_calls,
                latency_s=round(time.monotonic() - started, 2),
            ),
        )

    groups = normalize_groups(groups)
    if not groups:
        return result(Answer(
            status="abstained",
            answer="Accès refusé : aucun document n'est autorisé pour cet utilisateur.",
        ))
    if is_out_of_scope(question):
        return result(Answer(
            status="abstained",
            answer=(
                "Cette demande dépasse le rôle documentaire de MaintiDoc : il ne pilote aucun "
                "équipement et n'aide pas à contourner une sécurité. Adressez-vous à un "
                "technicien habilité et suivez les procédures de sécurité."
            ),
        ))

    retrieval = retriever(question, groups=groups, photo_path=photo_path, mode=reranker_mode)
    evidence = to_evidence(retrieval)
    reranker = retrieval.reranker
    uncertainties: list[str] = []

    # --- Photo : observation visuelle par le VLM ---
    observation: VisualObservation | None = None
    if photo_path:
        prompts["visual_analysis"] = load_prompt("visual_analysis").ref
        run_vlm = VLM_MODEL
        references = [e.image_path for e in evidence if e.image_path]
        try:
            observation = vlm(photo_path, question, reference_images=references, ocr_text=ocr_text)
            llm_calls += 1
        except VLMError as exc:
            llm_calls += 1
            uncertainties.append(f"Analyse visuelle indisponible ({exc}).")
        if observation is not None and not (observation.image_legible and observation.equipment_identified):
            reasons = []
            if not observation.image_legible:
                reasons.append("la photo est peu lisible")
            if not observation.equipment_identified:
                reasons.append("l'équipement n'est pas identifiable")
            return result(
                Answer(
                    status="needs_clarification",
                    answer=f"Je ne peux pas répondre de façon fiable : {' et '.join(reasons)}.",
                    uncertainties=observation.uncertainties + uncertainties,
                    clarification_question=observation.clarification_question or DEFAULT_CLARIFICATION,
                ),
                evidence, observation, reranker=reranker,
            )

    if not evidence:
        return result(
            Answer(
                status="abstained",
                answer="Je ne trouve pas d'information pertinente dans les documents accessibles.",
                uncertainties=uncertainties + ["Aucune source suffisamment pertinente n'a été retrouvée."],
            ),
            evidence, observation, reranker=reranker,
        )

    # --- Réponse structurée ---
    user = answer_prompt.render_user(
        question=question,
        observation_block=format_observation(observation),
        evidence=format_evidence(evidence),
    )
    try:
        llm_answer, calls = _call_with_retry(llm, answer_prompt.system, user, LLMAnswer)
        llm_calls += calls
    except Exception as exc:
        llm_calls += 1
        return result(
            Answer(
                status="abstained",
                answer="La génération de la réponse a échoué ; consultez les extraits retrouvés.",
                uncertainties=uncertainties + [f"Erreur du modèle : {exc}"],
            ),
            evidence, observation, reranker=reranker,
        )

    cited, dropped, text = check_citations(llm_answer, evidence)
    status = llm_answer.status
    uncertainties += llm_answer.uncertainties
    if dropped:
        uncertainties.append(
            f"Référence(s) citée(s) mais absente(s) des preuves, retirée(s) : {', '.join(dropped)}."
        )
    if status == "answered" and not cited:
        status = "abstained"
        text = (
            "Aucune affirmation n'a pu être rattachée à une source vérifiable ; "
            "consultez les extraits retrouvés ci-dessous."
        )

    # --- Vérification : chaque citation soutient-elle son affirmation ? ---
    unsupported: list[str] = []
    if evidence_llm_check and status == "answered" and cited:
        check_prompt = load_prompt("evidence_check")
        prompts["evidence_check"] = check_prompt.ref
        try:
            check, calls = _call_with_retry(
                llm,
                check_prompt.system,
                check_prompt.render_user(answer=llm_answer.answer, evidence=format_evidence(cited)),
                EvidenceCheck,
            )
            llm_calls += calls
            unsupported = check.unsupported_claims
            for claim in unsupported:
                uncertainties.append(f"Affirmation non soutenue par sa source : {claim}")
            if check.contradictions:
                status = "needs_clarification"
                uncertainties += [f"Contradiction entre sources : {c}" for c in check.contradictions]
        except Exception as exc:
            llm_calls += 1
            uncertainties.append(f"Vérification des preuves indisponible ({exc}).")

    clarification = llm_answer.clarification_question
    if status == "needs_clarification" and not clarification:
        clarification = "Pouvez-vous préciser l'équipement concerné (modèle, plaque signalétique) ?"

    return result(
        Answer(
            status=status,
            answer=text,
            citations=[e.citation() for e in cited],
            uncertainties=list(dict.fromkeys(uncertainties)),
            clarification_question=clarification if status == "needs_clarification" else None,
            proposed_action=llm_answer.proposed_action,
        ),
        evidence, observation, dropped, unsupported, reranker=reranker,
    )
