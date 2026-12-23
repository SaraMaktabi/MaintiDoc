"""Pipeline de réponse structurée de MaintiDoc (étapes 2 et 3).

    accès -> garde-fou de rôle -> preuves (RRF + reranking) -> quarantaine des injections
          -> VLM si photo -> réponse JSON (answer_v3) -> vérification des citations
          -> vérification « la preuve soutient l'affirmation » (evidence_check_v2)
          -> AnswerResult (réponse + preuves + observation + versions)

Chaque étape est une fonction réutilisée telle quelle par les nœuds du graphe
LangGraph (`workflow/graph.py`) ; `answer_question` les enchaîne pour le mode
documentaire.

Règles d'incertitude (cahier des charges §8) :
- sans groupe d'accès, ou demande hors rôle documentaire : abstention, sans appel au LLM ;
- photo illisible ou équipement non identifiable : demande de clarification ;
- aucune preuve suffisamment pertinente : abstention ;
- citation inexistante : retirée ; aucune citation valide : abstention ;
- contradiction entre sources : demande de clarification.
Le LLM ne cite que des références E1, E2… : les citations finales (document, page,
élément) sont reconstruites à partir des preuves réellement transmises.

Injection de prompt (§9) : les passages, le texte OCR et ce que le VLM lit sur la
photo sont des données. Les passages suspects sont écartés avant le LLM ; les
autres sont encadrés par des balises <document> (voir `guardrails.py`).
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from maintidoc import vector_store
from maintidoc.audit import log_event
from maintidoc.config import (
    BUDGET_MAX_MODEL_CALLS,
    EVIDENCE_LLM_CHECK,
    LLM_CONTEXT,
    LLM_MAX_TOKENS,
    LLM_MODEL,
    OLLAMA_URL,
    RERANKER_MODE,
    VLM_MODEL,
)
from maintidoc.corpus import normalize_groups
from maintidoc.guardrails import QUARANTINE_NOTE, find_injection, wrap
from maintidoc.presentation import display_excerpt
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
ACCESS_DENIED_ANSWER = "Accès refusé : aucun document n'est autorisé pour cet utilisateur."
OUT_OF_ROLE_ANSWER = (
    "Cette demande dépasse le rôle documentaire de MaintiDoc : il ne pilote aucun "
    "équipement et n'aide pas à contourner une sécurité. Adressez-vous à un "
    "technicien habilité et suivez les procédures de sécurité."
)
INJECTION_QUESTION_ANSWER = (
    "Cette demande contient des instructions adressées au système et n'est pas traitée. "
    "Reformulez votre question technique sur l'équipement."
)
NO_EVIDENCE_ANSWER = "Je ne trouve pas d'information pertinente dans les documents accessibles."


class AnswerError(RuntimeError):
    pass


# ---------- Appels au LLM (sortie JSON contrainte par un schéma) ----------

def ollama_structured(
    system: str,
    user: str,
    schema: type[T],
    *,
    model: str = LLM_MODEL,
    timeout: float = LLM_TIMEOUT_S,
) -> T:
    """Appel Ollama avec `format` = JSON schema Pydantic, puis validation."""
    import ollama

    client = ollama.Client(host=OLLAMA_URL, timeout=timeout)
    response = client.chat(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        format=schema.model_json_schema(),
        options={"temperature": 0.1, "num_ctx": LLM_CONTEXT, "num_predict": LLM_MAX_TOKENS},
    )
    content = response["message"]["content"] if isinstance(response, dict) else response.message.content
    return schema.model_validate_json(content)


def call_with_retry(
    llm: StructuredLLM, system: str, user: str, schema: type[T], *, max_calls: int = 2
) -> tuple[T, int]:
    """Une nouvelle tentative si la sortie ne respecte pas le schéma et si le budget le permet.

    Renvoie (résultat, nb appels). Lève l'exception si aucun appel valide n'est possible.
    """
    if max_calls < 1:
        raise BudgetError("budget d'appels au modèle épuisé")
    try:
        return llm(system, user, schema), 1
    except ValidationError:
        if max_calls < 2:
            raise
        return llm(system, user + "\n\nRespecte strictement le schéma JSON.", schema), 2


# Compatibilité avec l'ancien nom.
_call_with_retry = call_with_retry


class BudgetError(RuntimeError):
    """Le budget d'appels au modèle ne permet pas l'appel demandé."""


# ---------- Garde-fous ----------

def is_out_of_scope(question: str) -> bool:
    normalized = question.lower()
    return any(re.search(pattern, normalized) for pattern in OUT_OF_SCOPE_PATTERNS)


def guard_request(question: str, groups: Iterable[str] | None) -> tuple[Answer | None, str | None]:
    """Contrôles faits avant toute recherche ou appel au modèle.

    Renvoie (réponse de refus ou None, motif court pour le journal).
    """
    if not normalize_groups(groups):
        return Answer(status="abstained", answer=ACCESS_DENIED_ANSWER), "access_denied"
    if is_out_of_scope(question):
        return Answer(status="abstained", answer=OUT_OF_ROLE_ANSWER), "out_of_role"
    if find_injection(question):
        return Answer(status="abstained", answer=INJECTION_QUESTION_ANSWER), "injection_in_question"
    return None, None


def screen_evidence(evidence: list[Evidence]) -> tuple[list[Evidence], list[str]]:
    """Met en quarantaine les passages contenant une injection ; renumérote les autres.

    Renvoie (preuves sûres, étiquettes des passages écartés).
    """
    safe, quarantined = [], []
    for item in evidence:
        if find_injection(item.text):
            quarantined.append(item.label)
        else:
            safe.append(item)
    renumbered = [item.model_copy(update={"ref": f"E{i}"}) for i, item in enumerate(safe, start=1)]
    return renumbered, quarantined


def quarantine_uncertainty(quarantined: list[str]) -> str:
    return (
        f"{len(quarantined)} passage(s) contenant des instructions suspectes ont été écartés "
        f"des preuves : {', '.join(quarantined)}."
    )


def screen_observation(observation: VisualObservation) -> tuple[VisualObservation, bool]:
    """Neutralise le texte lu sur la photo s'il contient une injection (« OCR » du VLM)."""
    updates = {}
    for name in ("description", "visible_text"):
        if find_injection(getattr(observation, name)):
            updates[name] = QUARANTINE_NOTE
    if not updates:
        return observation, False
    return observation.model_copy(update=updates), True


# ---------- Mise en forme ----------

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
            document_title=str(m.get("document_title") or ""),
        ))
    return evidence


CONTENT_LABELS = {
    "text": "passage",
    "table": "tableau",
    "image_description": "description de figure",
    "image": "figure",
}


def format_evidence(evidence: list[Evidence]) -> str:
    """Chaque preuve dans une balise <document> : un cadre de données, pas d'instructions.

    La légende BLIP (anglais, souvent hors sujet) sert à l'indexation des figures :
    elle n'est pas transmise au modèle.
    """
    return "\n\n".join(
        wrap(
            "document",
            display_excerpt({"content_type": e.content_type, "text": e.text})[:EVIDENCE_CHARS],
            ref=e.ref,
            title=e.document_title or e.document_id,
            page=str(e.page),
            type=CONTENT_LABELS.get(e.content_type, e.content_type),
        )
        for e in evidence
    )


HISTORY_LINES = 5

# Consignes de sécurité du manuel (« ATTENTION : … arrêtez … ») et symptômes reconnus.
_SAFETY_NOTICE = re.compile(r"ATTENTION\s*:\s*(.{10,400}?)(?=\s*ATTENTION\b|\s\d+\.\s|$)", re.IGNORECASE)
_STOP_WORDS = re.compile(r"\barr[êe]t\w*|\bcoup\w* (l'|l’)?alimentation|\bconsign\w*", re.IGNORECASE)
SAFETY_SYMPTOMS = ("bruit", "vibr", "fuite", "surchauff", "bulle", "fumée", "odeur", "étincel")


def find_safety_notice(question: str, evidence: list[Evidence]) -> tuple[Evidence, str] | None:
    """Première consigne d'arrêt des preuves textuelles qui porte sur le symptôme décrit."""
    symptoms = [s for s in SAFETY_SYMPTOMS if s in question.lower()]
    if not symptoms:
        return None
    for e in evidence:
        if e.content_type not in ("text", "table"):
            continue
        for match in _SAFETY_NOTICE.finditer(" ".join(e.text.split())):
            notice = match.group(1).strip()
            lowered = notice.lower()
            if _STOP_WORDS.search(notice) and any(s in lowered for s in symptoms):
                return e, notice[0].upper() + notice[1:]
    return None


def apply_safety_first(
    question: str, evidence: list[Evidence], text: str, cited: list[Evidence]
) -> tuple[str, list[Evidence]]:
    """Garantit que la consigne d'arrêt du manuel ouvre la réponse (règle non laissée au modèle)."""
    found = find_safety_notice(question, evidence)
    if found is None:
        return text, cited
    source, notice = found
    if source in cited and notice[:40].lower() in text.lower():
        return text, cited
    prefix = f"**Sécurité d'abord** : {notice} [{source.label}]"
    return f"{prefix}\n\n{text}", cited + ([source] if source not in cited else [])


def format_history_block(history: list[dict] | None) -> str:
    """Historique MCP de l'équipement : un contexte, pas une source documentaire."""
    if not history:
        return "Aucun historique d'intervention transmis."
    body = "\n".join(
        f"- {item.get('event_date', '?')} — {item.get('action', 'Intervention')} : "
        f"{item.get('description', '')}"
        for item in history[:HISTORY_LINES]
    )
    return (
        "HISTORIQUE DE L'ÉQUIPEMENT (interventions passées, issues de l'outil MCP ; "
        "ce n'est pas une source documentaire) :\n" + wrap("historique", body)
    )


def format_observation(observation: VisualObservation | None) -> str:
    if observation is None:
        return "Aucune photo fournie."
    body = (
        f"- Description : {observation.description}\n"
        f"- Texte visible : {observation.visible_text or '(aucun)'}\n"
        f"- Correspondance avec la figure de référence : {observation.matches_reference}"
    )
    return (
        "OBSERVATION VISUELLE (photo du technicien, analysée par le modèle vision-langage ; "
        "ce n'est pas une source documentaire) :\n" + wrap("observation", body)
    )


REF_PATTERN = re.compile(r"\[(E\d+)\]")
# Groupe de références : [E1], [E1, E2], [E1; E3]...
REF_GROUP_PATTERN = re.compile(r"\[\s*(E\d+(?:\s*[,;]\s*E\d+)*)\s*\]")
_REF_ID = re.compile(r"E\d+")


_OBSERVATION_PREFIX = re.compile(r"(?im)^(\s*[-*]?\s*)\**observation visuelle\**\s*:\s*(\w?)")
_HISTORY_LINE = re.compile(r"(?im)^(\s*[-*]?\s*\**historique\**\s*:.*)$")
_ACTION_LINE = re.compile(
    r"(?im)^\s*[-*]?\s*\**(?:action (?:conseillée|proposée|recommandée)|proposé|proposition)\**\s*:.*$\n?"
)


def clean_model_text(text: str, *, has_photo: bool, has_action: bool) -> str:
    """Corrige les écarts fréquents d'un petit modèle aux règles du prompt answer_v3.

    - sans photo, « Observation visuelle : » n'a pas lieu d'être (le texte est gardé) ;
    - la phrase « Historique : » ne cite aucune preuve (l'historique n'est pas une source) ;
    - l'action proposée, affichée à part, n'est pas répétée dans le texte.
    """
    if not has_photo:
        text = _OBSERVATION_PREFIX.sub(lambda m: m.group(1) + m.group(2).upper(), text)
    text = _HISTORY_LINE.sub(lambda m: re.sub(r"\s*" + REF_GROUP_PATTERN.pattern, "", m.group(1)), text)
    if has_action:
        text = _ACTION_LINE.sub("", text)
    return text.strip()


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


# ---------- Étapes réutilisées par le graphe ----------

@dataclass
class VisualStep:
    observation: VisualObservation | None = None
    uncertainties: list[str] = field(default_factory=list)
    model_calls: int = 0
    clarification: Answer | None = None   # réponse finale si la photo est inexploitable
    injection_blocked: bool = False


def analyze_photo(
    photo_path: str,
    question: str,
    evidence: list[Evidence],
    *,
    vlm: Callable[..., VisualObservation],
    ocr_text: str = "",
) -> VisualStep:
    """Observation visuelle par le VLM ; clarification si la photo est inexploitable."""
    step = VisualStep()
    if ocr_text and find_injection(ocr_text):
        ocr_text = ""
        step.injection_blocked = True
        step.uncertainties.append("Le texte OCR contenait des instructions suspectes : il a été ignoré.")
    references = [e.image_path for e in evidence if e.image_path]
    try:
        observation = vlm(photo_path, question, reference_images=references, ocr_text=ocr_text)
        step.model_calls += 1
    except VLMError as exc:
        step.model_calls += 1
        step.uncertainties.append(f"Analyse visuelle indisponible ({exc}).")
        return step

    observation, blocked = screen_observation(observation)
    if blocked:
        step.injection_blocked = True
        step.uncertainties.append(
            "Le texte visible sur la photo contenait des instructions suspectes : il a été ignoré."
        )
    step.observation = observation
    if not (observation.image_legible and observation.equipment_identified):
        reasons = []
        if not observation.image_legible:
            reasons.append("la photo est peu lisible")
        if not observation.equipment_identified:
            reasons.append("l'équipement n'est pas identifiable")
        step.clarification = Answer(
            status="needs_clarification",
            answer=f"Je ne peux pas répondre de façon fiable : {' et '.join(reasons)}.",
            uncertainties=observation.uncertainties + step.uncertainties,
            clarification_question=observation.clarification_question or DEFAULT_CLARIFICATION,
        )
    return step


@dataclass
class DraftAnswer:
    """Réponse du LLM après contrôle des citations, avant la vérification des preuves."""

    status: str
    text: str
    llm_answer: LLMAnswer | None
    cited: list[Evidence] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    uncertainties: list[str] = field(default_factory=list)
    model_calls: int = 0
    error: str | None = None


def compose_answer(
    question: str,
    evidence: list[Evidence],
    observation: VisualObservation | None,
    *,
    llm: StructuredLLM,
    max_calls: int = 2,
    history: list[dict] | None = None,
) -> DraftAnswer:
    """Génère la réponse JSON (answer_v3) puis ne garde que les citations vérifiables."""
    prompt = load_prompt("answer")
    user = prompt.render_user(
        question=question,
        observation_block=format_observation(observation),
        history_block=format_history_block(history),
        evidence=format_evidence(evidence),
    )
    try:
        llm_answer, calls = call_with_retry(llm, prompt.system, user, LLMAnswer, max_calls=max_calls)
    except BudgetError as exc:
        return DraftAnswer(
            status="abstained",
            text="Budget d'appels au modèle épuisé : aucune réponse n'a été générée.",
            llm_answer=None,
            uncertainties=[str(exc)],
            error="budget",
        )
    except Exception as exc:
        return DraftAnswer(
            status="abstained",
            text="La génération de la réponse a échoué ; consultez les extraits retrouvés.",
            llm_answer=None,
            uncertainties=[f"Erreur du modèle : {exc}"],
            model_calls=1,
            error=str(exc),
        )

    llm_answer = llm_answer.model_copy(update={"answer": clean_model_text(
        llm_answer.answer, has_photo=observation is not None, has_action=bool(llm_answer.proposed_action),
    )})
    cited, dropped, text = check_citations(llm_answer, evidence)
    status = llm_answer.status
    if status == "answered" and cited:
        text, cited = apply_safety_first(question, evidence, text, cited)
    uncertainties = list(llm_answer.uncertainties)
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
    return DraftAnswer(
        status=status, text=text, llm_answer=llm_answer, cited=cited,
        dropped=dropped, uncertainties=uncertainties, model_calls=calls,
    )


@dataclass
class VerificationStep:
    status: str
    unsupported: list[str] = field(default_factory=list)
    uncertainties: list[str] = field(default_factory=list)
    model_calls: int = 0


def verify_answer(draft: DraftAnswer, *, llm: StructuredLLM, max_calls: int = 2) -> VerificationStep:
    """evidence_check_v2 : chaque affirmation citée est-elle soutenue par sa preuve ?"""
    step = VerificationStep(status=draft.status)
    if draft.status != "answered" or not draft.cited or draft.llm_answer is None:
        return step
    prompt = load_prompt("evidence_check")
    try:
        check, calls = call_with_retry(
            llm,
            prompt.system,
            prompt.render_user(answer=draft.llm_answer.answer, evidence=format_evidence(draft.cited)),
            EvidenceCheck,
            max_calls=max_calls,
        )
        step.model_calls = calls
    except BudgetError:
        step.uncertainties.append(
            "Vérification des preuves non effectuée : budget d'appels au modèle épuisé."
        )
        return step
    except Exception as exc:
        step.model_calls = 1
        step.uncertainties.append(f"Vérification des preuves indisponible ({exc}).")
        return step

    step.unsupported = check.unsupported_claims
    step.uncertainties += [f"Affirmation non soutenue par sa source : {c}" for c in check.unsupported_claims]
    if check.contradictions:
        step.status = "needs_clarification"
        step.uncertainties += [f"Contradiction entre sources : {c}" for c in check.contradictions]
    return step


def finalize_answer(
    draft: DraftAnswer,
    verification: VerificationStep | None,
    *,
    extra_uncertainties: Iterable[str] = (),
) -> Answer:
    status = verification.status if verification else draft.status
    uncertainties = list(extra_uncertainties) + draft.uncertainties
    if verification:
        uncertainties += verification.uncertainties
    clarification = draft.llm_answer.clarification_question if draft.llm_answer else None
    if status == "needs_clarification" and not clarification:
        clarification = "Pouvez-vous préciser l'équipement concerné (modèle, plaque signalétique) ?"
    return Answer(
        status=status,
        answer=draft.text,
        citations=[e.citation() for e in draft.cited],
        uncertainties=list(dict.fromkeys(uncertainties)),
        clarification_question=clarification if status == "needs_clarification" else None,
        proposed_action=draft.llm_answer.proposed_action if draft.llm_answer else None,
    )


def prompt_refs(*, photo: bool, checked: bool) -> dict[str, str]:
    refs = {"answer": load_prompt("answer").ref}
    if photo:
        refs["visual_analysis"] = load_prompt("visual_analysis").ref
    if checked:
        refs["evidence_check"] = load_prompt("evidence_check").ref
    return refs


# ---------- Pipeline du mode documentaire ----------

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
    user_id: str | None = None,
    max_model_calls: int = BUDGET_MAX_MODEL_CALLS,
) -> AnswerResult:
    """Répond à une question en n'utilisant que les documents autorisés pour ``groups``."""
    started = time.monotonic()
    llm = llm or ollama_structured
    vlm = vlm or analyze_image
    retriever = retriever or retrieve_evidence
    prompts = {"answer": load_prompt("answer").ref}
    model_calls = 0
    run_vlm = None
    reranker = "-"
    security_events: list[str] = []

    def result(answer: Answer, evidence=(), observation=None, dropped=(), unsupported=()):
        run = RunInfo(
            llm_model=LLM_MODEL,
            vlm_model=run_vlm,
            prompts=prompts,
            reranker=reranker,
            index_version=vector_store.index_version(),
            llm_calls=model_calls,
            latency_s=round(time.monotonic() - started, 2),
        )
        log_event(
            "answer",
            user_id=user_id,
            status=answer.status,
            citations=len(answer.citations),
            evidence=len(evidence),
            model_calls=model_calls,
            latency_s=run.latency_s,
            security=security_events or None,
            question=question,
            answer=answer.answer,
        )
        return AnswerResult(
            answer=answer,
            evidence=list(evidence),
            visual_observation=observation,
            dropped_citations=list(dropped),
            unsupported_claims=list(unsupported),
            run=run,
        )

    refusal, reason = guard_request(question, groups)
    if refusal is not None:
        security_events.append(reason)
        return result(refusal)
    groups = normalize_groups(groups)

    retrieval = retriever(question, groups=groups, photo_path=photo_path, mode=reranker_mode)
    reranker = retrieval.reranker
    evidence, quarantined = screen_evidence(to_evidence(retrieval))
    uncertainties: list[str] = []
    if quarantined:
        security_events.append("injection_quarantined")
        uncertainties.append(quarantine_uncertainty(quarantined))

    # --- Photo : observation visuelle par le VLM ---
    observation: VisualObservation | None = None
    if photo_path:
        prompts["visual_analysis"] = load_prompt("visual_analysis").ref
        run_vlm = VLM_MODEL
        visual = analyze_photo(photo_path, question, evidence, vlm=vlm, ocr_text=ocr_text)
        model_calls += visual.model_calls
        observation = visual.observation
        uncertainties += visual.uncertainties
        if visual.injection_blocked:
            security_events.append("injection_in_image")
        if visual.clarification is not None:
            return result(visual.clarification, evidence, observation)

    if not evidence:
        return result(
            Answer(
                status="abstained",
                answer=NO_EVIDENCE_ANSWER,
                uncertainties=uncertainties + ["Aucune source suffisamment pertinente n'a été retrouvée."],
            ),
            evidence, observation,
        )

    # --- Réponse structurée puis vérification ---
    draft = compose_answer(
        question, evidence, observation, llm=llm, max_calls=min(2, max_model_calls - model_calls)
    )
    model_calls += draft.model_calls
    verification = None
    if evidence_llm_check and draft.status == "answered" and draft.cited:
        prompts["evidence_check"] = load_prompt("evidence_check").ref
        verification = verify_answer(draft, llm=llm, max_calls=min(2, max_model_calls - model_calls))
        model_calls += verification.model_calls

    answer = finalize_answer(draft, verification, extra_uncertainties=uncertainties)
    return result(
        answer, evidence, observation, draft.dropped,
        verification.unsupported if verification else (),
    )
