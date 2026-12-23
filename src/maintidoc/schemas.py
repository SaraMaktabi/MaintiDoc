"""Schémas Pydantic des sorties structurées de MaintiDoc.

- `LLMAnswer`, `VisualObservation`, `EvidenceCheck`, `RequestPlan` : formats imposés aux modèles
  (JSON schema transmis à Ollama), puis validés.
- `Answer` : réponse finale exposée (format du cahier des charges, §7).
- `AnswerResult` : réponse + preuves + traçabilité (versions modèle/prompts/reranker/index).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Status = Literal["answered", "needs_clarification", "abstained"]


# ---------- Sorties demandées aux modèles ----------

class LLMAnswer(BaseModel):
    """Réponse brute du LLM : il cite des références de preuves (E1, E2…), pas des pages."""

    status: Status
    answer: str
    cited_evidence: list[str] = Field(
        default_factory=list, description="Références des preuves citées, ex. ['E1', 'E3']"
    )
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
    proposed_action: str | None = None


class VisualObservation(BaseModel):
    """Ce que le VLM voit sur la photo du technicien (aucun diagnostic)."""

    description: str
    visible_text: str = ""
    equipment_identified: bool
    image_legible: bool
    matches_reference: Literal["oui", "non", "incertain"] = "incertain"
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None


class EvidenceCheck(BaseModel):
    """Résultat de la vérification « la preuve citée soutient-elle l'affirmation ? »."""

    unsupported_claims: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)


class RequestPlan(BaseModel):
    """Décision de l'orchestrateur (prompt orchestrator_plan_v1)."""

    intent: Literal["question_documentaire", "incident", "demande_ticket"]
    needs_history: bool = False
    needs_warranty: bool = False
    wants_ticket: bool = False
    reason: str = ""


# ---------- Sortie finale ----------

class Citation(BaseModel):
    document_id: str
    page: int
    element_id: str


class Answer(BaseModel):
    """Format de réponse du cahier des charges."""

    status: Status
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
    proposed_action: str | None = None


class Evidence(BaseModel):
    """Élément retrouvé, réellement transmis au modèle comme preuve."""

    ref: str                                  # E1, E2…
    document_id: str
    page: int
    element_id: str
    content_type: str                         # text, table, image_description, image
    text: str
    image_path: str | None = None
    retrievers: list[str] = Field(default_factory=list)   # semantic, lexical, clip_text, clip_photo
    rrf_score: float = 0.0
    rerank_score: float | None = None
    document_title: str = ""                  # titre lisible (manifeste), transmis au modèle

    @property
    def label(self) -> str:
        return f"{self.document_id} p.{self.page} {self.element_id}"

    def citation(self) -> Citation:
        return Citation(document_id=self.document_id, page=self.page, element_id=self.element_id)


class RunInfo(BaseModel):
    """Versions associées à l'exécution (traçabilité, comparaison d'expériences)."""

    llm_model: str
    vlm_model: str | None = None
    prompts: dict[str, str] = Field(default_factory=dict)   # rôle -> answer_v1…
    reranker: str
    index_version: str
    llm_calls: int = 0
    latency_s: float = 0.0


class AnswerResult(BaseModel):
    answer: Answer
    evidence: list[Evidence] = Field(default_factory=list)
    visual_observation: VisualObservation | None = None
    dropped_citations: list[str] = Field(
        default_factory=list, description="Références citées par le LLM mais rejetées"
    )
    unsupported_claims: list[str] = Field(default_factory=list)
    run: RunInfo
