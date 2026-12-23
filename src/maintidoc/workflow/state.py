"""État partagé par les nœuds du workflow de maintenance."""

from __future__ import annotations

import operator
from typing import Annotated, Any

from typing_extensions import NotRequired, TypedDict


class MaintenanceState(TypedDict):
    user_id: str
    equipment_id: str
    question: str
    photo_path: str | None
    ocr_text: NotRequired[str]

    # Contrôle d'accès et budgets
    user_groups: NotRequired[list[str]]
    usage: NotRequired[dict[str, float]]          # mcp_calls, model_calls, elapsed_s
    stop_reason: NotRequired[str]                 # arrêt propre : accès refusé, budget…
    tool_trace: Annotated[list[str], operator.add]          # outils appelés, dans l'ordre
    security_events: Annotated[list[str], operator.add]    # injections écartées, refus…

    # Orchestrateur
    plan: NotRequired[dict[str, Any]]             # RequestPlan
    plan_source: NotRequired[str]                 # llm | deterministic
    orchestrator_plan: NotRequired[str]           # texte affiché
    needs_troubleshooting: NotRequired[bool]
    needs_warranty: NotRequired[bool]

    # Recherche et réponse documentaire
    evidence: NotRequired[list[dict[str, Any]]]
    quarantined: NotRequired[list[str]]
    reranker: NotRequired[str]
    visual_observation: NotRequired[dict[str, Any] | None]
    pre_uncertainties: NotRequired[list[str]]
    draft: NotRequired[dict[str, Any]]
    answer: NotRequired[dict[str, Any]]           # Answer (format du cahier des charges)
    answer_result: NotRequired[dict[str, Any]]    # AnswerResult (réponse + preuves + versions)
    troubleshooting_result: NotRequired[str]
    document_tool_calls: NotRequired[list[dict[str, Any]]]
    document_tool_results: NotRequired[list[dict[str, Any]]]

    # Garantie, historique, synthèse
    warranty_result: NotRequired[str]
    specialist_tool_calls: NotRequired[list[dict[str, Any]]]
    specialist_tool_results: NotRequired[list[dict[str, Any]]]
    equipment_history: NotRequired[list[dict[str, Any]]]
    open_tickets: NotRequired[list[dict[str, Any]]]
    diagnosis: NotRequired[str]

    # Ticket
    ticket_required: NotRequired[bool]
    decision_reason: NotRequired[str]
    ticket_draft: NotRequired[dict[str, str]]
    draft_hash: NotRequired[str]
    approval_status: NotRequired[str]
    approval_token: NotRequired[str]
    created_ticket: NotRequired[dict[str, Any]]

    workflow_error: NotRequired[str]
    final_answer: NotRequired[str]
