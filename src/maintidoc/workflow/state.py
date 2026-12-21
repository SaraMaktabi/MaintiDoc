"""État partagé par les nœuds du workflow de maintenance."""

from __future__ import annotations

from typing import Any
from typing_extensions import NotRequired, TypedDict


class MaintenanceState(TypedDict):
    user_id: str
    equipment_id: str
    question: str
    photo_path: str | None

    orchestrator_plan: NotRequired[str]
    needs_troubleshooting: NotRequired[bool]
    needs_warranty: NotRequired[bool]
    troubleshooting_result: NotRequired[str]
    warranty_result: NotRequired[str]
    specialist_tool_calls: NotRequired[list[dict[str, Any]]]
    specialist_tool_results: NotRequired[list[dict[str, Any]]]
    diagnosis: NotRequired[str]
    document_tool_calls: NotRequired[list[dict[str, Any]]]
    document_tool_results: NotRequired[list[dict[str, Any]]]
    visual_observation: NotRequired[dict[str, Any] | None]
    equipment_history: NotRequired[list[dict[str, Any]]]
    open_tickets: NotRequired[list[dict[str, Any]]]

    ticket_required: NotRequired[bool]
    decision_reason: NotRequired[str]
    ticket_draft: NotRequired[dict[str, str]]
    draft_hash: NotRequired[str]

    approval_status: NotRequired[str]
    approval_token: NotRequired[str]
    created_ticket: NotRequired[dict[str, Any]]

    workflow_error: NotRequired[str]
    final_answer: NotRequired[str]
