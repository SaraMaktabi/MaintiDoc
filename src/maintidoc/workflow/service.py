"""Façade synchrone pour démarrer et reprendre le workflow LangGraph."""

from __future__ import annotations

from functools import lru_cache
from typing import Any
from uuid import uuid4

from langgraph.types import Command

from maintidoc.workflow.graph import build_workflow_graph


class MaintenanceWorkflow:
    def __init__(self, graph=None):
        self.graph = graph or build_workflow_graph()

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    @staticmethod
    def _format(result: dict[str, Any], thread_id: str) -> dict[str, Any]:
        interrupts = result.get("__interrupt__", ())
        if interrupts:
            approval_request = interrupts[0].value
            return {
                "status": "awaiting_approval",
                "thread_id": thread_id,
                "approval_request": approval_request,
                "state": {k: v for k, v in result.items() if k != "__interrupt__"},
            }
        return {
            "status": "completed",
            "thread_id": thread_id,
            "approval_request": None,
            "state": result,
        }

    def start(
        self,
        *,
        user_id: str,
        equipment_id: str,
        question: str,
        photo_path: str | None = None,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        thread_id = thread_id or str(uuid4())
        result = self.graph.invoke(
            {
                "user_id": user_id,
                "equipment_id": equipment_id,
                "question": question,
                "photo_path": photo_path,
            },
            self._config(thread_id),
        )
        return self._format(result, thread_id)

    def resume(
        self,
        *,
        thread_id: str,
        action: LiteralApproval,
        user_id: str,
        draft_hash: str,
    ) -> dict[str, Any]:
        result = self.graph.invoke(
            Command(
                resume={
                    "action": action,
                    "user_id": user_id,
                    "draft_hash": draft_hash,
                }
            ),
            self._config(thread_id),
        )
        return self._format(result, thread_id)

    def get_state(self, thread_id: str) -> dict[str, Any]:
        snapshot = self.graph.get_state(self._config(thread_id))
        return dict(snapshot.values)


LiteralApproval = str


@lru_cache(maxsize=1)
def get_workflow() -> MaintenanceWorkflow:
    """Singleton de processus pour conserver les checkpoints Streamlit."""
    return MaintenanceWorkflow()
