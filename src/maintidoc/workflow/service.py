"""Façade synchrone pour démarrer et reprendre le workflow LangGraph."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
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
        ocr_text: str = "",
        thread_id: str | None = None,
        on_step: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Lance le graphe. ``on_step(nom_du_noeud)`` est appelé après chaque étape terminée
        (affichage de la progression dans l'interface)."""
        thread_id = thread_id or str(uuid4())
        inputs = {
            "user_id": user_id,
            "equipment_id": equipment_id,
            "question": question,
            "photo_path": photo_path,
            "ocr_text": ocr_text,
        }
        if on_step is None:
            return self._format(self.graph.invoke(inputs, self._config(thread_id)), thread_id)
        return self._stream(inputs, thread_id, on_step)

    def _stream(self, inputs: Any, thread_id: str, on_step: Callable[[str], None]) -> dict[str, Any]:
        config = self._config(thread_id)
        interrupts: tuple = ()
        for chunk in self.graph.stream(inputs, config, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    interrupts = update
                else:
                    on_step(node)
        result = dict(self.graph.get_state(config).values)
        if interrupts:
            result["__interrupt__"] = interrupts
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

    def owner(self, thread_id: str) -> str | None:
        """Utilisateur qui a lancé le fil ; None si le fil n'existe pas."""
        return self.get_state(thread_id).get("user_id")

    def pending_request(self, thread_id: str) -> dict[str, Any] | None:
        """Demande d'approbation en attente sur ce fil, s'il y en a une."""
        snapshot = self.graph.get_state(self._config(thread_id))
        for task in snapshot.tasks or ():
            for item in getattr(task, "interrupts", ()) or ():
                return item.value
        return None

    def close(self) -> None:
        """Ferme la base des checkpoints (SQLite) si le graphe en utilise une."""
        conn = getattr(getattr(self.graph, "checkpointer", None), "conn", None)
        if conn is not None:
            conn.close()

    def get_state(self, thread_id: str) -> dict[str, Any]:
        snapshot = self.graph.get_state(self._config(thread_id))
        return dict(snapshot.values)


LiteralApproval = str


def persistent_checkpointer(path=None):
    """Checkpoints SQLite : un brouillon en attente d'approbation survit à un redémarrage."""
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver

    from maintidoc.config import WORKFLOW_CHECKPOINT_DB

    db = Path(path or WORKFLOW_CHECKPOINT_DB)
    db.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(db), check_same_thread=False))


@lru_cache(maxsize=1)
def get_workflow() -> MaintenanceWorkflow:
    """Singleton de processus, adossé aux checkpoints persistants."""
    return MaintenanceWorkflow(build_workflow_graph(checkpointer=persistent_checkpointer()))
