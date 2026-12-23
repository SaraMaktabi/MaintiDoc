"""Contrôles de structure et d'expérience utilisateur de l'interface Streamlit."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MAINTIDOC_APPROVAL_SECRET", "test-only-secret-" + "x" * 32)
os.environ.setdefault("MAINTIDOC_AUDIT_LOG", os.path.join(tempfile.gettempdir(), "maintidoc-tests-audit.jsonl"))

APP = str(ROOT / "app" / "streamlit_app.py")

STATE = {
    "orchestrator_plan": "Incident : documentation, historique, garantie, tickets.",
    "warranty_result": "Garantie active.",
    "tool_trace": ["retrieve_evidence", "get_equipment_history", "generate_answer"],
    "usage": {"mcp_calls": 2, "model_calls": 4, "elapsed_s": 12.0},
    "equipment_history": [{
        "event_date": "2026-09-18",
        "action": "Inspection",
        "description": "Vibrations légères observées.",
        "technician": "TECH-04",
    }],
    "open_tickets": [],
    "decision_reason": "Un incident nécessitant une vérification a été détecté.",
}
RESULT = {
    "answer": {
        "status": "answered",
        "answer": "Vérifier les roulements et la fixation [E1].",
        "citations": [{"document_id": "manuel_pompe_adh", "page": 25, "element_id": "text_25_0"}],
        "uncertainties": [],
        "clarification_question": None,
        "proposed_action": None,
    },
    "evidence": [{
        "ref": "E1", "document_id": "manuel_pompe_adh", "page": 25, "element_id": "text_25_0",
        "content_type": "text", "text": "En cas de vibrations, vérifier les roulements.",
        "retrievers": ["semantic"], "rerank_score": 0.8, "image_path": None,
    }],
    "visual_observation": None,
    "run": {
        "llm_model": "qwen2.5:7b", "vlm_model": None, "prompts": {"answer": "answer_v2"},
        "reranker": "base", "index_version": "test", "llm_calls": 4, "latency_s": 12.0,
    },
}


class StreamlitUXTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(APP).run(timeout=30)

    def markdown(self) -> str:
        return "\n".join(item.value for item in self.app.markdown)

    def test_default_workspace_is_clear(self):
        self.assertEqual(len(self.app.exception), 0)
        self.assertEqual([item.label for item in self.app.selectbox], ["Utilisateur", "Équipement"])
        self.assertEqual([item.label for item in self.app.radio], ["Mode"])
        self.assertEqual(len(self.app.chat_input), 1)
        self.assertFalse(self.app.chat_input[0].disabled)
        self.assertIn("Décrivez", self.app.chat_input[0].placeholder)
        # Fiche équipement en tête de page, exemples cliquables pour démarrer.
        self.assertIn("Équipement", self.markdown())
        self.assertIn("Garantie", self.markdown())
        examples = [b for b in self.app.button if b.key and b.key.startswith("example_")]
        self.assertEqual(len(examples), 3)

    def test_documentation_mode_hides_equipment(self):
        self.app.radio[0].set_value("documentation").run(timeout=30)
        self.assertEqual(len(self.app.exception), 0)
        self.assertEqual([item.label for item in self.app.selectbox], ["Utilisateur"])
        self.assertIn("Mode documentation", self.markdown())

    def test_answer_card_shows_status_sources_and_steps(self):
        self.app.session_state["messages"] = [
            {"role": "user", "text": "La pompe vibre.", "photo": None, "ocr": ""},
            {"role": "assistant", "result": RESULT, "workflow": STATE,
             "outcome": "La demande est informative; aucun ticket n'est proposé."},
        ]
        self.app.run(timeout=30)
        self.assertEqual(len(self.app.exception), 0)
        rendered = self.markdown()
        self.assertIn("Réponse sourcée", rendered)
        self.assertIn("<sup class='ref'>E1</sup>", rendered)
        self.assertIn("✓ Historique", rendered)
        labels = [e.label for e in self.app.expander]
        self.assertTrue(any("page 25" in label for label in labels))
        self.assertIn("Détails techniques", labels)

    def test_model_output_is_escaped(self):
        result = {**RESULT, "answer": {**RESULT["answer"], "answer": "<img src=x onerror=alert(1)> [E1]"}}
        self.app.session_state["messages"] = [{"role": "assistant", "result": result, "workflow": None}]
        self.app.run(timeout=30)
        rendered = self.markdown()
        self.assertNotIn("<img", rendered)
        self.assertIn("&lt;img", rendered)

    def test_example_question_runs_workflow_then_approval_creates_ticket(self):
        """Parcours complet dans l'interface, avec les doubles de test (aucun modèle réel)."""
        from unittest import mock

        from langgraph.checkpoint.memory import InMemorySaver

        from maintidoc.workflow.graph import build_workflow_graph
        from maintidoc.workflow.service import MaintenanceWorkflow
        from tests.workflow_fakes import (
            FakeLLM, FakeMCPClient, FakeRetriever, fake_vlm, fake_warranty, groups_for,
        )

        FakeMCPClient.reset()
        workflow = MaintenanceWorkflow(build_workflow_graph(
            llm=FakeLLM(), vlm=fake_vlm(), retriever=FakeRetriever(), groups_provider=groups_for,
            client_factory=FakeMCPClient, warranty_agent=fake_warranty, checkpointer=InMemorySaver(),
        ))
        with mock.patch("maintidoc.workflow.get_workflow", return_value=workflow):
            example = next(b for b in self.app.button if b.key == "example_maintenance_0")
            example.click().run(timeout=60)
            self.assertEqual(len(self.app.exception), 0)
            self.assertIn("Réponse sourcée", self.markdown())
            self.assertIn("Validation requise", self.markdown())
            self.assertTrue(self.app.chat_input[0].disabled)
            # La fiche équipement est alimentée par le résultat MCP.
            context = self.app.session_state["equipment_context"]["PUMP-ADH-140-02"]
            self.assertIn("get_equipment_history", context["tool_trace"])

            approve = next(b for b in self.app.button if b.label == "Approuver et créer le ticket")
            approve.click().run(timeout=60)
            self.assertEqual(len(self.app.exception), 0)
            self.assertEqual(len(FakeMCPClient.created), 1)
            self.assertFalse(self.app.chat_input[0].disabled)
            self.assertIsNone(self.app.session_state["pending_workflow"])
            self.assertEqual(self.app.session_state["messages"][-1]["kind"], "decision")

    def test_pending_ticket_is_actionable_and_locks_the_session(self):
        draft = {
            "title": "Vibrations anormales — PUMP-ADH-140-02",
            "description": "Contrôler les roulements et les fixations.",
        }
        self.app.session_state["messages"] = [{
            "role": "assistant", "result": RESULT, "workflow": STATE, "awaiting": True,
        }]
        self.app.session_state["pending_workflow"] = {
            "thread_id": "ux-test-thread",
            "state": STATE,
            "approval_request": {
                "equipment_id": "PUMP-ADH-140-02",
                "user_id": "tech-demo",
                "draft": draft,
                "draft_hash": "a" * 64,
            },
        }
        self.app.session_state["equipment_context"] = {"PUMP-ADH-140-02": STATE}
        self.app.run(timeout=30)

        self.assertEqual(len(self.app.exception), 0)
        button_labels = [item.label for item in self.app.button]
        self.assertIn("Approuver et créer le ticket", button_labels)
        self.assertIn("Refuser le brouillon", button_labels)
        self.assertTrue(self.app.chat_input[0].disabled)
        self.assertIn("Validez ou refusez", self.app.chat_input[0].placeholder)
        # On ne change pas d'utilisateur ni d'équipement pendant une décision.
        self.assertTrue(all(item.disabled for item in self.app.selectbox))
        self.assertTrue(self.app.radio[0].disabled)
        # Les tableaux graphiques causaient l'affichage « canvascanvas ».
        self.assertEqual(len(self.app.dataframe), 0)
        self.assertIn("Validation requise", self.markdown())
        self.assertIn("Contrôler les roulements", self.markdown())


if __name__ == "__main__":
    unittest.main(verbosity=2)
