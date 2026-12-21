"""Contrôles de structure et d'expérience utilisateur de l'interface Streamlit."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MAINTIDOC_APPROVAL_SECRET", "test-only-secret-" + "x" * 32)


class StreamlitUXTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py")).run(timeout=30)

    def test_default_workspace_is_clear(self):
        self.assertEqual(len(self.app.exception), 0)
        self.assertEqual([item.label for item in self.app.toggle], ["Workflow maintenance"])
        self.assertEqual(
            [item.label for item in self.app.selectbox], ["Utilisateur", "Équipement"]
        )
        self.assertEqual(len(self.app.chat_input), 1)
        self.assertFalse(self.app.chat_input[0].disabled)
        self.assertIn("Décrivez", self.app.chat_input[0].placeholder)

    def test_pending_ticket_is_actionable_and_blocks_new_questions(self):
        draft = {
            "title": "Vibrations anormales — PUMP-ADH-140-02",
            "description": "Contrôler les roulements et les fixations.",
        }
        state = {
            "orchestrator_plan": "Dépannage, garantie puis synthèse.",
            "troubleshooting_result": "Roulements à contrôler [Source 1].",
            "warranty_result": "Garantie active.",
            "equipment_history": [{
                "event_date": "2026-09-18",
                "action": "Inspection",
                "description": "Vibrations légères observées.",
                "technician": "TECH-04",
            }],
            "open_tickets": [],
            "decision_reason": "Un incident nécessitant une vérification a été détecté.",
        }
        self.app.session_state["messages"] = [{
            "role": "assistant",
            "content": "Un brouillon est prêt.",
            "workflow_state": state,
        }]
        self.app.session_state["pending_workflow"] = {
            "thread_id": "ux-test-thread",
            "state": state,
            "approval_request": {
                "equipment_id": "PUMP-ADH-140-02",
                "user_id": "tech-demo",
                "draft": draft,
                "draft_hash": "a" * 64,
            },
        }
        self.app.session_state["last_workflow_state"] = state
        self.app.run(timeout=30)

        self.assertEqual(len(self.app.exception), 0)
        button_labels = [item.label for item in self.app.button]
        self.assertIn("✅ Approuver et créer le ticket", button_labels)
        self.assertIn("Refuser le brouillon", button_labels)
        self.assertTrue(self.app.chat_input[0].disabled)
        self.assertIn("Décidez d'abord", self.app.chat_input[0].placeholder)
        # Les tableaux graphiques causaient l'affichage « canvascanvas ».
        self.assertEqual(len(self.app.dataframe), 0)
        rendered_markdown = "\n".join(item.value for item in self.app.markdown)
        self.assertIn("Dépanneur", rendered_markdown)
        self.assertIn("Garantie", rendered_markdown)


if __name__ == "__main__":
    unittest.main(verbosity=2)
