"""Interface Streamlit : parcours utilisateur de bout en bout à travers l'API.

L'interface parle à la vraie application FastAPI (TestClient), elle-même branchée
sur le vrai workflow avec des modèles et un MCP simulés.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from tests.api_fakes import DEMO_PASSWORD, make_api  # noqa: E402
from tests.workflow_fakes import FakeMCPClient  # noqa: E402

from streamlit.testing.v1 import AppTest  # noqa: E402

from maintidoc import config  # noqa: E402

APP = str(ROOT / "app" / "streamlit_app.py")

RESULT = {
    "answer": {
        "status": "answered",
        "answer": "Vérifier les roulements et la fixation [E1].",
        "citations": [{"document_id": "manuel_pompe_adh", "page": 25, "element_id": "text_25_0"}],
        "uncertainties": ["Photo floue."],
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
        self._tmp = tempfile.TemporaryDirectory()
        self._audit = mock.patch.object(config, "AUDIT_LOG", Path(self._tmp.name) / "audit.jsonl")
        self._audit.start()
        self.client, self.store, self.workflow = make_api(self._tmp.name)
        self._http = mock.patch("maintidoc.api_client.default_http", return_value=self.client)
        self._http.start()
        self.app = AppTest.from_file(APP).run(timeout=30)

    def tearDown(self):
        self._http.stop()
        self.client.close()
        self.workflow.close()
        self._audit.stop()
        self._tmp.cleanup()

    def markdown(self) -> str:
        return "\n".join(item.value for item in self.app.markdown)

    def login(self, user_id: str = "tech-demo", password: str = DEMO_PASSWORD) -> None:
        self.app.text_input[0].input(user_id)
        self.app.text_input[1].input(password)
        next(b for b in self.app.button if b.label == "Se connecter").click().run(timeout=30)

    # ------------------------------------------------------------ connexion

    def test_login_is_required(self):
        self.assertEqual(len(self.app.exception), 0)
        self.assertEqual([t.label for t in self.app.text_input], ["Identifiant", "Mot de passe"])
        self.assertEqual(len(self.app.chat_input), 0)
        self.login(password="wrong-password")
        self.assertEqual(len(self.app.chat_input), 0)
        self.assertIn("Identifiants invalides", self.app.error[0].value)

    def test_default_workspace_after_login(self):
        self.login()
        self.assertEqual(len(self.app.exception), 0)
        self.assertEqual([r.label for r in self.app.radio], ["Mode"])
        self.assertEqual([s.label for s in self.app.selectbox], ["Équipement"])
        self.assertEqual(self.app.selectbox[0].options, ["PUMP-ADH-120-01", "PUMP-ADH-140-02"])
        self.assertFalse(self.app.chat_input[0].disabled)
        self.assertIn("Décrivez", self.app.chat_input[0].placeholder)
        self.assertIn("Garantie", self.markdown())
        examples = [b for b in self.app.button if b.key and b.key.startswith("example_")]
        self.assertEqual(len(examples), 3)

    def test_rights_shape_the_workspace(self):
        self.login("readonly-demo")
        self.assertEqual(self.app.selectbox[0].options, ["PUMP-ADH-140-02"])
        next(b for b in self.app.button if b.label == "Se déconnecter").click().run(timeout=30)
        self.assertEqual([t.label for t in self.app.text_input], ["Identifiant", "Mot de passe"])
        self.login("no-access-demo")
        self.assertEqual(len(self.app.selectbox), 0)          # aucun équipement autorisé
        self.assertEqual(self.app.radio[0].options, ["Question sur la documentation"])

    def test_documentation_mode_hides_equipment(self):
        self.login()
        self.app.radio[0].set_value("documentation").run(timeout=30)
        self.assertEqual(len(self.app.selectbox), 0)
        self.assertIn("Mode documentation", self.markdown())

    def test_history_and_tickets_load_on_demand_through_the_api(self):
        self.login()
        next(b for b in self.app.button if b.label == "Historique").click().run(timeout=30)
        self.assertEqual(len(self.app.exception), 0)
        self.assertEqual(FakeMCPClient.calls, ["get_equipment_history", "get_open_tickets"])

    # ------------------------------------------------------------ réponse

    def test_answer_card_shows_status_sources_and_escapes_model_output(self):
        self.login()
        hostile = {**RESULT, "answer": {**RESULT["answer"], "answer": "<img src=x onerror=alert(1)> [E1]"}}
        self.app.session_state["messages"] = [
            {"role": "user", "text": "La pompe vibre.", "photo": None, "ocr": ""},
            {"role": "assistant", "payload": {
                "mode": "maintenance", "status": "completed", "answer_result": hostile,
                "tool_trace": ["retrieve_evidence", "get_equipment_history"],
                "usage": {"mcp_calls": 1, "model_calls": 3, "elapsed_s": 5},
                "final_answer": "La demande est informative; aucun ticket n'est proposé.",
            }},
        ]
        self.app.run(timeout=30)
        self.assertEqual(len(self.app.exception), 0)
        rendered = self.markdown()
        self.assertIn("Réponse sourcée", rendered)
        self.assertIn("<sup class='ref'>E1</sup>", rendered)
        self.assertIn("✓ Historique", rendered)
        self.assertNotIn("<img", rendered)
        labels = [e.label for e in self.app.expander]
        self.assertTrue(any("page 25" in label for label in labels))
        self.assertIn("Détails techniques", labels)

    def test_full_journey_question_then_approval_creates_one_ticket(self):
        self.login()
        next(b for b in self.app.button if b.key == "example_maintenance_0").click().run(timeout=60)
        self.assertEqual(len(self.app.exception), 0)
        self.assertIn("Réponse sourcée", self.markdown())
        self.assertIn("Validation requise", self.markdown())
        self.assertTrue(self.app.chat_input[0].disabled)
        self.assertIn("Validez ou refusez", self.app.chat_input[0].placeholder)
        self.assertTrue(self.app.radio[0].disabled)           # session verrouillée
        self.assertTrue(self.app.selectbox[0].disabled)
        self.assertEqual(FakeMCPClient.created, [])

        next(b for b in self.app.button if b.label == "Approuver et créer le ticket").click().run(timeout=60)
        self.assertEqual(len(self.app.exception), 0)
        self.assertEqual(len(FakeMCPClient.created), 1)
        self.assertFalse(self.app.chat_input[0].disabled)
        self.assertIsNone(self.app.session_state["pending"])
        self.assertEqual(self.app.session_state["messages"][-1]["kind"], "decision")
        context = self.app.session_state["equipment_context"]["PUMP-ADH-120-01"]
        self.assertEqual(context["tickets"][0]["ticket_id"], "FAKE-1")

    def test_rejecting_the_draft_creates_nothing(self):
        self.login()
        next(b for b in self.app.button if b.key == "example_maintenance_0").click().run(timeout=60)
        next(b for b in self.app.button if b.label == "Refuser le brouillon").click().run(timeout=60)
        self.assertEqual(FakeMCPClient.created, [])
        self.assertIn("Aucun ticket", self.app.session_state["messages"][-1]["text"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
