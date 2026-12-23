"""Tests de l'API FastAPI (étape 4) : authentification, accès, approbation, quotas, limites."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from tests.api_fakes import BOT_KEY, DEMO_PASSWORD, login, make_api, make_workflow  # noqa: E402
from tests.workflow_fakes import FakeLLM, FakeMCPClient  # noqa: E402

import jwt  # noqa: E402

from maintidoc import config  # noqa: E402
from maintidoc.audit import read_events  # noqa: E402
from maintidoc.auth import issue_access_token  # noqa: E402
from maintidoc.maintenance_store import check_password, hash_password  # noqa: E402

EQUIPMENT = "PUMP-ADH-140-02"
INCIDENT = "La pompe vibre anormalement depuis ce matin, que dois-je vérifier ?"


def png_bytes() -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buffer, format="PNG")
    return buffer.getvalue()


class ApiTestCase(unittest.TestCase):
    options: dict = {}

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.audit_path = self.dir / "audit.jsonl"
        self._patch = mock.patch.object(config, "AUDIT_LOG", self.audit_path)
        self._patch.start()
        self.client, self.store, self.workflow = make_api(self.dir, **self.options)
        self.tech = login(self.client, "tech-demo")

    def tearDown(self):
        self.client.close()
        self.workflow.close()
        self._patch.stop()
        self._tmp.cleanup()

    def ask(self, headers=None, **data):
        form = {"question": INCIDENT, "mode": "maintenance", "equipment_id": EQUIPMENT, **data}
        return self.client.post("/ask", data=form, headers=headers or self.tech)


class AuthenticationTests(ApiTestCase):
    def test_passwords_are_hashed_and_checked_in_constant_form(self):
        stored = hash_password("correct horse")
        self.assertTrue(stored.startswith("pbkdf2_sha256$"))
        self.assertNotIn("correct horse", stored)
        self.assertTrue(check_password("correct horse", stored))
        self.assertFalse(check_password("wrong", stored))

    def test_protected_endpoints_require_a_valid_token(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        for method, path in (("get", "/me"), ("post", "/ask"), ("get", f"/history/{EQUIPMENT}"),
                             ("post", "/tickets/x/approve"), ("get", "/documents")):
            self.assertEqual(getattr(self.client, method)(path).status_code, 401, path)
        bad = {"Authorization": "Bearer not-a-token"}
        self.assertEqual(self.client.get("/me", headers=bad).status_code, 401)
        forged = jwt.encode({"sub": "tech-demo", "iss": "maintidoc-api", "iat": 0, "exp": 9999999999,
                             "typ": "access"}, "another-secret-" + "k" * 32, algorithm="HS256")
        self.assertEqual(self.client.get("/me", headers={"Authorization": f"Bearer {forged}"}).status_code, 401)
        expired, _ = issue_access_token("tech-demo", ttl_minutes=-1)
        response = self.client.get("/me", headers={"Authorization": f"Bearer {expired}"})
        self.assertEqual(response.status_code, 401)
        self.assertIn("expirée", response.json()["detail"])

    def test_login_rejects_wrong_password_and_locks_after_repeated_failures(self):
        for _ in range(5):
            r = self.client.post("/auth/token", data={"username": "readonly-demo", "password": "nope"})
            self.assertEqual(r.status_code, 401)
        r = self.client.post("/auth/token", data={"username": "readonly-demo", "password": DEMO_PASSWORD})
        self.assertEqual(r.status_code, 429)
        self.assertIn("Retry-After", r.headers)
        unknown = self.client.post("/auth/token", data={"username": "ghost", "password": "x" * 10})
        self.assertEqual(unknown.status_code, 401)
        self.assertTrue(any(e["event"] == "auth_failed" for e in read_events(self.audit_path)))

    def test_profile_lists_only_authorized_equipment(self):
        me = self.client.get("/me", headers=self.tech).json()
        self.assertEqual(me["groups"], ["lecture", "maintenance"])
        self.assertEqual({e["equipment_id"] for e in me["equipment"]}, {"PUMP-ADH-140-02", "PUMP-ADH-120-01"})
        self.assertEqual(me["equipment"][0]["warranty"]["status"] in {"ACTIVE", "EXPIRED", "UNKNOWN"}, True)
        readonly = self.client.get("/me", headers=login(self.client, "readonly-demo")).json()
        self.assertEqual([e["equipment_id"] for e in readonly["equipment"]], ["PUMP-ADH-140-02"])
        self.assertFalse(readonly["can_manage_documents"])
        nobody = self.client.get("/me", headers=login(self.client, "no-access-demo")).json()
        self.assertEqual((nobody["groups"], nobody["equipment"]), ([], []))

    def test_telegram_login_requires_bot_key_and_a_linked_account(self):
        body = {"telegram_user_id": 424242}
        self.assertEqual(self.client.post("/auth/telegram", json=body).status_code, 401)
        wrong = self.client.post("/auth/telegram", json=body, headers={"X-MaintiDoc-Bot-Key": "w" * 40})
        self.assertEqual(wrong.status_code, 401)
        unknown = self.client.post("/auth/telegram", json=body, headers={"X-MaintiDoc-Bot-Key": BOT_KEY})
        self.assertEqual(unknown.status_code, 403)
        self.store.link_telegram(424242, "readonly-demo")
        ok = self.client.post("/auth/telegram", json=body, headers={"X-MaintiDoc-Bot-Key": BOT_KEY})
        self.assertEqual(ok.status_code, 200)
        me = self.client.get("/me", headers={"Authorization": f"Bearer {ok.json()['access_token']}"}).json()
        self.assertEqual(me["user_id"], "readonly-demo")


class WorkflowApiTests(ApiTestCase):
    def test_identity_comes_from_the_token_not_from_the_request(self):
        response = self.ask(user_id="readonly-demo")          # champ ignoré
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(self.workflow.owner(body["thread_id"]), "tech-demo")
        self.assertEqual(body["approval_request"]["user_id"], "tech-demo")

    def test_ask_returns_structured_answer_and_draft_without_internal_secrets(self):
        response = self.ask()
        body = response.json()
        self.assertEqual(body["status"], "awaiting_approval")
        self.assertEqual(body["answer_result"]["answer"]["status"], "answered")
        self.assertEqual(body["tool_trace"][:2], ["retrieve_evidence", "get_equipment_history"])
        self.assertEqual(len(body["approval_request"]["draft_hash"]), 64)
        self.assertNotIn("approval_token", response.text)
        self.assertEqual(FakeMCPClient.created, [])

    def test_only_the_author_can_approve_and_only_the_exact_draft(self):
        body = self.ask().json()
        thread, draft_hash = body["thread_id"], body["approval_request"]["draft_hash"]
        other = login(self.client, "readonly-demo")
        self.assertEqual(self.client.post(f"/tickets/{thread}/approve", json={"draft_hash": draft_hash},
                                          headers=other).status_code, 404)
        self.assertEqual(self.client.post(f"/tickets/{thread}/cancel", headers=other).status_code, 404)
        self.assertEqual(self.client.get(f"/threads/{thread}", headers=other).status_code, 404)
        self.assertEqual(self.client.get(f"/threads/{thread}", headers=self.tech).json()
                         ["approval_request"]["draft_hash"], draft_hash)

        tampered = self.client.post(f"/tickets/{thread}/approve", json={"draft_hash": "0" * 64}, headers=self.tech)
        self.assertEqual(tampered.status_code, 409)
        self.assertEqual(FakeMCPClient.created, [])

    def test_approval_creates_the_ticket_once(self):
        body = self.ask().json()
        thread, draft_hash = body["thread_id"], body["approval_request"]["draft_hash"]
        done = self.client.post(f"/tickets/{thread}/approve", json={"draft_hash": draft_hash}, headers=self.tech)
        self.assertEqual(done.status_code, 200, done.text)
        self.assertEqual(done.json()["created_ticket"]["ticket_id"], "FAKE-1")
        self.assertEqual(len(FakeMCPClient.created), 1)
        again = self.client.post(f"/tickets/{thread}/approve", json={"draft_hash": draft_hash}, headers=self.tech)
        self.assertEqual(again.status_code, 409)
        self.assertEqual(len(FakeMCPClient.created), 1)

    def test_cancel_creates_nothing(self):
        body = self.ask().json()
        done = self.client.post(f"/tickets/{body['thread_id']}/cancel", headers=self.tech).json()
        self.assertEqual(done["approval_status"], "rejected")
        self.assertIn("Aucun ticket", done["final_answer"])
        self.assertEqual(FakeMCPClient.created, [])

    def test_pending_draft_survives_an_api_restart(self):
        body = self.ask().json()
        # Nouveau processus : nouveau graphe et nouvelle application sur les mêmes fichiers SQLite.
        restarted, _, restarted_workflow = make_api(self.dir, workflow=make_workflow(self.dir))
        headers = login(restarted, "tech-demo")
        pending = restarted.get(f"/threads/{body['thread_id']}", headers=headers)
        self.assertEqual(pending.status_code, 200)
        done = restarted.post(f"/tickets/{body['thread_id']}/approve",
                              json={"draft_hash": body["approval_request"]["draft_hash"]}, headers=headers)
        self.assertEqual(done.status_code, 200, done.text)
        self.assertEqual(len(FakeMCPClient.created), 1)
        restarted.close()
        restarted_workflow.close()

    def test_equipment_must_be_authorized(self):
        readonly = login(self.client, "readonly-demo")
        denied = self.ask(headers=readonly, equipment_id="PUMP-ADH-120-01")
        self.assertEqual(denied.status_code, 403)
        missing = self.client.post("/ask", data={"question": "Bonjour", "mode": "maintenance"}, headers=self.tech)
        self.assertEqual(missing.status_code, 422)

    def test_documentation_mode_and_access_by_group(self):
        body = self.client.post("/ask", data={"question": "Quelle est la puissance ?", "mode": "documentation"},
                                headers=self.tech).json()
        self.assertEqual((body["mode"], body["thread_id"]), ("documentation", None))
        self.assertEqual(body["answer_result"]["answer"]["status"], "answered")
        nobody = login(self.client, "no-access-demo")
        refused = self.client.post("/ask", data={"question": "Quelle est la puissance ?", "mode": "documentation"},
                                   headers=nobody).json()
        self.assertEqual(refused["answer_result"]["answer"]["status"], "abstained")

    def test_draft_endpoint_forces_a_ticket_request(self):
        body = self.client.post("/tickets/draft", json={"equipment_id": EQUIPMENT,
                                                        "description": "Fuite au niveau de la garniture"},
                                headers=self.tech).json()
        self.assertEqual(body["status"], "awaiting_approval")
        self.assertIn("garniture", body["approval_request"]["draft"]["description"])

    def test_stream_reports_progress_then_result(self):
        with self.client.stream("POST", "/ask", params={"stream": "true"}, headers=self.tech,
                                data={"question": INCIDENT, "mode": "maintenance", "equipment_id": EQUIPMENT}) as r:
            events = [json.loads(line) for line in r.iter_lines() if line.strip()]
        steps = [e["node"] for e in events if e["type"] == "step"]
        self.assertEqual(steps[:3], ["check_access", "plan_request", "retrieve"])
        self.assertEqual(events[-1]["type"], "result")
        self.assertEqual(events[-1]["data"]["status"], "awaiting_approval")

    def test_history_and_tickets_go_through_mcp(self):
        history = self.client.get(f"/history/{EQUIPMENT}", headers=self.tech).json()
        self.assertEqual(history["items"][0]["action"], "Inspection")
        self.assertEqual(self.client.get(f"/tickets/{EQUIPMENT}", headers=self.tech).json()["items"], [])
        self.assertEqual(FakeMCPClient.calls, ["get_equipment_history", "get_open_tickets"])

    def test_mcp_refusal_becomes_403(self):
        from maintidoc.mcp_client import MaintenanceMCPError

        class Refusing(FakeMCPClient):
            def get_equipment_history(self, equipment_id):
                raise MaintenanceMCPError("Utilisateur 'x' non autorisé pour read")

        client, _, _ = make_api(self.dir / "b", workflow=self.workflow, client_factory=Refusing)
        self.assertEqual(client.get(f"/history/{EQUIPMENT}", headers=login(client)).status_code, 403)
        client.close()

    def test_audit_event_has_metadata_only(self):
        self.ask()
        events = [e for e in read_events(self.audit_path) if e["event"] == "api_ask"]
        self.assertEqual(events[-1]["user_id"], "tech-demo")
        self.assertNotIn("vibre", json.dumps(events))


class LimitsTests(ApiTestCase):
    options = {"quota_per_hour": 2}

    def test_quota_per_user(self):
        self.assertEqual(self.ask().status_code, 200)
        self.assertEqual(self.ask().status_code, 200)
        third = self.ask()
        self.assertEqual(third.status_code, 429)
        self.assertIn("Retry-After", third.headers)
        # Le quota est individuel.
        self.assertEqual(self.ask(headers=login(self.client, "readonly-demo")).status_code, 200)

    def test_input_limits(self):
        too_long = self.ask(question="x" * (config.MAX_QUESTION_CHARS + 1))
        self.assertEqual(too_long.status_code, 413)
        not_image = self.client.post("/ask", headers=self.tech, data={"question": INCIDENT, "equipment_id": EQUIPMENT},
                                     files={"photo": ("p.png", b"not an image", "image/png")})
        self.assertEqual(not_image.status_code, 415)
        wrong_type = self.client.post("/ask", headers=self.tech, data={"question": INCIDENT, "equipment_id": EQUIPMENT},
                                      files={"photo": ("p.gif", b"GIF89a", "image/gif")})
        self.assertEqual(wrong_type.status_code, 415)
        with mock.patch.object(config, "MAX_PHOTO_BYTES", 10):
            too_big = self.client.post("/ask", headers=self.tech, data={"question": INCIDENT, "equipment_id": EQUIPMENT},
                                       files={"photo": ("p.png", png_bytes(), "image/png")})
        self.assertEqual(too_big.status_code, 413)

    def test_photo_is_read_and_passed_to_the_workflow(self):
        response = self.client.post("/ask", headers=self.tech, data={"question": INCIDENT, "equipment_id": EQUIPMENT},
                                    files={"photo": ("p.png", png_bytes(), "image/png")})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["ocr_text"], "ADH 140")
        self.assertIn("analyze_image", response.json()["tool_trace"])


class ConcurrencyTests(ApiTestCase):
    options = {"max_concurrent": 1, "llm": FakeLLM(delay=0.4)}

    def test_concurrent_requests_are_capped(self):
        results: list[int] = []
        first = threading.Thread(target=lambda: results.append(self.ask().status_code))
        first.start()
        time.sleep(0.15)
        busy = self.ask()
        first.join()
        self.assertEqual(busy.status_code, 503)
        self.assertIn("Votre demande précédente est encore en cours", busy.json()["detail"])
        self.assertEqual(results, [200])
        self.assertEqual(self.ask().status_code, 200)     # place libérée

    def test_busy_message_tells_whose_request_is_running(self):
        readonly = login(self.client, "readonly-demo")
        first = threading.Thread(target=self.ask)
        first.start()
        time.sleep(0.15)
        other = self.ask(headers=readonly)
        first.join()
        self.assertEqual(other.status_code, 503)
        self.assertIn("un autre utilisateur", other.json()["detail"])


class DocumentsApiTests(ApiTestCase):
    def test_documents_listing_and_admin_rights(self):
        listing = self.client.get("/documents", headers=self.tech).json()
        self.assertTrue(listing["can_manage"])
        readonly = login(self.client, "readonly-demo")
        refused = self.client.post("/documents", headers=readonly, data={"groups": ["lecture"]},
                                   files={"pdf": ("m.pdf", b"%PDF-1.4 x", "application/pdf")})
        self.assertEqual(refused.status_code, 403)
        self.assertEqual(self.client.post("/documents/index", headers=readonly).status_code, 403)
        not_pdf = self.client.post("/documents", headers=self.tech, data={"groups": ["lecture"]},
                                   files={"pdf": ("m.pdf", b"hello", "application/pdf")})
        self.assertEqual(not_pdf.status_code, 415)

    def test_evidence_image_refuses_paths_outside_the_image_folder(self):
        for path in ("../../.env", str(ROOT / ".env"), "data/maintenance.db", "data/images/../maintenance.db"):
            self.assertEqual(self.client.get("/evidence-image", params={"path": path},
                                             headers=self.tech).status_code, 404, path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
