"""Tests de l'orchestration LangGraph, du serveur MCP et de l'approbation."""

from __future__ import annotations

import os
import socket
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Secret réservé aux tests ; en dehors des tests il vient de l'environnement ou de .env.
os.environ.setdefault("MAINTIDOC_APPROVAL_SECRET", "test-only-secret-" + "x" * 32)

from langgraph.checkpoint.memory import InMemorySaver

from maintidoc.maintenance_store import AuthorizationError, MaintenanceStore
from maintidoc.mcp_client import MaintenanceMCPClient, MaintenanceMCPError
from maintidoc.multi_agent import (
    build_troubleshooter_graph,
    build_warranty_graph,
    orchestrator_synthesize,
)
from maintidoc.security import (
    ApprovalError,
    MissingSecretError,
    draft_hash,
    issue_approval_token,
    verify_approval_token,
)
from maintidoc.workflow.graph import build_workflow_graph
from maintidoc.workflow.service import MaintenanceWorkflow
from maintidoc.warranty_service import check_warranty


class ApprovalSecurityTests(unittest.TestCase):
    def test_missing_or_short_secret_is_refused(self):
        previous = os.environ.pop("MAINTIDOC_APPROVAL_SECRET")
        try:
            for value in (None, "trop-court"):
                if value is not None:
                    os.environ["MAINTIDOC_APPROVAL_SECRET"] = value
                with self.assertRaises(MissingSecretError):
                    issue_approval_token(
                        user_id="tech-demo",
                        equipment_id="PUMP-ADH-140-02",
                        title="t",
                        description="d",
                    )
        finally:
            os.environ["MAINTIDOC_APPROVAL_SECRET"] = previous

    def test_token_is_bound_to_user_equipment_and_exact_content(self):
        token = issue_approval_token(
            user_id="tech-demo",
            equipment_id="PUMP-ADH-140-02",
            title="Contrôle vibrations",
            description="Inspecter les roulements.",
        )
        payload = verify_approval_token(
            token,
            expected_user_id="tech-demo",
            equipment_id="PUMP-ADH-140-02",
            title="Contrôle vibrations",
            description="Inspecter les roulements.",
        )
        self.assertEqual(payload["sub"], "tech-demo")

        with self.assertRaises(ApprovalError):
            verify_approval_token(
                token,
                expected_user_id="tech-demo",
                equipment_id="PUMP-ADH-140-02",
                title="Contrôle vibrations MODIFIÉ",
                description="Inspecter les roulements.",
            )
        with self.assertRaises(ApprovalError):
            verify_approval_token(
                token,
                expected_user_id="autre-utilisateur",
                equipment_id="PUMP-ADH-140-02",
                title="Contrôle vibrations",
                description="Inspecter les roulements.",
            )

    def test_expired_token_is_rejected(self):
        token = issue_approval_token(
            user_id="tech-demo",
            equipment_id="PUMP-ADH-140-02",
            title="Test",
            description="Test",
            ttl_seconds=-1,
        )
        with self.assertRaises(ApprovalError):
            verify_approval_token(
                token,
                expected_user_id="tech-demo",
                equipment_id="PUMP-ADH-140-02",
                title="Test",
                description="Test",
            )


class StoreSecurityTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = MaintenanceStore(Path(self.temp_dir.name) / "maintenance.db")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_authorization_and_idempotent_creation(self):
        history = self.store.get_equipment_history("tech-demo", "PUMP-ADH-140-02")
        self.assertGreaterEqual(len(history), 1)
        with self.assertRaises(AuthorizationError):
            self.store.get_equipment_history("no-access-demo", "PUMP-ADH-140-02")

        with self.assertRaises(ApprovalError):
            self.store.create_ticket(
                caller_user_id="tech-demo",
                equipment_id="PUMP-ADH-140-02",
                title="Sans approbation",
                description="Ce ticket ne doit jamais être créé.",
                approval_token="",
            )

        title = "Contrôle vibrations"
        description = "Inspecter les roulements et la fixation."
        token = issue_approval_token(
            user_id="tech-demo",
            equipment_id="PUMP-ADH-140-02",
            title=title,
            description=description,
        )
        first = self.store.create_ticket(
            caller_user_id="tech-demo",
            equipment_id="PUMP-ADH-140-02",
            title=title,
            description=description,
            approval_token=token,
        )
        second = self.store.create_ticket(
            caller_user_id="tech-demo",
            equipment_id="PUMP-ADH-140-02",
            title=title,
            description=description,
            approval_token=token,
        )
        self.assertEqual(first["ticket_id"], second["ticket_id"])
        self.assertTrue(second["idempotent_replay"])

        readonly_token = issue_approval_token(
            user_id="readonly-demo",
            equipment_id="PUMP-ADH-140-02",
            title="Non autorisé",
            description="Ne doit pas être créé.",
        )
        with self.assertRaises(AuthorizationError):
            self.store.create_ticket(
                caller_user_id="readonly-demo",
                equipment_id="PUMP-ADH-140-02",
                title="Non autorisé",
                description="Ne doit pas être créé.",
                approval_token=readonly_token,
            )


class MCPIntegrationTests(unittest.TestCase):
    def test_real_stdio_server_client_and_creation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            previous = os.environ.get("MAINTIDOC_MAINTENANCE_DB")
            os.environ["MAINTIDOC_MAINTENANCE_DB"] = str(Path(temp_dir) / "mcp.db")
            try:
                client = MaintenanceMCPClient("tech-demo")
                self.assertEqual(
                    set(client.list_tools()),
                    {
                        "get_equipment_history",
                        "get_open_tickets",
                        "search_multimodal_documentation",
                        "create_ticket",
                    },
                )
                self.assertGreaterEqual(
                    len(client.get_equipment_history("PUMP-ADH-140-02")), 1
                )
                self.assertEqual(client.get_open_tickets("PUMP-ADH-140-02"), [])

                title = "Ticket MCP de test"
                description = "Création contrôlée via le protocole MCP."
                token = issue_approval_token(
                    user_id="tech-demo",
                    equipment_id="PUMP-ADH-140-02",
                    title=title,
                    description=description,
                )
                ticket = client.create_ticket(
                    "PUMP-ADH-140-02", title, description, token
                )
                self.assertEqual(ticket["status"], "OPEN")
                replay = client.create_ticket(
                    "PUMP-ADH-140-02", title, description, token
                )
                self.assertEqual(ticket["ticket_id"], replay["ticket_id"])
                self.assertTrue(replay["idempotent_replay"])

                unauthorized = MaintenanceMCPClient("no-access-demo")
                with self.assertRaises(MaintenanceMCPError):
                    unauthorized.get_equipment_history("PUMP-ADH-140-02")
            finally:
                if previous is None:
                    os.environ.pop("MAINTIDOC_MAINTENANCE_DB", None)
                else:
                    os.environ["MAINTIDOC_MAINTENANCE_DB"] = previous

    def test_streamable_http_transport_and_identity_header(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            previous = os.environ.get("MAINTIDOC_MAINTENANCE_DB")
            os.environ["MAINTIDOC_MAINTENANCE_DB"] = str(Path(temp_dir) / "mcp-http.db")
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            try:
                client = MaintenanceMCPClient(
                    "tech-demo",
                    transport="streamable-http",
                    server_url=f"http://127.0.0.1:{port}/mcp",
                )
                self.assertIn("get_equipment_history", client.list_tools())
                self.assertGreaterEqual(
                    len(client.get_equipment_history("PUMP-ADH-140-02")), 1
                )
            finally:
                if previous is None:
                    os.environ.pop("MAINTIDOC_MAINTENANCE_DB", None)
                else:
                    os.environ["MAINTIDOC_MAINTENANCE_DB"] = previous


class MultiAgentArchitectureTests(unittest.TestCase):
    def test_specialists_use_explicit_agent_and_tool_nodes(self):
        class StubClient:
            def search_multimodal_documentation(self, **kwargs):
                return "preuve"

        troubleshooter = build_troubleshooter_graph(
            user_id="tech-demo", mcp_client=StubClient()
        )
        warranty = build_warranty_graph()
        self.assertTrue({"agent", "tools"}.issubset(troubleshooter.get_graph().nodes))
        self.assertTrue({"agent", "tools"}.issubset(warranty.get_graph().nodes))
        synthesis = orchestrator_synthesize(
            question="Question",
            troubleshooting="Valeur 3,0 kW [Source 1 | table | page 9].",
            warranty="Garantie active.",
            history=[],
        )
        self.assertIn("[Source 1 | table | page 9]", synthesis)
        self.assertIn("verify_equipment_warranty", synthesis)

    def test_warranty_tool_covers_active_expired_and_unknown_equipment(self):
        test_day = date(2026, 12, 10)
        self.assertEqual(
            check_warranty("PUMP-ADH-140-02", today=test_day)["status"], "ACTIVE"
        )
        self.assertEqual(
            check_warranty("PUMP-ADH-120-01", today=test_day)["status"], "EXPIRED"
        )
        self.assertEqual(
            check_warranty("UNKNOWN", today=test_day)["status"], "UNKNOWN"
        )


class FakeMCPClient:
    created: list[dict] = []
    open_tickets: list[dict] = []

    def __init__(self, user_id: str):
        self.user_id = user_id

    def get_equipment_history(self, equipment_id: str):
        return [{
            "event_date": "2026-09-18",
            "action": "Inspection",
            "description": "Vibrations légères observées.",
            "technician": "TECH-04",
        }]

    def get_open_tickets(self, equipment_id: str):
        return list(self.open_tickets)

    def create_ticket(self, equipment_id, title, description, approval_token):
        verify_approval_token(
            approval_token,
            expected_user_id=self.user_id,
            equipment_id=equipment_id,
            title=title,
            description=description,
        )
        ticket = {
            "ticket_id": f"FAKE-{len(self.created) + 1}",
            "equipment_id": equipment_id,
            "title": title,
            "description": description,
            "status": "OPEN",
        }
        self.created.append(ticket)
        return ticket


def fake_analyzer(question: str, photo_path: str | None):
    return {
        "answer": "Vérifier les roulements et la fixation [Source 1].",
        "tool_calls": [{"name": "search_text", "args": {"query": question}}],
        "tool_results": [{"name": "search_text", "content": "page 25"}],
        "error": None,
    }


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        FakeMCPClient.created = []
        FakeMCPClient.open_tickets = []
        graph = build_workflow_graph(
            analyzer=fake_analyzer,
            client_factory=FakeMCPClient,
            checkpointer=InMemorySaver(),
        )
        self.workflow = MaintenanceWorkflow(graph)

    def _start_incident(self):
        return self.workflow.start(
            user_id="tech-demo",
            equipment_id="PUMP-ADH-140-02",
            question="La pompe vibre anormalement, prépare un ticket si nécessaire.",
        )

    def test_workflow_interrupts_before_creation_then_rejects(self):
        pending = self._start_incident()
        self.assertEqual(pending["status"], "awaiting_approval")
        self.assertEqual(FakeMCPClient.created, [])
        request = pending["approval_request"]
        result = self.workflow.resume(
            thread_id=pending["thread_id"],
            action="reject",
            user_id="tech-demo",
            draft_hash=request["draft_hash"],
        )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(FakeMCPClient.created, [])
        self.assertIn("Aucun ticket", result["state"]["final_answer"])

    def test_workflow_creates_only_after_exact_approval(self):
        pending = self._start_incident()
        request = pending["approval_request"]
        result = self.workflow.resume(
            thread_id=pending["thread_id"],
            action="approve",
            user_id="tech-demo",
            draft_hash=request["draft_hash"],
        )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(FakeMCPClient.created), 1)
        self.assertEqual(result["state"]["created_ticket"]["status"], "OPEN")

    def test_tampered_approval_is_rejected(self):
        pending = self._start_incident()
        result = self.workflow.resume(
            thread_id=pending["thread_id"],
            action="approve",
            user_id="tech-demo",
            draft_hash="hash-modifie",
        )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(FakeMCPClient.created, [])
        self.assertEqual(result["state"]["approval_status"], "invalid")

    def test_existing_ticket_prevents_duplicate_draft(self):
        FakeMCPClient.open_tickets = [{"ticket_id": "TCK-EXISTANT"}]
        result = self._start_incident()
        self.assertEqual(result["status"], "completed")
        self.assertIn("déjà ouvert", result["state"]["final_answer"])
        self.assertEqual(FakeMCPClient.created, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
