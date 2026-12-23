"""API de test : vraie application FastAPI, vrais contrôles, modèles et MCP simulés.

Utilisée par les tests de l'API, de l'interface Streamlit et du bot Telegram.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MAINTIDOC_APPROVAL_SECRET", "test-only-secret-" + "x" * 32)
os.environ.setdefault("MAINTIDOC_API_SECRET", "test-only-api-secret-" + "y" * 32)
os.environ.setdefault("MAINTIDOC_BOT_KEY", "test-only-bot-key-" + "z" * 32)
os.environ.setdefault("MAINTIDOC_AUDIT_LOG", os.path.join(tempfile.gettempdir(), "maintidoc-tests-audit.jsonl"))

from fastapi.testclient import TestClient  # noqa: E402

from maintidoc.answering import answer_question  # noqa: E402
from maintidoc.api import create_app  # noqa: E402
from maintidoc.maintenance_store import MaintenanceStore  # noqa: E402
from maintidoc.workflow.graph import build_workflow_graph  # noqa: E402
from maintidoc.workflow.service import MaintenanceWorkflow, persistent_checkpointer  # noqa: E402
from tests.workflow_fakes import (  # noqa: E402
    FakeLLM, FakeMCPClient, FakeRetriever, fake_vlm, fake_warranty, groups_for,
)

DEMO_PASSWORD = "demo-password-123"
BOT_KEY = os.environ["MAINTIDOC_BOT_KEY"]


def make_store(directory: str | Path) -> MaintenanceStore:
    previous = os.environ.get("MAINTIDOC_DEMO_PASSWORD")
    os.environ["MAINTIDOC_DEMO_PASSWORD"] = DEMO_PASSWORD
    try:
        return MaintenanceStore(Path(directory) / "maintenance.db")
    finally:
        if previous is None:
            os.environ.pop("MAINTIDOC_DEMO_PASSWORD", None)
        else:
            os.environ["MAINTIDOC_DEMO_PASSWORD"] = previous


def make_workflow(directory: str | Path, *, llm: FakeLLM | None = None) -> MaintenanceWorkflow:
    """Workflow réel avec doubles, adossé au checkpointer SQLite (comme en production)."""
    return MaintenanceWorkflow(build_workflow_graph(
        llm=llm or FakeLLM(), vlm=fake_vlm(), retriever=FakeRetriever(), groups_provider=groups_for,
        client_factory=FakeMCPClient, warranty_agent=fake_warranty,
        checkpointer=persistent_checkpointer(Path(directory) / "checkpoints.db"),
    ))


def fake_answerer(question: str, **kwargs):
    return answer_question(question, llm=FakeLLM(), retriever=FakeRetriever(), vlm=fake_vlm(), **kwargs)


def make_api(directory: str | Path, *, llm: FakeLLM | None = None, workflow=None, **options):
    """Renvoie (TestClient, store, workflow)."""
    FakeMCPClient.reset()
    store = make_store(directory)
    workflow = workflow or make_workflow(directory, llm=llm)
    options.setdefault("client_factory", FakeMCPClient)
    app = create_app(
        workflow=workflow, answerer=fake_answerer, store=store, ocr=lambda path: "ADH 140", **options,
    )
    return TestClient(app), store, workflow


def login(client: TestClient, user_id: str = "tech-demo") -> dict[str, str]:
    response = client.post("/auth/token", data={"username": user_id, "password": DEMO_PASSWORD})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}
