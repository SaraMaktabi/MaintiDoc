"""Construction du graphe LangGraph de consultation et de ticketing."""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from maintidoc.mcp_client import MaintenanceMCPClient
from maintidoc.multi_agent import (
    orchestrator_plan,
    orchestrator_synthesize,
    run_troubleshooter,
    run_warranty_verifier,
)
from maintidoc.security import draft_hash, issue_approval_token
from maintidoc.warranty_service import check_warranty
from maintidoc.workflow.state import MaintenanceState


Analyzer = Callable[[str, str | None], dict[str, Any]]
ClientFactory = Callable[[str], Any]


INCIDENT_MARKERS = (
    "panne",
    "anormal",
    "vibration",
    "vibre",
    "fuite",
    "bruit",
    "surchauff",
    "ne démarre",
    "ne demarre",
    "ne pompe pas",
    "ticket",
    "intervention",
    "maintenance corrective",
)


def _default_client_factory(user_id: str) -> MaintenanceMCPClient:
    return MaintenanceMCPClient(
        user_id,
        transport=os.getenv("MAINTIDOC_MCP_TRANSPORT", "streamable-http"),
    )


def _make_title(equipment_id: str, question: str) -> str:
    normalized = question.lower()
    if "vibr" in normalized or "bruit" in normalized:
        subject = "Vibrations ou bruit anormal"
    elif "fuite" in normalized:
        subject = "Contrôle d'une fuite"
    elif "surchauff" in normalized:
        subject = "Surchauffe de l'équipement"
    elif "démarre" in normalized or "demarre" in normalized:
        subject = "Défaut de démarrage"
    elif "ne pompe pas" in normalized:
        subject = "Pompe sans débit"
    else:
        subject = "Intervention de maintenance à vérifier"
    return f"{subject} — {equipment_id}"


def build_workflow_graph(
    *,
    analyzer: Analyzer | None = None,
    client_factory: ClientFactory | None = None,
    checkpointer: Any | None = None,
):
    legacy_analyzer = analyzer
    client_factory = client_factory or _default_client_factory
    checkpointer = checkpointer or InMemorySaver()

    def plan_request(state: MaintenanceState) -> dict[str, Any]:
        if legacy_analyzer is not None:
            return {
                "orchestrator_plan": "Dépannage documentaire, garantie, historique et tickets ouverts.",
                "needs_troubleshooting": True,
                "needs_warranty": True,
            }
        result = orchestrator_plan(
            question=state["question"],
            equipment_id=state["equipment_id"],
            photo_path=state.get("photo_path"),
        )
        return {
            "orchestrator_plan": result["plan"],
            "needs_troubleshooting": result["needs_troubleshooting"],
            "needs_warranty": result["needs_warranty"],
        }

    def troubleshoot(state: MaintenanceState) -> dict[str, Any]:
        try:
            if legacy_analyzer is not None:
                result = legacy_analyzer(state["question"], state.get("photo_path"))
            else:
                client = client_factory(state["user_id"])
                result = run_troubleshooter(
                    question=state["question"],
                    equipment_id=state["equipment_id"],
                    user_id=state["user_id"],
                    photo_path=state.get("photo_path"),
                    mcp_client=client,
                )
            update: dict[str, Any] = {
                "troubleshooting_result": result.get("answer", ""),
                "document_tool_calls": result.get("tool_calls", []),
                "document_tool_results": result.get("tool_results", []),
            }
            if result.get("error"):
                update["workflow_error"] = f"Analyse documentaire: {result['error']}"
            return update
        except Exception as exc:
            return {
                "troubleshooting_result": "Analyse documentaire indisponible.",
                "document_tool_calls": [],
                "document_tool_results": [],
                "workflow_error": f"Agent dépanneur: {exc}",
            }

    def verify_warranty(state: MaintenanceState) -> dict[str, Any]:
        try:
            if legacy_analyzer is not None:
                warranty = check_warranty(state["equipment_id"])
                result = {
                    "answer": (
                        f"Statut de garantie: {warranty['status']}. "
                        f"{warranty.get('message', '')}"
                    ).strip(),
                    "tool_calls": [{
                        "name": "verify_equipment_warranty",
                        "args": {"equipment_id": state["equipment_id"]},
                    }],
                    "tool_results": [{
                        "name": "verify_equipment_warranty",
                        "content": json.dumps(warranty, ensure_ascii=False),
                    }],
                }
            else:
                result = run_warranty_verifier(equipment_id=state["equipment_id"])
            return {
                "warranty_result": result.get("answer", ""),
                "specialist_tool_calls": result.get("tool_calls", []),
                "specialist_tool_results": result.get("tool_results", []),
            }
        except Exception as exc:
            return {
                "warranty_result": "Vérification de garantie indisponible.",
                "specialist_tool_calls": [],
                "specialist_tool_results": [],
                "workflow_error": f"Agent garantie: {exc}",
            }

    def get_history(state: MaintenanceState) -> dict[str, Any]:
        try:
            client = client_factory(state["user_id"])
            history = client.get_equipment_history(state["equipment_id"])
            return {"equipment_history": history}
        except Exception as exc:
            return {
                "equipment_history": [],
                "workflow_error": f"Consultation historique refusée ou impossible: {exc}",
            }

    def get_open_tickets(state: MaintenanceState) -> dict[str, Any]:
        if state.get("workflow_error") and not state.get("equipment_history"):
            return {"open_tickets": []}
        try:
            client = client_factory(state["user_id"])
            tickets = client.get_open_tickets(state["equipment_id"])
            return {"open_tickets": tickets}
        except Exception as exc:
            return {
                "open_tickets": [],
                "workflow_error": f"Consultation tickets refusée ou impossible: {exc}",
            }

    def synthesize_results(state: MaintenanceState) -> dict[str, Any]:
        troubleshooting = state.get(
            "troubleshooting_result", "Aucun diagnostic documentaire disponible."
        )
        warranty = state.get("warranty_result", "Garantie non vérifiée.")
        if legacy_analyzer is not None:
            diagnosis = (
                f"### Diagnostic documentaire\n{troubleshooting}\n\n"
                f"### Garantie\n{warranty}"
            )
        else:
            diagnosis = orchestrator_synthesize(
                question=state["question"],
                troubleshooting=troubleshooting,
                warranty=warranty,
                history=state.get("equipment_history", []),
            )
        return {"diagnosis": diagnosis}

    def decide_ticket(state: MaintenanceState) -> dict[str, Any]:
        if state.get("workflow_error"):
            return {
                "ticket_required": False,
                "decision_reason": "Le workflow est arrêté car un contrôle MCP a échoué.",
            }
        if state.get("open_tickets"):
            ticket_ids = ", ".join(t["ticket_id"] for t in state["open_tickets"])
            return {
                "ticket_required": False,
                "decision_reason": f"Un ticket est déjà ouvert ({ticket_ids}); doublon évité.",
            }
        question = state["question"].lower()
        required = any(marker in question for marker in INCIDENT_MARKERS)
        return {
            "ticket_required": required,
            "decision_reason": (
                "Un incident nécessitant une vérification humaine a été détecté."
                if required
                else "La demande est informative; aucun ticket n'est proposé."
            ),
        }

    def prepare_draft(state: MaintenanceState) -> dict[str, Any]:
        history_lines = [
            f"- {item['event_date']} — {item['action']}: {item['description']}"
            for item in state.get("equipment_history", [])[:3]
        ]
        history_text = "\n".join(history_lines) or "- Aucun historique disponible."
        title = _make_title(state["equipment_id"], state["question"])
        diagnosis = state.get("diagnosis", "Aucun diagnostic documentaire disponible.")
        warranty = state.get("warranty_result", "Garantie non vérifiée.")
        description = (
            f"Signalement du technicien:\n{state['question']}\n\n"
            f"Diagnostic documentaire:\n{diagnosis}\n\n"
            f"Vérification de garantie:\n{warranty}\n\n"
            f"Dernières interventions:\n{history_text}\n\n"
            "Action demandée: inspection par un technicien habilité et mise à jour du ticket."
        )
        ticket = {"title": title, "description": description}
        return {
            "ticket_draft": ticket,
            "draft_hash": draft_hash(state["equipment_id"], title, description),
        }

    def request_approval(state: MaintenanceState) -> dict[str, Any]:
        draft = state["ticket_draft"]
        expected_hash = draft_hash(
            state["equipment_id"], draft["title"], draft["description"]
        )
        decision = interrupt(
            {
                "type": "ticket_approval",
                "message": "Vérifiez le brouillon. Aucun ticket n'a encore été créé.",
                "user_id": state["user_id"],
                "equipment_id": state["equipment_id"],
                "draft": draft,
                "draft_hash": expected_hash,
            }
        )
        if not isinstance(decision, dict) or decision.get("action") != "approve":
            return {"approval_status": "rejected"}
        if decision.get("user_id") != state["user_id"]:
            return {
                "approval_status": "invalid",
                "workflow_error": "L'approbation appartient à un autre utilisateur.",
            }
        if decision.get("draft_hash") != expected_hash:
            return {
                "approval_status": "invalid",
                "workflow_error": "Le contenu approuvé ne correspond pas au brouillon exact.",
            }
        token = issue_approval_token(
            user_id=state["user_id"],
            equipment_id=state["equipment_id"],
            title=draft["title"],
            description=draft["description"],
        )
        return {"approval_status": "approved", "approval_token": token}

    def create_ticket(state: MaintenanceState) -> dict[str, Any]:
        try:
            draft = state["ticket_draft"]
            client = client_factory(state["user_id"])
            ticket = client.create_ticket(
                state["equipment_id"],
                draft["title"],
                draft["description"],
                state["approval_token"],
            )
            return {"created_ticket": ticket}
        except Exception as exc:
            return {"workflow_error": f"Création du ticket refusée ou impossible: {exc}"}

    def final_response(state: MaintenanceState) -> dict[str, Any]:
        if state.get("created_ticket"):
            ticket = state["created_ticket"]
            replay = " (réponse idempotente)" if ticket.get("idempotent_replay") else ""
            message = (
                f"Ticket **{ticket['ticket_id']}** créé avec le statut "
                f"**{ticket['status']}**{replay}."
            )
        elif state.get("approval_status") == "rejected":
            message = "Brouillon refusé. Aucun ticket n'a été créé."
        elif state.get("workflow_error"):
            message = f"Workflow arrêté: {state['workflow_error']} Aucun ticket n'a été créé."
        else:
            message = state.get("decision_reason", "Aucun ticket n'a été créé.")
        return {"final_answer": message}

    def route_after_decision(state: MaintenanceState) -> Literal["prepare_draft", "final_response"]:
        return "prepare_draft" if state.get("ticket_required") else "final_response"

    def route_after_approval(state: MaintenanceState) -> Literal["create_ticket", "final_response"]:
        return "create_ticket" if state.get("approval_status") == "approved" else "final_response"

    def route_after_plan(state: MaintenanceState) -> Literal["troubleshoot", "verify_warranty", "get_history"]:
        if state.get("needs_troubleshooting"):
            return "troubleshoot"
        if state.get("needs_warranty"):
            return "verify_warranty"
        return "get_history"

    def route_after_troubleshooting(state: MaintenanceState) -> Literal["verify_warranty", "get_history"]:
        return "verify_warranty" if state.get("needs_warranty") else "get_history"

    builder = StateGraph(MaintenanceState)
    builder.add_node("orchestrator_plan", plan_request)
    builder.add_node("troubleshoot", troubleshoot)
    builder.add_node("verify_warranty", verify_warranty)
    builder.add_node("get_history", get_history)
    builder.add_node("get_open_tickets", get_open_tickets)
    builder.add_node("orchestrator_synthesize", synthesize_results)
    builder.add_node("decide_ticket", decide_ticket)
    builder.add_node("prepare_draft", prepare_draft)
    builder.add_node("request_approval", request_approval)
    builder.add_node("create_ticket", create_ticket)
    builder.add_node("final_response", final_response)

    builder.add_edge(START, "orchestrator_plan")
    builder.add_conditional_edges("orchestrator_plan", route_after_plan)
    builder.add_conditional_edges("troubleshoot", route_after_troubleshooting)
    builder.add_edge("verify_warranty", "get_history")
    builder.add_edge("get_history", "get_open_tickets")
    builder.add_edge("get_open_tickets", "orchestrator_synthesize")
    builder.add_edge("orchestrator_synthesize", "decide_ticket")
    builder.add_conditional_edges("decide_ticket", route_after_decision)
    builder.add_edge("prepare_draft", "request_approval")
    builder.add_conditional_edges("request_approval", route_after_approval)
    builder.add_edge("create_ticket", "final_response")
    builder.add_edge("final_response", END)
    return builder.compile(checkpointer=checkpointer)
