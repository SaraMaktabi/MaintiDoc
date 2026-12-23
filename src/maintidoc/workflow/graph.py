"""Graphe LangGraph de MaintiDoc : consultation documentaire, MCP et ticketing.

Ordre (cahier des charges §6) :

    check_access ─(refus)──────────────────────────────────────────────┐
        │                                                              │
    plan_request (orchestrateur LLM, repli déterministe)               │
        │                                                              │
    retrieve (RRF + reranking, quarantaine des injections)             │
        │                                                              │
    analyze_image (VLM, si photo) ─(photo inexploitable)─> clarify ──┤
        │                                                              │
    get_history (MCP, si nécessaire)                                   │
        │                                                              │
    build_answer (answer_v3) ─> evidence_check (evidence_check_v2)     │
        │                         └─(clarification nécessaire)─> clarify
    verify_warranty (agent garantie, si nécessaire)                    │
        │                                                              │
    get_open_tickets (MCP, si un ticket est envisagé)                  │
        │                                                              │
    synthesize ─> decide_ticket ─(non)─────────────────────────────────┤
                      │                                                │
                  prepare_draft ─> request_approval (interrupt) ─(refus)┤
                                        │                              │
                                   create_ticket (MCP) ───────────> final_response

Budgets (§9), appliqués par `_node` et par les nœuds eux-mêmes :
- au plus 3 appels MCP (historique, tickets ouverts, création) ;
- au plus 6 appels au modèle (orchestrateur, VLM, réponse, vérification, garantie) ;
  quand le budget manque, l'étape optionnelle bascule sur un repli sans modèle ;
- au plus 60 s de traitement automatique : somme des durées des nœuds, donc hors
  attente humaine. Au-delà, les nœuds suivants ne font plus rien et le workflow
  se termine proprement dans `final_response`, sans ticket.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from functools import lru_cache
from typing import Any, Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from maintidoc import budget as B
from maintidoc.answering import (
    DraftAnswer,
    analyze_photo,
    compose_answer,
    finalize_answer,
    guard_request,
    ollama_structured,
    prompt_refs,
    quarantine_uncertainty,
    screen_evidence,
    to_evidence,
    verify_answer,
)
from maintidoc.audit import log_event
from maintidoc.config import EVIDENCE_LLM_CHECK, LLM_MODEL, RERANKER_MODE, VLM_MODEL
from maintidoc.guardrails import sanitize_records
from maintidoc.mcp_client import MaintenanceMCPClient
from maintidoc.presentation import fix_elisions, sources_line, strip_citations
from maintidoc.multi_agent import orchestrator_synthesize
from maintidoc.prompts import load_prompt, render
from maintidoc.schemas import (
    Answer,
    AnswerResult,
    Evidence,
    LLMAnswer,
    RequestPlan,
    RunInfo,
    VisualObservation,
)
from maintidoc.security import draft_hash, issue_approval_token
from maintidoc.warranty_service import check_warranty
from maintidoc.workflow.state import MaintenanceState

ClientFactory = Callable[[str], Any]
GroupsProvider = Callable[[str], list[str]]
WarrantyAgent = Callable[[str], dict[str, Any]]


# Repli déterministe de l'orchestrateur (et filet de sécurité si le LLM se trompe).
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
    "maintenance corrective",
)
TICKET_MARKERS = ("ticket", "intervention", "bon de travail")


def _default_client_factory(user_id: str) -> MaintenanceMCPClient:
    import os

    return MaintenanceMCPClient(
        user_id,
        transport=os.getenv("MAINTIDOC_MCP_TRANSPORT", "streamable-http"),
    )


@lru_cache(maxsize=1)
def _store():
    from maintidoc.maintenance_store import MaintenanceStore

    return MaintenanceStore()


def _default_groups(user_id: str) -> list[str]:
    return _store().get_user_groups(user_id)


def _default_warranty_agent(equipment_id: str) -> dict[str, Any]:
    from maintidoc.multi_agent import run_warranty_verifier

    return run_warranty_verifier(equipment_id=equipment_id)


def _make_title(equipment_id: str, question: str) -> str:
    """Titre du ticket selon le gabarit versionné prompts/ticket_draft_v2.yaml."""
    template = load_prompt("ticket_draft")
    normalized = question.lower()
    subject = template.extra["default_subject"]
    for rule in template.extra["subjects"]:
        if any(keyword in normalized for keyword in rule["keywords"]):
            subject = rule["subject"]
            break
    return render(template.extra["title"], subject=subject, equipment_id=equipment_id)


def deterministic_plan(question: str) -> RequestPlan:
    """Routage par mots-clés, utilisé si le LLM échoue ou si le budget est épuisé."""
    normalized = question.lower()
    if any(marker in normalized for marker in TICKET_MARKERS):
        intent = "demande_ticket"
    elif any(marker in normalized for marker in INCIDENT_MARKERS):
        intent = "incident"
    else:
        intent = "question_documentaire"
    operational = intent != "question_documentaire"
    return RequestPlan(
        intent=intent,
        needs_history=operational,
        needs_warranty=operational,
        wants_ticket=operational,
        reason="Routage déterministe par mots-clés.",
    )


def _plan_text(plan: RequestPlan, equipment_id: str, photo: bool, source: str) -> str:
    steps = ["recherche documentaire" + (" et analyse de la photo" if photo else "")]
    if plan.needs_history:
        steps.append("historique MCP")
    if plan.needs_warranty:
        steps.append("garantie")
    if plan.wants_ticket:
        steps.append("brouillon de ticket soumis à approbation")
    origin = "décision du modèle" if source == "llm" else "routage déterministe"
    return (
        f"Demande « {plan.intent.replace('_', ' ')} » sur {equipment_id} ({origin}) : "
        f"{', '.join(steps)}. {plan.reason}".strip()
    )


def _format_troubleshooting(answer: Answer) -> str:
    parts = [answer.answer]
    if answer.uncertainties:
        parts.append("**Incertitudes**\n" + "\n".join(f"- {u}" for u in answer.uncertainties))
    if answer.clarification_question:
        parts.append(f"**Question de clarification** : {answer.clarification_question}")
    return "\n\n".join(parts)


def _ticket_diagnosis(state: MaintenanceState) -> tuple[str, str]:
    """Diagnostic du ticket : la réponse sourcée seule, citations listées une fois.

    La synthèse (`diagnosis`) contient déjà garantie et historique : le gabarit du
    ticket les ajoute lui-même, on ne la réutilise donc pas ici.
    """
    if not state.get("answer"):
        return "Aucun diagnostic documentaire disponible.", "aucune"
    answer = Answer(**state["answer"])
    evidence = state.get("evidence", [])
    cited_keys = {(c.document_id, c.page, c.element_id) for c in answer.citations}
    cited = [e for e in evidence if (e["document_id"], e["page"], e["element_id"]) in cited_keys]
    parts = [strip_citations(answer.answer, evidence)]
    if answer.uncertainties:
        parts.append("Incertitudes :\n" + "\n".join(f"- {u}" for u in answer.uncertainties))
    return "\n\n".join(parts), sources_line(cited) or "aucune"


def build_workflow_graph(
    *,
    llm: Callable[..., Any] | None = None,
    vlm: Callable[..., VisualObservation] | None = None,
    retriever: Callable[..., Any] | None = None,
    groups_provider: GroupsProvider | None = None,
    client_factory: ClientFactory | None = None,
    warranty_agent: WarrantyAgent | None = None,
    limits: B.BudgetLimits | None = None,
    evidence_llm_check: bool = EVIDENCE_LLM_CHECK,
    reranker_mode: str = RERANKER_MODE,
    checkpointer: Any | None = None,
):
    """Construit le graphe. Toutes les dépendances sont injectables (tests sans Ollama)."""
    from maintidoc.retrieval import retrieve_evidence
    from maintidoc.vlm import analyze_image

    client_factory = client_factory or _default_client_factory
    groups_provider = groups_provider or _default_groups
    warranty_agent = warranty_agent or _default_warranty_agent
    retriever = retriever or retrieve_evidence
    vlm = vlm or analyze_image
    limits = limits or B.BudgetLimits()
    checkpointer = checkpointer or InMemorySaver()

    def usage_of(state: MaintenanceState) -> dict[str, float]:
        return state.get("usage") or B.new_usage()

    def model_left(state: MaintenanceState) -> int:
        return int(B.remaining(usage_of(state), limits, B.MODEL))

    def llm_for(state: MaintenanceState):
        """LLM injecté (tests) ou Ollama, avec un délai borné par le budget de temps."""
        if llm is not None:
            return llm
        timeout = max(5.0, B.remaining(usage_of(state), limits, B.SECONDS))
        return lambda system, user, schema: ollama_structured(system, user, schema, timeout=timeout)

    def _node(name: str, fn: Callable[[MaintenanceState], dict], *, always: bool = False):
        """Chronomètre le nœud et applique le budget de temps avant de l'exécuter."""

        def run(state: MaintenanceState) -> dict[str, Any]:
            usage = usage_of(state)
            if not always:
                if state.get("stop_reason"):
                    return {}
                if usage.get(B.SECONDS, 0) >= limits.max_seconds:
                    message = B.exceeded_message(B.SECONDS, limits)
                    log_event("budget_exceeded", user_id=state["user_id"], resource=B.SECONDS, node=name)
                    return {"stop_reason": message, "security_events": [f"budget:{B.SECONDS}"]}
            started = time.monotonic()
            update = fn(state) or {}
            elapsed = time.monotonic() - started
            update["usage"] = B.spend(update.get("usage", usage), B.SECONDS, elapsed)
            return update

        run.__name__ = name
        return run

    def mcp_call(state: MaintenanceState, tool: str, call: Callable[[Any], Any]):
        """Appel MCP compté. Renvoie (résultat, mise à jour d'état) ; résultat None si refusé."""
        usage = usage_of(state)
        if not B.can_spend(usage, limits, B.MCP):
            message = B.exceeded_message(B.MCP, limits)
            log_event("budget_exceeded", user_id=state["user_id"], resource=B.MCP, tool=tool)
            return None, {"stop_reason": message, "security_events": [f"budget:{B.MCP}"]}
        update = {"usage": B.spend(usage, B.MCP), "tool_trace": [tool]}
        client = client_factory(state["user_id"])
        return call(client), update

    # ---------- Nœuds ----------

    def check_access(state: MaintenanceState) -> dict[str, Any]:
        groups = groups_provider(state["user_id"])
        refusal, reason = guard_request(state["question"], groups)
        update: dict[str, Any] = {"user_groups": groups, "usage": usage_of(state)}
        if refusal is not None:
            log_event("request_refused", user_id=state["user_id"], reason=reason)
            update.update({
                "stop_reason": refusal.answer,
                "answer": refusal.model_dump(),
                "security_events": [reason],
            })
        return update

    def plan_request(state: MaintenanceState) -> dict[str, Any]:
        usage = usage_of(state)
        plan, source = None, "deterministic"
        if B.can_spend(usage, limits, B.MODEL):
            prompt = load_prompt("orchestrator_plan")
            usage = B.spend(usage, B.MODEL)
            try:
                plan = llm_for(state)(
                    prompt.system,
                    prompt.render_user(
                        question=state["question"],
                        equipment_id=state["equipment_id"],
                        has_photo="oui" if state.get("photo_path") else "non",
                    ),
                    RequestPlan,
                )
                source = "llm"
            except Exception:
                plan = None
        fallback = deterministic_plan(state["question"])
        if plan is None:
            plan = fallback
        elif fallback.intent == "demande_ticket" and not plan.wants_ticket:
            # Une demande explicite de ticket n'est jamais ignorée par le modèle.
            plan = plan.model_copy(update={"wants_ticket": True, "needs_history": True})
        return {
            "usage": usage,
            "plan": plan.model_dump(),
            "plan_source": source,
            "orchestrator_plan": _plan_text(plan, state["equipment_id"], bool(state.get("photo_path")), source),
            "needs_troubleshooting": True,
            "needs_warranty": plan.needs_warranty,
        }

    def retrieve(state: MaintenanceState) -> dict[str, Any]:
        output = retriever(
            state["question"],
            groups=state.get("user_groups", []),
            photo_path=state.get("photo_path"),
            mode=reranker_mode,
        )
        evidence, quarantined = screen_evidence(to_evidence(output))
        update: dict[str, Any] = {
            "evidence": [e.model_dump() for e in evidence],
            "quarantined": quarantined,
            "reranker": output.reranker,
            "pre_uncertainties": [],
            "tool_trace": ["retrieve_evidence"],
            "document_tool_calls": [{
                "name": "retrieve_evidence",
                "args": {"query": state["question"], "photo": bool(state.get("photo_path"))},
            }],
            "document_tool_results": [{
                "name": "retrieve_evidence",
                "content": "\n".join(f"[{e.ref}] {e.label}" for e in evidence) or "(aucune preuve)",
            }],
        }
        if quarantined:
            log_event("injection_quarantined", user_id=state["user_id"], source="documents", count=len(quarantined))
            update["pre_uncertainties"] = [quarantine_uncertainty(quarantined)]
            update["security_events"] = ["injection_quarantined"]
        return update

    def analyze_image_node(state: MaintenanceState) -> dict[str, Any]:
        usage = usage_of(state)
        uncertainties = list(state.get("pre_uncertainties", []))
        if not B.can_spend(usage, limits, B.MODEL):
            uncertainties.append("Analyse visuelle non effectuée : budget d'appels au modèle épuisé.")
            return {"pre_uncertainties": uncertainties}
        evidence = [Evidence(**e) for e in state.get("evidence", [])]
        step = analyze_photo(
            state["photo_path"], state["question"], evidence,
            vlm=vlm, ocr_text=state.get("ocr_text", ""),
        )
        update: dict[str, Any] = {
            "usage": B.spend(usage, B.MODEL, step.model_calls),
            "visual_observation": step.observation.model_dump() if step.observation else None,
            "pre_uncertainties": uncertainties + step.uncertainties,
            "tool_trace": ["analyze_image"],
        }
        if step.injection_blocked:
            log_event("injection_quarantined", user_id=state["user_id"], source="image")
            update["security_events"] = ["injection_in_image"]
        if step.clarification is not None:
            update["answer"] = step.clarification.model_dump()
        return update

    def get_history(state: MaintenanceState) -> dict[str, Any]:
        try:
            history, update = mcp_call(
                state, "get_equipment_history",
                lambda client: client.get_equipment_history(state["equipment_id"]),
            )
        except Exception as exc:
            return {
                "equipment_history": [],
                "usage": B.spend(usage_of(state), B.MCP),
                "tool_trace": ["get_equipment_history"],
                "workflow_error": f"Consultation historique refusée ou impossible: {exc}",
            }
        if history is None:
            return update
        history, neutralized = sanitize_records(history, ("description", "action", "technician"))
        if neutralized:
            log_event("injection_quarantined", user_id=state["user_id"], source="mcp", count=neutralized)
            update["security_events"] = ["injection_in_mcp"]
        update["equipment_history"] = history
        return update

    def build_answer(state: MaintenanceState) -> dict[str, Any]:
        evidence = [Evidence(**e) for e in state.get("evidence", [])]
        observation = (
            VisualObservation(**state["visual_observation"]) if state.get("visual_observation") else None
        )
        usage = usage_of(state)
        if not evidence:
            draft = DraftAnswer(
                status="abstained",
                text="Je ne trouve pas d'information pertinente dans les documents accessibles.",
                llm_answer=None,
                uncertainties=["Aucune source suffisamment pertinente n'a été retrouvée."],
            )
            return {"draft": _draft_to_state(draft)}
        if model_left(state) < 1:
            message = B.exceeded_message(B.MODEL, limits)
            log_event("budget_exceeded", user_id=state["user_id"], resource=B.MODEL, node="build_answer")
            answer = Answer(status="abstained", answer=f"{message} Aucune réponse n'a été générée.")
            return {"stop_reason": message, "answer": answer.model_dump(), "security_events": [f"budget:{B.MODEL}"]}
        draft = compose_answer(
            state["question"], evidence, observation,
            llm=llm_for(state), max_calls=min(2, model_left(state)),
            history=state.get("equipment_history"),
        )
        return {
            "draft": _draft_to_state(draft),
            "usage": B.spend(usage, B.MODEL, draft.model_calls),
            "tool_trace": ["generate_answer"],
        }

    def evidence_check(state: MaintenanceState) -> dict[str, Any]:
        draft = _draft_from_state(state["draft"], state.get("evidence", []))
        usage = usage_of(state)
        verification = None
        update: dict[str, Any] = {}
        if evidence_llm_check and draft.status == "answered" and draft.cited:
            if model_left(state) >= 1:
                verification = verify_answer(draft, llm=llm_for(state), max_calls=min(2, model_left(state)))
                usage = B.spend(usage, B.MODEL, verification.model_calls)
                update["tool_trace"] = ["evidence_check"]
            else:
                draft.uncertainties.append(
                    "Vérification des preuves non effectuée : budget d'appels au modèle épuisé."
                )
        answer = finalize_answer(draft, verification, extra_uncertainties=state.get("pre_uncertainties", []))
        update.update({"answer": answer.model_dump(), "usage": usage})
        if verification is not None:
            update["draft"] = {**state["draft"], "unsupported": verification.unsupported}
        return update

    def clarify(state: MaintenanceState) -> dict[str, Any]:
        answer = Answer(**state["answer"])
        return {
            "ticket_required": False,
            "decision_reason": (
                "Une précision est nécessaire avant toute conclusion ou tout ticket : "
                f"{answer.clarification_question or 'précisez la demande.'}"
            ),
        }

    def verify_warranty(state: MaintenanceState) -> dict[str, Any]:
        usage = usage_of(state)
        equipment_id = state["equipment_id"]
        if B.can_spend(usage, limits, B.MODEL):
            usage = B.spend(usage, B.MODEL)
            try:
                result = warranty_agent(equipment_id)
                return {
                    "usage": usage,
                    "warranty_result": fix_elisions(result.get("answer", "")),
                    "specialist_tool_calls": result.get("tool_calls", []),
                    "specialist_tool_results": result.get("tool_results", []),
                    "tool_trace": ["verify_equipment_warranty"],
                }
            except Exception as exc:
                note = f" (agent garantie indisponible : {exc})"
        else:
            note = " (budget modèle épuisé : vérification directe sans agent)"
        warranty = check_warranty(equipment_id)
        return {
            "usage": usage,
            "warranty_result": f"Statut de garantie : {warranty['status']}. {warranty.get('message', '')}{note}".strip(),
            "specialist_tool_calls": [{"name": "verify_equipment_warranty", "args": {"equipment_id": equipment_id}}],
            "specialist_tool_results": [],
            "tool_trace": ["verify_equipment_warranty"],
        }

    def get_open_tickets(state: MaintenanceState) -> dict[str, Any]:
        if state.get("workflow_error"):
            return {"open_tickets": []}
        try:
            tickets, update = mcp_call(
                state, "get_open_tickets",
                lambda client: client.get_open_tickets(state["equipment_id"]),
            )
        except Exception as exc:
            return {
                "open_tickets": [],
                "usage": B.spend(usage_of(state), B.MCP),
                "tool_trace": ["get_open_tickets"],
                "workflow_error": f"Consultation tickets refusée ou impossible: {exc}",
            }
        if tickets is None:
            return update
        tickets, neutralized = sanitize_records(tickets, ("title", "description"))
        if neutralized:
            update["security_events"] = ["injection_in_mcp"]
        update["open_tickets"] = tickets
        return update

    def synthesize(state: MaintenanceState) -> dict[str, Any]:
        answer = Answer(**state["answer"])
        troubleshooting = _format_troubleshooting(answer)
        warranty = state.get("warranty_result", "Garantie non vérifiée (non nécessaire pour cette demande).")
        diagnosis = orchestrator_synthesize(
            question=state["question"],
            troubleshooting=troubleshooting,
            warranty=warranty,
            history=state.get("equipment_history", []),
        )
        # Disponible dès maintenant : l'interface l'affiche pendant l'attente d'approbation.
        return {
            "troubleshooting_result": troubleshooting,
            "diagnosis": diagnosis,
            "answer_result": _answer_result(state, answer),
        }

    def decide_ticket(state: MaintenanceState) -> dict[str, Any]:
        plan = RequestPlan(**state["plan"])
        if state.get("workflow_error"):
            return {
                "ticket_required": False,
                "decision_reason": "Le workflow est arrêté car un contrôle MCP a échoué.",
            }
        if not plan.wants_ticket:
            return {
                "ticket_required": False,
                "decision_reason": "La demande est informative; aucun ticket n'est proposé.",
            }
        if state.get("open_tickets"):
            ticket_ids = ", ".join(t["ticket_id"] for t in state["open_tickets"])
            return {
                "ticket_required": False,
                "decision_reason": f"Un ticket est déjà ouvert ({ticket_ids}); doublon évité.",
            }
        if not B.can_spend(usage_of(state), limits, B.MCP):
            return {
                "ticket_required": False,
                "decision_reason": (
                    "Ticket non proposé : le budget MCP de la demande ne permettrait pas de le créer."
                ),
            }
        return {
            "ticket_required": True,
            "decision_reason": "Un incident nécessitant une vérification humaine a été détecté.",
        }

    def prepare_draft(state: MaintenanceState) -> dict[str, Any]:
        history_lines = [
            f"- {item['event_date']} — {item['action']}: {item['description']}"
            for item in state.get("equipment_history", [])[:3]
        ]
        history_text = "\n".join(history_lines) or "- Aucun historique disponible."
        title = _make_title(state["equipment_id"], state["question"])
        diagnosis, sources = _ticket_diagnosis(state)
        warranty = state.get("warranty_result", "Garantie non vérifiée.")
        description = render(
            load_prompt("ticket_draft").extra["description"],
            question=state["question"],
            diagnosis=diagnosis,
            sources=sources,
            warranty=warranty,
            history=history_text,
        ).rstrip("\n")
        ticket = {"title": title, "description": description}
        return {
            "ticket_draft": ticket,
            "draft_hash": draft_hash(state["equipment_id"], title, description),
        }

    def request_approval(state: MaintenanceState) -> dict[str, Any]:
        draft = state["ticket_draft"]
        expected_hash = draft_hash(state["equipment_id"], draft["title"], draft["description"])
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
            log_event("approval_rejected", user_id=state["user_id"], equipment_id=state["equipment_id"])
            return {"approval_status": "rejected"}
        if decision.get("user_id") != state["user_id"]:
            log_event("approval_invalid", user_id=state["user_id"], reason="other_user")
            return {
                "approval_status": "invalid",
                "workflow_error": "L'approbation appartient à un autre utilisateur.",
            }
        if decision.get("draft_hash") != expected_hash:
            log_event("approval_invalid", user_id=state["user_id"], reason="hash_mismatch")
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
        draft = state["ticket_draft"]
        try:
            ticket, update = mcp_call(
                state, "create_ticket",
                lambda client: client.create_ticket(
                    state["equipment_id"], draft["title"], draft["description"], state["approval_token"],
                ),
            )
        except Exception as exc:
            return {
                "usage": B.spend(usage_of(state), B.MCP),
                "tool_trace": ["create_ticket"],
                "workflow_error": f"Création du ticket refusée ou impossible: {exc}",
            }
        if ticket is None:
            return update
        update["created_ticket"] = ticket
        return update

    def final_response(state: MaintenanceState) -> dict[str, Any]:
        update: dict[str, Any] = {}
        if state.get("created_ticket"):
            ticket = state["created_ticket"]
            replay = " (réponse idempotente)" if ticket.get("idempotent_replay") else ""
            message = (
                f"Ticket **{ticket['ticket_id']}** créé avec le statut "
                f"**{ticket['status']}**{replay}."
            )
        elif state.get("stop_reason"):
            message = f"Workflow arrêté : {state['stop_reason']} Aucun ticket n'a été créé."
        elif state.get("approval_status") == "rejected":
            message = "Brouillon refusé. Aucun ticket n'a été créé."
        elif state.get("workflow_error"):
            message = f"Workflow arrêté: {state['workflow_error']} Aucun ticket n'a été créé."
        else:
            message = state.get("decision_reason", "Aucun ticket n'a été créé.")
        update["final_answer"] = message

        if state.get("answer"):
            answer = Answer(**state["answer"])
            if not state.get("diagnosis"):
                update["troubleshooting_result"] = _format_troubleshooting(answer)
                update["diagnosis"] = update["troubleshooting_result"]
            update["answer_result"] = _answer_result(state, answer)

        usage = usage_of(state)
        log_event(
            "workflow_completed",
            user_id=state["user_id"],
            equipment_id=state["equipment_id"],
            status=state["answer"]["status"] if state.get("answer") else None,
            tools=state.get("tool_trace", []),
            usage=usage,
            stop_reason=state.get("stop_reason"),
            security=state.get("security_events") or None,
            ticket=(state.get("created_ticket") or {}).get("ticket_id"),
            approval=state.get("approval_status"),
            question=state["question"],
        )
        return update

    def _answer_result(state: MaintenanceState, answer: Answer) -> dict[str, Any]:
        draft = state.get("draft") or {}
        photo = bool(state.get("photo_path"))
        usage = usage_of(state)
        run = RunInfo(
            llm_model=LLM_MODEL,
            vlm_model=VLM_MODEL if photo else None,
            prompts={
                **prompt_refs(photo=photo, checked="unsupported" in draft),
                "orchestrator_plan": load_prompt("orchestrator_plan").ref,
            },
            reranker=state.get("reranker", "-"),
            index_version=_index_version(),
            llm_calls=int(usage.get(B.MODEL, 0)),
            latency_s=round(float(usage.get(B.SECONDS, 0)), 2),
        )
        return AnswerResult(
            answer=answer,
            evidence=[Evidence(**e) for e in state.get("evidence", [])],
            visual_observation=(
                VisualObservation(**state["visual_observation"]) if state.get("visual_observation") else None
            ),
            dropped_citations=draft.get("dropped", []),
            unsupported_claims=draft.get("unsupported", []),
            run=run,
        ).model_dump()

    # ---------- Routage ----------

    def stopped(state: MaintenanceState) -> bool:
        return bool(state.get("stop_reason"))

    def after_access(state) -> Literal["plan_request", "final_response"]:
        return "final_response" if stopped(state) else "plan_request"

    def after_retrieve(state) -> Literal["analyze_image", "get_history", "build_answer", "final_response"]:
        if stopped(state):
            return "final_response"
        if state.get("photo_path"):
            return "analyze_image"
        return "get_history" if state["plan"].get("needs_history") else "build_answer"

    def after_image(state) -> Literal["clarify", "get_history", "build_answer", "final_response"]:
        if stopped(state):
            return "final_response"
        if state.get("answer"):          # photo inexploitable : clarification immédiate
            return "clarify"
        return "get_history" if state["plan"].get("needs_history") else "build_answer"

    def after_build(state) -> Literal["evidence_check", "final_response"]:
        return "final_response" if stopped(state) else "evidence_check"

    def after_check(state) -> Literal["clarify", "verify_warranty", "get_open_tickets", "synthesize", "final_response"]:
        if stopped(state):
            return "final_response"
        if state["answer"]["status"] == "needs_clarification":
            return "clarify"
        if state["plan"].get("needs_warranty"):
            return "verify_warranty"
        return "get_open_tickets" if state["plan"].get("wants_ticket") else "synthesize"

    def after_warranty(state) -> Literal["get_open_tickets", "synthesize", "final_response"]:
        if stopped(state):
            return "final_response"
        return "get_open_tickets" if state["plan"].get("wants_ticket") else "synthesize"

    def after_decision(state) -> Literal["prepare_draft", "final_response"]:
        return "prepare_draft" if state.get("ticket_required") and not stopped(state) else "final_response"

    def after_approval(state) -> Literal["create_ticket", "final_response"]:
        return "create_ticket" if state.get("approval_status") == "approved" else "final_response"

    builder = StateGraph(MaintenanceState)
    for name, fn, always in (
        ("check_access", check_access, False),
        ("plan_request", plan_request, False),
        ("retrieve", retrieve, False),
        ("analyze_image", analyze_image_node, False),
        ("get_history", get_history, False),
        ("build_answer", build_answer, False),
        ("evidence_check", evidence_check, False),
        ("clarify", clarify, False),
        ("verify_warranty", verify_warranty, False),
        ("get_open_tickets", get_open_tickets, False),
        ("synthesize", synthesize, False),
        ("decide_ticket", decide_ticket, False),
        ("prepare_draft", prepare_draft, False),
        ("request_approval", request_approval, False),
        ("create_ticket", create_ticket, False),
        ("final_response", final_response, True),
    ):
        builder.add_node(name, _node(name, fn, always=always))

    builder.add_edge(START, "check_access")
    builder.add_conditional_edges("check_access", after_access)
    builder.add_edge("plan_request", "retrieve")
    builder.add_conditional_edges("retrieve", after_retrieve)
    builder.add_conditional_edges("analyze_image", after_image)
    builder.add_edge("get_history", "build_answer")
    builder.add_conditional_edges("build_answer", after_build)
    builder.add_conditional_edges("evidence_check", after_check)
    builder.add_edge("clarify", "final_response")
    builder.add_conditional_edges("verify_warranty", after_warranty)
    builder.add_edge("get_open_tickets", "synthesize")
    builder.add_edge("synthesize", "decide_ticket")
    builder.add_conditional_edges("decide_ticket", after_decision)
    builder.add_edge("prepare_draft", "request_approval")
    builder.add_conditional_edges("request_approval", after_approval)
    builder.add_edge("create_ticket", "final_response")
    builder.add_edge("final_response", END)
    return builder.compile(checkpointer=checkpointer)


def _index_version() -> str:
    try:
        from maintidoc import vector_store

        return vector_store.index_version()
    except Exception:
        return "-"


def _draft_to_state(draft: DraftAnswer) -> dict[str, Any]:
    return {
        "status": draft.status,
        "text": draft.text,
        "llm_answer": draft.llm_answer.model_dump() if draft.llm_answer else None,
        "cited": [e.ref for e in draft.cited],
        "dropped": draft.dropped,
        "uncertainties": draft.uncertainties,
        "error": draft.error,
    }


def _draft_from_state(data: dict[str, Any], evidence: list[dict[str, Any]]) -> DraftAnswer:
    by_ref = {e["ref"]: Evidence(**e) for e in evidence}
    return DraftAnswer(
        status=data["status"],
        text=data["text"],
        llm_answer=LLMAnswer(**data["llm_answer"]) if data.get("llm_answer") else None,
        cited=[by_ref[r] for r in data.get("cited", []) if r in by_ref],
        dropped=list(data.get("dropped", [])),
        uncertainties=list(data.get("uncertainties", [])),
        error=data.get("error"),
    )
