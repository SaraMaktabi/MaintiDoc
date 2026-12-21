"""Agents spécialisés LangGraph : dépannage, garantie et orchestration."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Annotated, Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict

from maintidoc.config import LLM_MODEL, OLLAMA_URL
from maintidoc.mcp_client import MaintenanceMCPClient
from maintidoc.prompts import load_prompt
from maintidoc.warranty_service import check_warranty


class SpecialistState(TypedDict):
    messages: Annotated[list, add_messages]


def _message_text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)


def _collect_trace(messages: list) -> tuple[list[dict], list[dict]]:
    calls: list[dict] = []
    results: list[dict] = []
    for message in messages:
        for call in getattr(message, "tool_calls", []) or []:
            calls.append({"name": call.get("name"), "args": call.get("args", {})})
        if isinstance(message, ToolMessage):
            results.append({
                "name": getattr(message, "name", "outil"),
                "content": _message_text(message),
            })
    return calls, results


def _build_specialist_graph(llm: ChatOllama, tools: list, system_prompt: str):
    """Construit un sous-graphe ReAct explicite avec un vrai ToolNode."""
    normal_model = llm.bind_tools(tools)

    def call_agent(state: SpecialistState):
        # run_* injecte un premier appel d'outil typé. Le nœud agent le laisse
        # passer au ToolNode, puis le LLM ne travaille qu'une fois sur la preuve.
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return {}
        response = normal_model.invoke(
            [SystemMessage(content=system_prompt), *state["messages"]]
        )
        return {"messages": [response]}

    builder = StateGraph(SpecialistState)
    builder.add_node("agent", call_agent)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        tools_condition,
        {"tools": "tools", "__end__": END},
    )
    builder.add_edge("tools", "agent")
    return builder.compile()


def build_troubleshooter_graph(
    *,
    user_id: str,
    mcp_client: MaintenanceMCPClient,
    llm: ChatOllama | None = None,
):
    llm = llm or ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_URL,
        temperature=0.1,
        num_ctx=8192,
        num_predict=320,
    )

    @tool
    def search_maintenance_documentation(
        query: str,
        content_type: Literal["auto", "text", "table", "image", "photo"] = "auto",
        photo_path: str = "",
    ) -> str:
        """Recherche le corpus documentaire multimodal via le serveur MCP.

        auto (par défaut) : texte, tableaux et figures fusionnés puis reclassés, et la
        photo terrain si photo_path est fourni. text, table, image ou photo pour
        restreindre la recherche à un type d'élément.
        """
        return mcp_client.search_multimodal_documentation(
            query=query,
            content_type=content_type,
            photo_path=photo_path or None,
        )

    prompt = load_prompt("troubleshooter").render_system(user_id=user_id)
    return _build_specialist_graph(llm, [search_maintenance_documentation], prompt)


def run_troubleshooter(
    *,
    question: str,
    equipment_id: str,
    user_id: str,
    photo_path: str | None,
    mcp_client: MaintenanceMCPClient,
    photo_analyzer: Callable[[str, str], Any] | None = None,
) -> dict[str, Any]:
    graph = build_troubleshooter_graph(user_id=user_id, mcp_client=mcp_client)
    photo_instruction = f"\nPhoto terrain disponible: {photo_path}" if photo_path else ""
    visual_observation: dict[str, Any] | None = None
    if photo_path:
        # Le VLM décrit la photo ; son observation est transmise à part,
        # clairement séparée des faits documentaires.
        if photo_analyzer is None:
            from maintidoc.vlm import analyze_image

            def photo_analyzer(path: str, q: str) -> Any:
                return analyze_image(path, q)
        try:
            observation = photo_analyzer(photo_path, question)
            visual_observation = observation.model_dump()
            photo_instruction += (
                "\nObservation visuelle (VLM, non documentaire — ne pas citer comme source): "
                f"{observation.description}"
            )
            if observation.visible_text:
                photo_instruction += f" | Texte visible: {observation.visible_text}"
            if not observation.image_legible or not observation.equipment_identified:
                photo_instruction += (
                    "\nLa photo est illisible ou l'équipement n'est pas identifié : "
                    "demande une précision au technicien plutôt que de conclure."
                )
        except Exception as exc:  # VLM indisponible : on continue sans observation.
            visual_observation = {"error": str(exc)}
    # Recherche initiale multimodale (RRF + reranking) : plus besoin de deviner le type.
    content_type = "auto"
    initial_tool_call = AIMessage(
        content="",
        tool_calls=[{
            "name": "search_maintenance_documentation",
            "args": {
                "query": question,
                "content_type": content_type,
                "photo_path": photo_path or "",
            },
            "id": "troubleshooting-search",
            "type": "tool_call",
        }],
    )
    result = graph.invoke({
        "messages": [
            HumanMessage(content=(
                f"Équipement: {equipment_id}\nQuestion: {question}{photo_instruction}\n"
                "Réponds strictement à cette question. N'ajoute pas d'autres défauts "
                "ou procédures simplement présents dans les passages voisins."
            )),
            initial_tool_call,
        ]
    })
    calls, outputs = _collect_trace(result["messages"])
    final = next(
        (_message_text(msg) for msg in reversed(result["messages"]) if isinstance(msg, AIMessage)),
        "",
    )
    return {
        "answer": final,
        "tool_calls": calls,
        "tool_results": outputs,
        "visual_observation": visual_observation,
    }


def build_warranty_graph(*, llm: ChatOllama | None = None):
    llm = llm or ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_URL,
        temperature=0.0,
        num_ctx=4096,
        num_predict=220,
    )

    @tool
    def verify_equipment_warranty(equipment_id: str) -> str:
        """Vérifie le contrat, la période et la couverture de garantie d'un équipement."""
        return json.dumps(check_warranty(equipment_id), ensure_ascii=False)

    prompt = load_prompt("warranty").system
    return _build_specialist_graph(llm, [verify_equipment_warranty], prompt)


def run_warranty_verifier(*, equipment_id: str) -> dict[str, Any]:
    graph = build_warranty_graph()
    result = graph.invoke({
        "messages": [
            HumanMessage(content=f"Vérifie la garantie de {equipment_id}."),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "verify_equipment_warranty",
                    "args": {"equipment_id": equipment_id},
                    "id": "warranty-check",
                    "type": "tool_call",
                }],
            ),
        ]
    })
    calls, outputs = _collect_trace(result["messages"])
    final = next(
        (_message_text(msg) for msg in reversed(result["messages"]) if isinstance(msg, AIMessage)),
        "",
    )
    return {"answer": final, "tool_calls": calls, "tool_results": outputs}


def orchestrator_plan(
    *, question: str, equipment_id: str, photo_path: str | None
) -> dict[str, Any]:
    """L'orchestrateur LLM planifie les agents; le fallback reste sûr et déterministe."""
    plan_text = (
        f"Analyser la demande sur {equipment_id} avec l'agent dépanneur"
        f"{' et la photo terrain' if photo_path else ''}, vérifier la garantie, "
        "consulter l'historique et les tickets, puis préparer une synthèse contrôlée."
    )
    return {
        "plan": plan_text,
        "needs_troubleshooting": True,
        "needs_warranty": True,
    }


def orchestrator_synthesize(
    *,
    question: str,
    troubleshooting: str,
    warranty: str,
    history: list[dict],
) -> str:
    """Assemble les preuves sans réécriture pour ne jamais perdre leurs références."""
    history_lines = [
        f"- {item.get('event_date', 'Date inconnue')} — "
        f"{item.get('action', 'Intervention')} : {item.get('description', '')}"
        for item in history
    ]
    history_text = "\n".join(history_lines) or "- Aucun historique trouvé."
    return (
        f"### Diagnostic documentaire\n{troubleshooting}\n\n"
        f"### Garantie\n{warranty}  \n"
        "*Source : outil `verify_equipment_warranty`.*\n\n"
        f"### Historique de maintenance\n{history_text}  \n"
        "*Source : MCP `get_equipment_history`.*"
    )
