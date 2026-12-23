# app/streamlit_app.py
"""Interface technicien MaintiDoc.

Organisation, pensée autour du parcours du technicien :

- **barre latérale** : qui je suis et sur quoi je travaille (utilisateur, mode, équipement) ;
- **page Assistant** : la fiche de l'équipement en tête (garantie, historique, tickets),
  puis la conversation. La photo se joint directement à la question, comme dans une
  messagerie. Le brouillon de ticket s'affiche dans le fil, à la suite de la réponse ;
- **page Base documentaire** : administration du corpus (ajout, extraction, indexation),
  séparée du travail quotidien.
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path
from uuid import uuid4

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maintidoc.config import CHROMA_DIR, DATA_DIR, EXTRACTED, RAW_DIR, resolve_path  # noqa: E402
from maintidoc.corpus import image_is_authorized, load_manifest, slugify  # noqa: E402

UPLOADS_DIR = DATA_DIR / "uploads"

USERS = {
    "tech-demo": "Technicien de maintenance",
    "readonly-demo": "Consultation seule",
    "no-access-demo": "Compte sans accès",
}
EQUIPMENTS = {
    "PUMP-ADH-140-02": "Pompe centrifuge ADH 140",
    "PUMP-ADH-120-01": "Pompe centrifuge ADH 120",
}
MODES = {
    "maintenance": "Intervention sur un équipement",
    "documentation": "Question sur la documentation",
}
EXAMPLES = {
    "maintenance": [
        "La pompe vibre anormalement depuis ce matin, que dois-je vérifier ?",
        "Bruit métallique au démarrage : prépare un ticket d'intervention.",
        "Quelles ont été les dernières interventions sur cet équipement ?",
    ],
    "documentation": [
        "Quelle est la puissance moteur de la pompe ADH 140 ?",
        "Quelles sont les causes possibles de vibrations ?",
        "Comment contrôler l'alignement de l'accouplement ?",
    ],
}

# Étapes du graphe LangGraph, dans le vocabulaire du technicien.
STEP_LABELS = {
    "check_access": "Vérification des droits d'accès",
    "plan_request": "Analyse de la demande",
    "retrieve": "Recherche dans la documentation",
    "analyze_image": "Analyse de la photo",
    "get_history": "Consultation de l'historique",
    "build_answer": "Rédaction de la réponse",
    "evidence_check": "Vérification des sources",
    "clarify": "Demande de précision",
    "verify_warranty": "Vérification de la garantie",
    "get_open_tickets": "Recherche des tickets ouverts",
    "synthesize": "Synthèse",
    "decide_ticket": "Décision sur le ticket",
    "prepare_draft": "Préparation du brouillon de ticket",
    "request_approval": "En attente de votre validation",
    "create_ticket": "Création du ticket",
    "final_response": "Réponse prête",
}
# Outils réellement utilisés (tool_trace), affichés sous la réponse.
TRACE_LABELS = {
    "retrieve_evidence": "Documentation",
    "analyze_image": "Photo",
    "get_equipment_history": "Historique",
    "generate_answer": "Réponse",
    "evidence_check": "Vérification",
    "verify_equipment_warranty": "Garantie",
    "get_open_tickets": "Tickets",
    "create_ticket": "Ticket créé",
}
STATUS = {
    "answered": ("ok", "Réponse sourcée"),
    "needs_clarification": ("warn", "Précision nécessaire"),
    "abstained": ("bad", "Pas de réponse fiable"),
}
CONTENT_TYPES = {
    "text": "passage", "table": "tableau",
    "image_description": "figure", "image": "figure",
}
REF_PATTERN = re.compile(r"\[(E\d+(?:\s*,\s*E\d+)*)\]")


# ============================================================ données & état

def init_state() -> None:
    defaults = {
        "messages": [],
        "pending_workflow": None,
        "equipment_context": {},      # equipment_id -> dernier état du workflow
        "queued_question": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    st.session_state.setdefault(
        "indexed", CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir())
    )


@st.cache_resource
def _store():
    from maintidoc.maintenance_store import MaintenanceStore

    return MaintenanceStore()


def get_user_groups(user_id: str) -> list[str]:
    """Groupes documentaires lus côté serveur (base de maintenance)."""
    try:
        return _store().get_user_groups(user_id)
    except Exception:
        return []


@st.cache_data
def document_titles() -> dict[str, str]:
    return {d.document_id: d.title for d in load_manifest()}


def warranty_of(equipment_id: str) -> dict:
    try:
        from maintidoc.warranty_service import check_warranty

        return check_warranty(equipment_id)
    except Exception:
        return {"status": "UNKNOWN"}


def reset_conversation() -> None:
    st.session_state.messages = []
    st.session_state.pending_workflow = None
    st.session_state.queued_question = None


def queue_question(text: str) -> None:
    st.session_state.queued_question = text


# ============================================================ petits composants

def chip(text: str, tone: str = "neutral") -> str:
    return f"<span class='chip chip-{tone}'>{html.escape(text)}</span>"


def field(label: str, value: str) -> str:
    return (
        f"<div class='field'><div class='field-label'>{html.escape(label)}</div>"
        f"<div class='field-value'>{value}</div></div>"
    )


def answer_html(text: str) -> str:
    """Texte du modèle échappé, références [E1] rendues en pastilles."""
    escaped = html.escape(text, quote=False)
    return REF_PATTERN.sub(
        lambda m: "".join(f"<sup class='ref'>{r.strip()}</sup>" for r in m.group(1).split(",")),
        escaped,
    )


def source_label(evidence: dict) -> str:
    title = document_titles().get(evidence["document_id"], evidence["document_id"])
    kind = CONTENT_TYPES.get(evidence["content_type"], evidence["content_type"])
    return f"{title} · page {evidence['page']} · {kind}"


def save_photo(uploaded) -> str:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(uploaded.name).suffix.lower() or ".png"
    path = UPLOADS_DIR / f"photo_{uuid4().hex[:12]}{suffix}"
    path.write_bytes(uploaded.getbuffer())
    return str(path)


def read_photo_text(path: str) -> str:
    try:
        from maintidoc.agent import _ocr_photo

        text = _ocr_photo(path)
        return "" if text.startswith("(OCR indisponible") else text
    except Exception:
        return ""


# ============================================================ barre latérale

def sidebar_identity() -> tuple[str, list[str]]:
    """Identité commune à toutes les pages."""
    locked = bool(st.session_state.get("pending_workflow"))
    with st.sidebar:
        st.markdown(
            "<div class='brand'><div class='brand-name'>MaintiDoc</div>"
            "<div class='brand-tag'>Assistant de maintenance terrain</div></div>",
            unsafe_allow_html=True,
        )
        user_id = st.selectbox(
            "Utilisateur", list(USERS), format_func=USERS.get,
            disabled=locked, key="user_id",
        )
        groups = get_user_groups(user_id)
        if groups:
            st.markdown(
                f"<div class='side-note'>{html.escape(user_id)} · accès "
                + " ".join(chip(g, "side") for g in groups) + "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='side-note side-warn'>Aucun accès documentaire</div>",
                unsafe_allow_html=True,
            )
    return user_id, groups


def sidebar_workspace() -> tuple[str, str | None]:
    """Mode et équipement : propres à la page Assistant."""
    locked = bool(st.session_state.pending_workflow)
    with st.sidebar:
        st.markdown("<div class='side-title'>Espace de travail</div>", unsafe_allow_html=True)
        mode = st.radio(
            "Mode", list(MODES), format_func=MODES.get, disabled=locked, key="mode",
        )
        equipment_id = None
        if mode == "maintenance":
            equipment_id = st.selectbox(
                "Équipement", list(EQUIPMENTS),
                disabled=locked, key="equipment_id",
            )
        if locked:
            st.caption("Session verrouillée tant que le brouillon de ticket n'est pas traité.")
        st.button(
            "Nouvelle conversation", icon=":material/add_comment:",
            use_container_width=True, on_click=reset_conversation, disabled=locked,
        )
    return mode, equipment_id


# ============================================================ fiche équipement

def render_equipment_card(equipment_id: str) -> None:
    context = st.session_state.equipment_context.get(equipment_id)
    warranty = warranty_of(equipment_id)
    if warranty.get("status") == "ACTIVE":
        end = warranty.get("end_date", "")
        end = "/".join(reversed(end.split("-"))) if end else ""
        warranty_html = chip("Sous garantie", "ok") + f"<span class='muted'> jusqu'au {end}</span>"
    elif warranty.get("status") == "EXPIRED":
        warranty_html = chip("Garantie expirée", "bad")
    else:
        warranty_html = chip("Garantie inconnue", "neutral")

    history = (context or {}).get("equipment_history", [])
    tickets = list((context or {}).get("open_tickets", []))
    created = (context or {}).get("created_ticket")
    if created and all(t.get("ticket_id") != created.get("ticket_id") for t in tickets):
        tickets.insert(0, created)

    with st.container(border=True, key="equipment_card"):
        c_id, c_warranty, c_history, c_tickets = st.columns([2.2, 2.2, 1.3, 1.3], vertical_alignment="center")
        c_id.markdown(
            field("Équipement", f"<b>{html.escape(equipment_id)}</b><br>"
                                f"<span class='muted'>{html.escape(EQUIPMENTS.get(equipment_id, ''))}</span>"),
            unsafe_allow_html=True,
        )
        c_warranty.markdown(field("Garantie", warranty_html), unsafe_allow_html=True)
        if context is None:
            with c_history.popover("Historique", icon=":material/history:", use_container_width=True):
                st.caption("Chargé via MCP lors de la première demande sur cet équipement.")
            with c_tickets.popover("Tickets", icon=":material/confirmation_number:", use_container_width=True):
                st.caption("Chargés via MCP lors de la première demande sur cet équipement.")
            return
        with c_history.popover(f"Historique ({len(history)})", icon=":material/history:", use_container_width=True):
            if not history:
                st.caption("Aucune intervention enregistrée.")
            for item in history:
                st.markdown(
                    f"<div class='timeline-item'><div class='timeline-date'>{html.escape(str(item.get('event_date', '')))}</div>"
                    f"<div><b>{html.escape(str(item.get('action', 'Intervention')))}</b><br>"
                    f"{html.escape(str(item.get('description', '')))}<br>"
                    f"<span class='muted'>Technicien : {html.escape(str(item.get('technician', '—')))}</span></div></div>",
                    unsafe_allow_html=True,
                )
        with c_tickets.popover(f"Tickets ({len(tickets)})", icon=":material/confirmation_number:", use_container_width=True):
            if not tickets:
                st.caption("Aucun ticket ouvert.")
            for ticket in tickets:
                st.markdown(
                    f"{chip(str(ticket.get('status', 'OPEN')), 'warn')} <b>{html.escape(str(ticket.get('ticket_id', '')))}</b><br>"
                    f"{html.escape(str(ticket.get('title', '')))}",
                    unsafe_allow_html=True,
                )


# ============================================================ messages

def render_user_message(msg: dict) -> None:
    with st.chat_message("user"):
        st.markdown(msg["text"])
        if msg.get("photo") and Path(msg["photo"]).exists():
            st.image(msg["photo"], width=240)
            if msg.get("ocr"):
                st.caption(f"Texte lu sur la photo : {msg['ocr']}")


def _render_evidence_body(evidence: dict, groups: list[str]) -> None:
    path = evidence.get("image_path")
    if path and image_is_authorized(path, groups) and resolve_path(path).exists():
        st.image(str(resolve_path(path)), width=320)
    st.markdown(f"<div class='excerpt'>{html.escape(evidence['text'][:1500])}</div>", unsafe_allow_html=True)


def render_sources(result: dict, groups: list[str]) -> None:
    answer = result["answer"]
    cited_keys = {(c["document_id"], c["page"], c["element_id"]) for c in answer.get("citations", [])}
    evidence = result.get("evidence", [])
    cited = [e for e in evidence if (e["document_id"], e["page"], e["element_id"]) in cited_keys]
    if not cited:
        return
    st.markdown("<div class='section-label'>Sources</div>", unsafe_allow_html=True)
    for e in cited:
        with st.expander(f"**{e['ref']}** · {source_label(e)}"):
            _render_evidence_body(e, groups)


def render_technical_details(result: dict | None, state: dict | None, groups: list[str]) -> None:
    with st.expander("Détails techniques", icon=":material/tune:"):
        usage = (state or {}).get("usage")
        if usage:
            from maintidoc.config import BUDGET_MAX_MCP_CALLS, BUDGET_MAX_MODEL_CALLS, BUDGET_MAX_SECONDS

            st.markdown("<div class='section-label'>Budget de la demande</div>", unsafe_allow_html=True)
            for used, limit, label in (
                (usage.get("mcp_calls", 0), BUDGET_MAX_MCP_CALLS, "appels MCP"),
                (usage.get("model_calls", 0), BUDGET_MAX_MODEL_CALLS, "appels au modèle"),
                (usage.get("elapsed_s", 0), BUDGET_MAX_SECONDS, "secondes"),
            ):
                st.progress(min(float(used) / float(limit), 1.0), text=f"{used:.0f} / {limit:.0f} {label}")
        if result:
            run = result["run"]
            st.markdown(
                "<div class='section-label'>Exécution</div>"
                f"<div class='muted'>Modèle {html.escape(run['llm_model'])}"
                + (f" · VLM {html.escape(run['vlm_model'])}" if run.get("vlm_model") else "")
                + f" · reranker {html.escape(str(run['reranker']))} · index {html.escape(str(run['index_version']))}"
                f" · {run['llm_calls']} appel(s) modèle · {run['latency_s']} s<br>"
                f"Prompts : {html.escape(', '.join(run['prompts'].values()))}</div>",
                unsafe_allow_html=True,
            )
            cited_keys = {(c["document_id"], c["page"], c["element_id"]) for c in result["answer"].get("citations", [])}
            others = [e for e in result.get("evidence", [])
                      if (e["document_id"], e["page"], e["element_id"]) not in cited_keys]
            if others:
                st.markdown(
                    f"<div class='section-label'>Autres extraits retrouvés, non cités ({len(others)})</div>",
                    unsafe_allow_html=True,
                )
                for e in others:
                    score = e["rerank_score"] if e["rerank_score"] is not None else "—"
                    st.markdown(f"**{e['ref']}** · {source_label(e)} · pertinence {score}")
                    _render_evidence_body(e, groups)
        if state and state.get("orchestrator_plan"):
            st.markdown("<div class='section-label'>Plan de l'orchestrateur</div>", unsafe_allow_html=True)
            st.markdown(state["orchestrator_plan"])


def render_outcome(msg: dict) -> None:
    """Issue du workflow : ticket, décision, arrêt."""
    state = msg.get("workflow") or {}
    if not state:
        return
    if state.get("created_ticket"):
        st.success(msg.get("outcome", "Ticket créé."), icon=":material/task_alt:")
    elif state.get("stop_reason") or state.get("workflow_error"):
        st.error(msg.get("outcome", ""), icon=":material/block:")
    elif msg.get("awaiting"):
        st.markdown("<div class='outcome outcome-wait'>Un brouillon de ticket est prêt : "
                    "relisez-le ci-dessous avant de décider.</div>", unsafe_allow_html=True)
    elif msg.get("outcome"):
        st.markdown(f"<div class='outcome'>{html.escape(msg['outcome']).replace('**', '')}</div>",
                    unsafe_allow_html=True)


def render_assistant_message(msg: dict, groups: list[str]) -> None:
    with st.chat_message("assistant"):
        if msg.get("kind") == "decision":
            tone = "success" if msg.get("ticket") else "info"
            getattr(st, tone)(msg["text"].replace("**", ""), icon=(
                ":material/task_alt:" if msg.get("ticket") else ":material/cancel:"))
            return

        result = msg.get("result")
        state = msg.get("workflow")
        if not result:
            st.markdown(msg.get("text", ""))
            render_outcome(msg)
            if state:
                render_technical_details(None, state, groups)
            return

        answer = result["answer"]
        tone, label = STATUS.get(answer["status"], ("neutral", answer["status"]))
        st.markdown(chip(label, tone), unsafe_allow_html=True)
        st.markdown(f"<div class='answer'>{answer_html(answer['answer'])}</div>", unsafe_allow_html=True)

        if answer.get("clarification_question"):
            st.info(answer["clarification_question"], icon=":material/help:")
        if answer.get("proposed_action"):
            st.markdown(
                f"<div class='callout'><b>Action proposée</b><br>{html.escape(answer['proposed_action'])}</div>",
                unsafe_allow_html=True,
            )
        if answer.get("uncertainties"):
            st.warning("**Points d'attention**\n\n" + "\n".join(f"- {u}" for u in answer["uncertainties"]))

        security = sorted({e for e in (state or {}).get("security_events", []) if e.startswith("injection")})
        if security:
            st.warning("Des instructions suspectes trouvées dans les données ont été écartées.",
                       icon=":material/shield:")

        render_sources(result, groups)

        observation = result.get("visual_observation")
        if observation:
            with st.expander("Ce que montre la photo", icon=":material/photo_camera:"):
                st.caption("Observation visuelle : ce n'est pas une source documentaire.")
                st.markdown(observation["description"])
                if observation.get("visible_text"):
                    st.caption(f"Texte visible : {observation['visible_text']}")

        if state:
            done = [TRACE_LABELS.get(t, t) for t in state.get("tool_trace", [])]
            if done:
                st.markdown(
                    "<div class='steps'>" + "".join(f"<span>✓ {html.escape(s)}</span>" for s in done) + "</div>",
                    unsafe_allow_html=True,
                )
            render_outcome(msg)
        render_technical_details(result, state, groups)


# ============================================================ validation du ticket

def render_pending_approval() -> None:
    pending = st.session_state.pending_workflow
    if not pending:
        return
    request = pending["approval_request"]
    draft = request["draft"]
    with st.container(border=True, key="approval_card"):
        st.markdown(
            "<div class='approval-head'><span class='approval-badge'>Validation requise</span>"
            "<span class='muted'>Le workflow est en pause. Aucun ticket n'a été créé.</span></div>",
            unsafe_allow_html=True,
        )
        st.markdown(f"#### {draft['title']}")
        c1, c2 = st.columns(2)
        c1.markdown(field("Équipement", html.escape(request["equipment_id"])), unsafe_allow_html=True)
        c2.markdown(field("Demandeur", html.escape(request["user_id"])), unsafe_allow_html=True)
        st.markdown("<div class='section-label'>Description du ticket</div>", unsafe_allow_html=True)
        with st.container(border=True, key="draft_body"):
            st.markdown(draft["description"])
        st.caption(
            f"L'approbation est liée à ce contenu exact (empreinte {request['draft_hash'][:12]}…)."
        )
        approve_col, reject_col = st.columns(2)
        approve = approve_col.button(
            "Approuver et créer le ticket", type="primary", icon=":material/check:",
            use_container_width=True, key=f"approve_{pending['thread_id']}",
        )
        reject = reject_col.button(
            "Refuser le brouillon", icon=":material/close:",
            use_container_width=True, key=f"reject_{pending['thread_id']}",
        )
    if not (approve or reject):
        return

    from maintidoc.workflow import get_workflow

    with st.spinner("Reprise du workflow…"):
        result = get_workflow().resume(
            thread_id=pending["thread_id"],
            action="approve" if approve else "reject",
            user_id=request["user_id"],
            draft_hash=request["draft_hash"],
        )
    state = result["state"]
    st.session_state.equipment_context[request["equipment_id"]] = state
    for msg in reversed(st.session_state.messages):
        if msg.get("awaiting"):
            msg["awaiting"] = False
            msg["workflow"] = state
            break
    st.session_state.messages.append({
        "role": "assistant", "kind": "decision",
        "text": state.get("final_answer", "Workflow terminé."),
        "ticket": state.get("created_ticket"),
    })
    st.session_state.pending_workflow = None
    st.rerun()


# ============================================================ traitement d'une demande

def process_request(text: str, photo_file, *, user_id: str, groups: list[str],
                    mode: str, equipment_id: str | None) -> None:
    photo_path = save_photo(photo_file) if photo_file is not None else None
    user_msg = {"role": "user", "text": text, "photo": photo_path, "ocr": ""}
    render_user_message(user_msg)

    assistant: dict = {"role": "assistant", "mode": mode}
    with st.chat_message("assistant"):
        with st.status("Traitement de votre demande…", expanded=True) as status:
            try:
                if photo_path:
                    status.write("Lecture du texte de la photo")
                    user_msg["ocr"] = read_photo_text(photo_path)
                if mode == "maintenance":
                    from maintidoc.workflow import get_workflow

                    def on_step(node: str) -> None:
                        label = STEP_LABELS.get(node)
                        if label:
                            status.update(label=f"{label}…")
                            status.write(f"✓ {label}")

                    run = get_workflow().start(
                        user_id=user_id, equipment_id=equipment_id, question=text,
                        photo_path=photo_path, ocr_text=user_msg["ocr"], on_step=on_step,
                    )
                    state = run["state"]
                    st.session_state.equipment_context[equipment_id] = state
                    assistant.update(
                        result=state.get("answer_result"),
                        text=state.get("diagnosis", ""),
                        workflow=state,
                        outcome=state.get("final_answer") or state.get("decision_reason", ""),
                        awaiting=run["status"] == "awaiting_approval",
                    )
                    if run["status"] == "awaiting_approval":
                        st.session_state.pending_workflow = run
                else:
                    from maintidoc.answering import answer_question

                    status.write("Recherche dans la documentation, rédaction et vérification")
                    assistant["result"] = answer_question(
                        text, groups=groups, photo_path=photo_path,
                        ocr_text=user_msg["ocr"], user_id=user_id,
                    ).model_dump()
                status.update(label="Réponse prête", state="complete", expanded=False)
            except Exception as exc:
                status.update(label="Le traitement a échoué", state="error")
                assistant["text"] = f"Le traitement a échoué : {exc}"
                try:
                    from maintidoc.rag import answer as rag_answer

                    fallback = rag_answer(text, groups=groups)["answer"]
                    assistant["text"] += f"\n\n**Réponse de secours (recherche simple) :**\n\n{fallback}"
                except Exception:
                    pass

    st.session_state.messages.extend([user_msg, assistant])
    st.rerun()


# ============================================================ pages

def assistant_page() -> None:
    user_id, groups = st.session_state.identity
    mode, equipment_id = sidebar_workspace()

    st.markdown(
        "<div class='page-head'><h1>Assistant de maintenance</h1>"
        "<p>Réponses tirées des manuels, avec sources. Aucun ticket sans votre validation.</p></div>",
        unsafe_allow_html=True,
    )
    if not st.session_state.indexed:
        with st.container(border=True):
            st.markdown("**La base documentaire est vide.** Ajoutez et indexez un manuel pour commencer.")
            st.page_link(PAGES["documents"], label="Ouvrir la base documentaire", icon=":material/library_books:")
        return

    if mode == "maintenance":
        render_equipment_card(equipment_id)
    else:
        st.markdown(
            "<div class='mode-bar'>" + chip("Mode documentation", "ok") +
            "<span class='muted'>Réponses tirées des manuels autorisés. L'historique et les tickets "
            "ne sont pas consultés.</span></div>",
            unsafe_allow_html=True,
        )

    if not st.session_state.messages:
        st.markdown(
            "<div class='welcome'><h3>Comment puis-je vous aider ?</h3>"
            "<p>Décrivez un incident ou posez une question. Vous pouvez joindre une photo "
            "(plaque signalétique, pièce, panneau) avec le trombone de la zone de saisie.</p></div>",
            unsafe_allow_html=True,
        )
        cols = st.columns(3)
        for i, (col, example) in enumerate(zip(cols, EXAMPLES[mode])):
            col.button(example, key=f"example_{mode}_{i}", use_container_width=True,
                       on_click=queue_question, args=(example,))

    for msg in st.session_state.messages:
        if msg["role"] == "user":
            render_user_message(msg)
        else:
            render_assistant_message(msg, groups)
    render_pending_approval()

    pending = bool(st.session_state.pending_workflow)
    prompt = st.chat_input(
        "Validez ou refusez d'abord le brouillon de ticket…" if pending
        else "Décrivez votre question ou l'incident observé…",
        disabled=pending,
        accept_file=True,
        file_type=["png", "jpg", "jpeg"],
        key="composer",
    )
    queued = st.session_state.queued_question
    if queued and not pending:
        st.session_state.queued_question = None
        process_request(queued, None, user_id=user_id, groups=groups, mode=mode, equipment_id=equipment_id)
    elif prompt and (prompt.text or "").strip():
        photo = prompt.files[0] if prompt.files else None
        process_request(prompt.text.strip(), photo, user_id=user_id, groups=groups,
                        mode=mode, equipment_id=equipment_id)


def documents_page() -> None:
    _, groups = st.session_state.identity
    st.markdown(
        "<div class='page-head'><h1>Base documentaire</h1>"
        "<p>Manuels interrogés par l'assistant. Chaque document n'est visible que des groupes autorisés.</p></div>",
        unsafe_allow_html=True,
    )
    manifest = load_manifest()
    extracted = EXTRACTED.exists()
    c1, c2, c3 = st.columns(3)
    c1.metric("Documents", len(manifest))
    c2.metric("Extraction", "À jour" if extracted else "À faire")
    c3.metric("Index de recherche", "Prêt" if st.session_state.indexed else "À construire")

    st.markdown("<div class='section-label'>Documents du corpus</div>", unsafe_allow_html=True)
    for doc in manifest:
        with st.container(border=True):
            left, right = st.columns([3, 2], vertical_alignment="center")
            left.markdown(
                f"**{html.escape(doc.title)}**<br><span class='muted'>{html.escape(doc.document_id)} · "
                f"version {html.escape(doc.version)} · {html.escape(doc.equipment_type)}</span>",
                unsafe_allow_html=True,
            )
            right.markdown(
                " ".join(chip(g, "ok") for g in doc.access_groups)
                + ("" if doc.pdf_path.exists() else " " + chip("PDF manquant", "bad")),
                unsafe_allow_html=True,
            )

    st.markdown("<div class='section-label'>Ajouter un manuel</div>", unsafe_allow_html=True)
    can_edit = "maintenance" in groups
    if not can_edit:
        st.info("Réservé aux comptes du groupe maintenance.", icon=":material/lock:")
    with st.container(border=True):
        uploaded = st.file_uploader("Manuel PDF", type=["pdf"], disabled=not can_edit)
        c1, c2, c3 = st.columns(3)
        doc_id = c1.text_input(
            "Identifiant", value=slugify(Path(uploaded.name).stem) if uploaded else "", disabled=not can_edit
        )
        equipment_type = c2.text_input("Type d'équipement", value="pompe", disabled=not can_edit)
        doc_groups = c3.multiselect(
            "Groupes autorisés", ["maintenance", "lecture"], default=["maintenance"], disabled=not can_edit
        )
        b1, b2 = st.columns(2)
        extract = b1.button(
            "1. Ajouter et extraire", icon=":material/upload_file:", use_container_width=True,
            disabled=not can_edit or uploaded is None or not doc_groups,
        )
        index = b2.button(
            "2. Reconstruire l'index", icon=":material/manage_search:", use_container_width=True,
            disabled=not can_edit or not extracted,
        )
    if extract and uploaded:
        with st.spinner("Extraction du texte, des tableaux et des figures…"):
            try:
                from maintidoc.corpus import register_document
                from maintidoc.extract import run_extraction, summarize

                RAW_DIR.mkdir(parents=True, exist_ok=True)
                target = RAW_DIR / Path(uploaded.name).name
                target.write_bytes(uploaded.getbuffer())
                doc = register_document(
                    target, document_id=slugify(doc_id) if doc_id.strip() else None,
                    equipment_type=equipment_type or "non_classe", access_groups=doc_groups,
                )
                totals = summarize(run_extraction())
                document_titles.clear()
                st.success(
                    f"« {doc.document_id} » ajouté : {totals['pages']} pages, {totals['tables']} tableaux, "
                    f"{totals['images']} images. Reconstruisez l'index pour le rendre interrogeable."
                )
            except Exception as exc:
                st.error(f"Extraction impossible : {exc}")
    if index:
        with st.spinner("Indexation du corpus (1 à 3 minutes)…"):
            try:
                from maintidoc.index_llama import build_all

                build_all()
                st.session_state.indexed = True
                st.success("Index reconstruit.")
            except Exception as exc:
                st.error(f"Indexation impossible : {exc}")


# ============================================================ style

CSS = """<style>
:root {--cream:#FDF0DF;--cream-deep:#F6E3CC;--paper:#FFF9F1;--teal:#96C1C6;--teal-soft:#DCEBEC;
       --brown:#6B4B46;--ink:#4A3532;--muted:#8A6F69;--border:#E6CFB6}
.block-container {max-width:1080px;padding-top:2.6rem;padding-bottom:7rem}
[data-testid="stHeader"] {background:transparent}
[data-testid="stMain"] h1, [data-testid="stMain"] h3, [data-testid="stMain"] h4 {color:var(--ink);letter-spacing:-.01em}
.muted {color:var(--muted);font-size:.88rem}

/* Barre latérale */
.brand {padding:.2rem 0 1rem;border-bottom:1px solid rgba(253,240,223,.15);margin-bottom:.6rem}
.brand-name {font-size:1.45rem;font-weight:700;color:var(--cream)}
.brand-tag {font-size:.82rem;color:var(--teal)}
.side-title {font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;color:var(--teal);margin:1.1rem 0 .3rem}
.side-note {font-size:.82rem;margin:-.4rem 0 .4rem;color:rgba(253,240,223,.8)}
.side-warn {color:#F2B8A8}

/* Pastilles */
.chip {display:inline-block;padding:.12rem .6rem;border-radius:999px;font-size:.78rem;font-weight:600;line-height:1.5}
.chip-ok {background:var(--teal);color:var(--ink)}
.chip-warn {background:var(--cream-deep);color:var(--brown);border:1px solid var(--border)}
.chip-bad {background:var(--brown);color:var(--cream)}
.chip-neutral {background:var(--cream-deep);color:var(--muted)}
.chip-side {background:rgba(150,193,198,.2);color:var(--cream);font-weight:500}

/* En-tête de page */
.page-head h1 {font-size:1.75rem;margin:0;padding:0}
.page-head p {color:var(--muted);margin:.2rem 0 1rem}

/* Fiche équipement */
.st-key-equipment_card {background:var(--paper);border-left:5px solid var(--teal) !important}
.field-label {font-size:.7rem;text-transform:uppercase;letter-spacing:.07em;color:var(--muted);margin-bottom:.15rem}
.field-value {color:var(--ink)}
.mode-bar {display:flex;gap:.7rem;align-items:center;background:var(--paper);border:1px solid var(--border);
           border-left:5px solid var(--teal);border-radius:12px;padding:.7rem 1rem;margin-bottom:.5rem}
.timeline-item {display:flex;gap:.8rem;padding:.55rem 0;border-bottom:1px solid var(--border)}
.timeline-date {font-size:.78rem;font-weight:600;color:var(--brown);min-width:5.5rem}

/* Accueil */
.welcome {background:var(--paper);border:1px dashed var(--teal);border-radius:16px;padding:1.3rem 1.5rem;margin:.8rem 0 .6rem}
.welcome h3 {margin:0 0 .3rem 0}.welcome p {margin:0;color:var(--muted)}
[class*="st-key-example_"] button {background:var(--paper);border:1px solid var(--border);text-align:left;
           min-height:4.2rem;font-weight:500 !important;color:var(--ink)}
[class*="st-key-example_"] button p {white-space:normal;overflow:visible;text-overflow:clip}
[class*="st-key-example_"] button:hover {border-color:var(--teal);background:var(--teal-soft)}

/* Messages */
[data-testid="stChatMessage"] {border-radius:16px;padding:.6rem .8rem;margin-bottom:.8rem;background:var(--paper);border:1px solid var(--border)}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {background:var(--cream-deep);border-color:transparent}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {border-left:5px solid var(--teal)}
[data-testid="stChatMessageAvatarAssistant"] {background:var(--teal);color:var(--ink)}
[data-testid="stChatMessageAvatarUser"] {background:var(--brown);color:var(--cream)}
.answer {font-size:1rem;line-height:1.6;margin:.5rem 0 .6rem;white-space:pre-wrap}
.ref {display:inline-block;background:var(--teal-soft);color:var(--brown);border-radius:6px;padding:0 .3rem;
      margin-left:.15rem;font-size:.7rem;font-weight:700}
.callout {background:var(--teal-soft);border-radius:10px;padding:.6rem .9rem;margin:.4rem 0;color:var(--ink)}
.section-label {font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin:.9rem 0 .35rem}
.excerpt {background:var(--cream);border-radius:8px;padding:.6rem .8rem;font-size:.86rem;white-space:pre-wrap;color:var(--ink)}
.steps {display:flex;flex-wrap:wrap;gap:.35rem;margin:.7rem 0 .3rem}
.steps span {font-size:.74rem;background:var(--cream);border:1px solid var(--border);color:var(--brown);border-radius:999px;padding:.08rem .55rem}
.outcome {background:var(--cream);border-radius:10px;padding:.55rem .9rem;margin:.4rem 0;color:var(--ink);font-size:.92rem}
.outcome-wait {background:var(--teal-soft);border-left:4px solid var(--brown);font-weight:600}
[data-testid="stMain"] [data-testid="stExpander"] details {background:var(--paper);border-color:var(--border);border-radius:12px}

/* Validation du ticket */
.st-key-approval_card {background:var(--paper);border:1px solid var(--brown) !important;border-left:6px solid var(--brown) !important}
.st-key-draft_body {background:var(--cream)}
.approval-head {display:flex;gap:.7rem;align-items:center;flex-wrap:wrap}
.approval-badge {background:var(--brown);color:var(--cream);font-weight:700;font-size:.78rem;padding:.2rem .7rem;border-radius:999px}

/* Divers */
div[data-testid="stMetric"] {background:var(--paper);border:1px solid var(--border);border-top:4px solid var(--teal);padding:.5rem .8rem;border-radius:12px}
.stButton button {border-radius:10px;font-weight:600}
[data-testid="stChatInput"] textarea {background:var(--paper)}
</style>"""


# ============================================================ point d'entrée

PAGES: dict = {}


def main() -> None:
    st.set_page_config(page_title="MaintiDoc", page_icon="🔧", layout="wide")
    init_state()
    st.markdown(CSS, unsafe_allow_html=True)
    PAGES["assistant"] = st.Page(assistant_page, title="Assistant", icon=":material/forum:",
                                 url_path="assistant", default=True)
    PAGES["documents"] = st.Page(documents_page, title="Base documentaire",
                                 icon=":material/library_books:", url_path="documents")
    navigation = st.navigation(list(PAGES.values()), position="top")
    st.session_state.identity = sidebar_identity()
    navigation.run()


if __name__ == "__main__":
    main()
