# app/streamlit_app.py
"""Interface technicien MaintiDoc, cliente de l'API FastAPI (étape 4).

L'interface n'accède ni au workflow, ni à la base, ni au serveur MCP : elle appelle
l'API avec le jeton obtenu à la connexion. L'identité vient de ce jeton.

Organisation, pensée autour du parcours du technicien :
- **connexion** : identifiant et mot de passe ;
- **barre latérale** : qui je suis et sur quoi je travaille (mode, équipement) ;
- **page Assistant** : la fiche de l'équipement en tête (garantie, historique, tickets),
  puis la conversation. La photo se joint à la question ; le brouillon de ticket
  s'affiche dans le fil, à la suite de la réponse ;
- **page Base documentaire** : administration du corpus.
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maintidoc import api_client  # noqa: E402
from maintidoc.api_client import ApiClient, ApiError  # noqa: E402
from maintidoc.labels import STATUS_LABELS, TRACE_LABELS  # noqa: E402
from maintidoc.presentation import compact_citations, display_excerpt  # noqa: E402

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
STATUS_TONES = {"answered": "ok", "needs_clarification": "warn", "abstained": "bad"}
CONTENT_TYPES = {"text": "passage", "table": "tableau", "image_description": "figure", "image": "figure"}
PHOTO_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
REF_PATTERN = re.compile(r"\[(E\d+(?:\s*,\s*E\d+)*)\]")


# ============================================================ session & API

def init_state() -> None:
    defaults = {
        "token": None,
        "profile": None,
        "doc_titles": {},
        "messages": [],
        "pending": None,              # {"thread_id", "approval_request"}
        "equipment_context": {},      # equipment_id -> {"history", "tickets"}
        "queued_question": None,
        "notice": None,
        "images": {},
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def api() -> ApiClient:
    return ApiClient(st.session_state.token, http=api_client.default_http())


def logout(notice: str | None = None) -> None:
    for key in ("token", "profile", "pending", "queued_question"):
        st.session_state[key] = None
    st.session_state.messages = []
    st.session_state.equipment_context = {}
    st.session_state.doc_titles = {}
    st.session_state.images = {}
    st.session_state.notice = notice


def handle_api_error(exc: ApiError) -> str:
    """Message lisible ; une session expirée ramène à la connexion."""
    if exc.status_code == 401:
        logout("Votre session a expiré : reconnectez-vous.")
        st.rerun()
    return exc.detail


def reset_conversation() -> None:
    st.session_state.messages = []
    st.session_state.pending = None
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


def answer_html(text: str, evidence: list[dict] | None = None) -> str:
    """Texte du modèle échappé, citations rendues en pastilles E1, E2…"""
    escaped = html.escape(compact_citations(text, evidence or []), quote=False)
    return REF_PATTERN.sub(
        lambda m: "".join(f"<sup class='ref'>{r.strip()}</sup>" for r in m.group(1).split(",")),
        escaped,
    )


def source_label(evidence: dict) -> str:
    title = st.session_state.doc_titles.get(evidence["document_id"], evidence["document_id"])
    kind = CONTENT_TYPES.get(evidence["content_type"], evidence["content_type"])
    return f"{title} · page {evidence['page']} · {kind}"


def equipment_info(equipment_id: str | None) -> dict:
    for item in (st.session_state.profile or {}).get("equipment", []):
        if item["equipment_id"] == equipment_id:
            return item
    return {}


# ============================================================ connexion

def login_page() -> None:
    st.markdown(
        "<div class='login-head'><div class='brand-name'>MaintiDoc</div>"
        "<p>Assistant de maintenance terrain</p></div>",
        unsafe_allow_html=True,
    )
    _, center, _ = st.columns([1, 1.3, 1])
    with center:
        if st.session_state.notice:
            st.info(st.session_state.notice, icon=":material/info:")
        with st.container(border=True, key="login_card"):
            with st.form("login", border=False):
                username = st.text_input("Identifiant", placeholder="ex. tech-demo")
                password = st.text_input("Mot de passe", type="password")
                submitted = st.form_submit_button("Se connecter", type="primary", use_container_width=True)
            if submitted:
                client = api()
                try:
                    client.login(username.strip(), password)
                    st.session_state.token = client.token
                    st.session_state.profile = client.me()
                    docs = client.documents()
                    st.session_state.doc_titles = {d["document_id"]: d["title"] for d in docs["documents"]}
                    st.session_state.notice = None
                    st.rerun()
                except ApiError as exc:
                    st.error(exc.detail, icon=":material/lock:")
        st.caption("Comptes de démonstration : tech-demo, readonly-demo, no-access-demo.")


# ============================================================ barre latérale

def sidebar_identity() -> None:
    profile = st.session_state.profile
    with st.sidebar:
        st.markdown(
            "<div class='brand'><div class='brand-name'>MaintiDoc</div>"
            "<div class='brand-tag'>Assistant de maintenance terrain</div></div>",
            unsafe_allow_html=True,
        )
        groups = profile["groups"]
        access = " ".join(chip(g, "side") for g in groups) if groups else "<span class='side-warn'>aucun accès documentaire</span>"
        st.markdown(
            f"<div class='side-user'><b>{html.escape(profile['user_id'])}</b></div>"
            f"<div class='side-note'>Accès : {access}</div>",
            unsafe_allow_html=True,
        )
        st.button("Se déconnecter", icon=":material/logout:", use_container_width=True,
                  on_click=logout, disabled=bool(st.session_state.pending), key="logout")


def sidebar_workspace() -> tuple[str, str | None]:
    """Mode et équipement : propres à la page Assistant."""
    locked = bool(st.session_state.pending)
    equipment = st.session_state.profile["equipment"]
    with st.sidebar:
        st.markdown("<div class='side-title'>Espace de travail</div>", unsafe_allow_html=True)
        modes = list(MODES) if equipment else ["documentation"]
        mode = st.radio("Mode", modes, format_func=MODES.get, disabled=locked, key="mode")
        equipment_id = None
        if mode == "maintenance":
            equipment_id = st.selectbox(
                "Équipement", [e["equipment_id"] for e in equipment], disabled=locked, key="equipment_id",
            )
        elif not equipment:
            st.caption("Aucun équipement autorisé pour ce compte : mode documentation uniquement.")
        if locked:
            st.caption("Session verrouillée tant que le brouillon de ticket n'est pas traité.")
        st.button(
            "Nouvelle conversation", icon=":material/add_comment:",
            use_container_width=True, on_click=reset_conversation, disabled=locked,
        )
    return mode, equipment_id


# ============================================================ fiche équipement

def load_equipment_context(equipment_id: str) -> None:
    client = api()
    try:
        st.session_state.equipment_context[equipment_id] = {
            "history": client.history(equipment_id),
            "tickets": client.tickets(equipment_id),
        }
    except ApiError as exc:
        # Rappel de bouton : pas de st.rerun() ici, Streamlit relance la page de lui-même.
        if exc.status_code == 401:
            logout("Votre session a expiré : reconnectez-vous.")
        else:
            st.session_state.notice = exc.detail


def render_equipment_card(equipment_id: str) -> None:
    info = equipment_info(equipment_id)
    warranty = info.get("warranty") or {}
    if warranty.get("status") == "ACTIVE":
        end = warranty.get("end_date") or ""
        end = "/".join(reversed(end.split("-"))) if end else ""
        warranty_html = chip("Sous garantie", "ok") + f"<span class='muted'> jusqu'au {end}</span>"
    elif warranty.get("status") == "EXPIRED":
        warranty_html = chip("Garantie expirée", "bad")
    else:
        warranty_html = chip("Garantie inconnue", "neutral")

    context = st.session_state.equipment_context.get(equipment_id)
    with st.container(border=True, key="equipment_card"):
        c_id, c_warranty, c_history, c_tickets = st.columns([2.2, 2.2, 1.3, 1.3], vertical_alignment="center")
        c_id.markdown(
            field("Équipement", f"<b>{html.escape(equipment_id)}</b><br>"
                                f"<span class='muted'>{html.escape(info.get('name', ''))} · "
                                f"{html.escape(info.get('location', ''))}</span>"),
            unsafe_allow_html=True,
        )
        c_warranty.markdown(field("Garantie", warranty_html), unsafe_allow_html=True)
        if context is None:
            for col, label, icon in ((c_history, "Historique", ":material/history:"),
                                     (c_tickets, "Tickets", ":material/confirmation_number:")):
                col.button(label, icon=icon, use_container_width=True, key=f"load_{label}",
                           on_click=load_equipment_context, args=(equipment_id,),
                           help="Charger l'historique et les tickets via le service de maintenance")
            return
        history, tickets = context["history"], context["tickets"]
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


def remember_context(payload: dict) -> None:
    """Met à jour la fiche équipement avec ce que le workflow a lu via MCP."""
    equipment_id = payload.get("equipment_id")
    if not equipment_id:
        return
    context = st.session_state.equipment_context.get(equipment_id, {"history": [], "tickets": []})
    if "get_equipment_history" in payload.get("tool_trace", []):
        context["history"] = payload.get("equipment_history", [])
    if "get_open_tickets" in payload.get("tool_trace", []):
        context["tickets"] = list(payload.get("open_tickets", []))
    created = payload.get("created_ticket")
    if created and all(t.get("ticket_id") != created.get("ticket_id") for t in context["tickets"]):
        context["tickets"].insert(0, created)
    st.session_state.equipment_context[equipment_id] = context


# ============================================================ messages

def render_user_message(msg: dict) -> None:
    with st.chat_message("user"):
        st.markdown(msg["text"])
        if msg.get("photo"):
            st.image(msg["photo"], width=240)
            if msg.get("ocr"):
                st.caption(f"Texte lu sur la photo : {msg['ocr']}")


def evidence_image(path: str) -> bytes | None:
    cache = st.session_state.images
    if path not in cache:
        try:
            cache[path] = api().evidence_image(path)
        except ApiError:
            cache[path] = None
    return cache[path]


def _render_evidence_body(evidence: dict) -> None:
    if evidence.get("image_path"):
        image = evidence_image(evidence["image_path"])
        if image:
            st.image(image, width=320)
    excerpt = display_excerpt(evidence)[:1500]
    st.markdown(f"<div class='excerpt'>{html.escape(excerpt)}</div>", unsafe_allow_html=True)


def _cited_keys(result: dict) -> set:
    return {(c["document_id"], c["page"], c["element_id"]) for c in result["answer"].get("citations", [])}


def render_sources(result: dict) -> None:
    keys = _cited_keys(result)
    cited = [e for e in result.get("evidence", []) if (e["document_id"], e["page"], e["element_id"]) in keys]
    if not cited:
        return
    st.markdown("<div class='section-label'>Sources</div>", unsafe_allow_html=True)
    for e in cited:
        with st.expander(f"**{e['ref']}** · {source_label(e)}"):
            _render_evidence_body(e)


def render_technical_details(payload: dict) -> None:
    result = payload.get("answer_result")
    with st.expander("Détails techniques", icon=":material/tune:"):
        usage = payload.get("usage")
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
            keys = _cited_keys(result)
            others = [e for e in result.get("evidence", []) if (e["document_id"], e["page"], e["element_id"]) not in keys]
            if others:
                st.markdown(f"<div class='section-label'>Autres extraits retrouvés, non cités ({len(others)})</div>",
                            unsafe_allow_html=True)
                for e in others:
                    score = e["rerank_score"] if e["rerank_score"] is not None else "—"
                    st.markdown(f"**{e['ref']}** · {source_label(e)} · pertinence {score}")
                    _render_evidence_body(e)
        if payload.get("orchestrator_plan"):
            st.markdown("<div class='section-label'>Plan de l'orchestrateur</div>", unsafe_allow_html=True)
            st.markdown(payload["orchestrator_plan"])


def render_outcome(msg: dict) -> None:
    """Issue du workflow : ticket, décision, arrêt."""
    payload = msg.get("payload") or {}
    if payload.get("mode") != "maintenance":
        return
    outcome = (payload.get("final_answer") or payload.get("decision_reason") or "").replace("**", "")
    if payload.get("created_ticket"):
        st.success(outcome or "Ticket créé.", icon=":material/task_alt:")
    elif payload.get("stop_reason") or payload.get("workflow_error"):
        st.error(outcome, icon=":material/block:")
    elif msg.get("awaiting"):
        st.markdown("<div class='outcome outcome-wait'>Un brouillon de ticket est prêt : "
                    "relisez-le ci-dessous avant de décider.</div>", unsafe_allow_html=True)
    elif outcome:
        st.markdown(f"<div class='outcome'>{html.escape(outcome)}</div>", unsafe_allow_html=True)


def render_assistant_message(msg: dict) -> None:
    with st.chat_message("assistant"):
        if msg.get("kind") == "decision":
            text = msg["text"].replace("**", "")
            if msg.get("ticket"):
                st.success(text, icon=":material/task_alt:")
            else:
                st.info(text, icon=":material/cancel:")
            return
        if msg.get("kind") == "error":
            st.error(msg["text"], icon=":material/error:")
            return

        payload = msg.get("payload") or {}
        result = payload.get("answer_result")
        if not result:
            render_outcome(msg)
            if payload.get("usage"):
                render_technical_details(payload)
            return

        answer = result["answer"]
        st.markdown(chip(STATUS_LABELS.get(answer["status"], answer["status"]),
                         STATUS_TONES.get(answer["status"], "neutral")), unsafe_allow_html=True)
        st.markdown(f"<div class='answer'>{answer_html(answer['answer'], result.get('evidence'))}</div>", unsafe_allow_html=True)
        if answer.get("clarification_question"):
            st.info(answer["clarification_question"], icon=":material/help:")
        if answer.get("proposed_action"):
            st.markdown(f"<div class='callout'><b>Action proposée</b><br>{html.escape(answer['proposed_action'])}</div>",
                        unsafe_allow_html=True)
        if answer.get("uncertainties"):
            items = "".join(f"<li>{html.escape(u)}</li>" for u in answer["uncertainties"])
            st.markdown(f"<div class='callout callout-warn'><b>Points d'attention</b><ul>{items}</ul></div>",
                        unsafe_allow_html=True)
        if any(e.startswith("injection") for e in payload.get("security_events", [])):
            st.warning("Des instructions suspectes trouvées dans les données ont été écartées.", icon=":material/shield:")

        render_sources(result)
        observation = result.get("visual_observation")
        if observation:
            with st.expander("Ce que montre la photo", icon=":material/photo_camera:"):
                st.caption("Observation visuelle : ce n'est pas une source documentaire.")
                st.markdown(observation["description"])
                if observation.get("visible_text"):
                    st.caption(f"Texte visible : {observation['visible_text']}")

        done = [TRACE_LABELS.get(t, t) for t in payload.get("tool_trace", [])]
        if done:
            st.markdown("<div class='steps'>" + "".join(f"<span>✓ {html.escape(s)}</span>" for s in done) + "</div>",
                        unsafe_allow_html=True)
        render_outcome(msg)
        render_technical_details(payload)


# ============================================================ validation du ticket

def render_pending_approval() -> None:
    pending = st.session_state.pending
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
        st.caption(f"L'approbation est liée à ce contenu exact (empreinte {request['draft_hash'][:12]}…).")
        approve_col, reject_col = st.columns(2)
        approve = approve_col.button("Approuver et créer le ticket", type="primary", icon=":material/check:",
                                     use_container_width=True, key=f"approve_{pending['thread_id']}")
        reject = reject_col.button("Refuser le brouillon", icon=":material/close:",
                                   use_container_width=True, key=f"reject_{pending['thread_id']}")
    if not (approve or reject):
        return

    client = api()
    try:
        with st.spinner("Reprise du workflow…"):
            payload = (client.approve(pending["thread_id"], request["draft_hash"]) if approve
                       else client.cancel(pending["thread_id"]))
    except ApiError as exc:
        st.error(handle_api_error(exc), icon=":material/error:")
        if exc.status_code in (404, 409):      # fil déjà traité ou introuvable
            st.session_state.pending = None
        return
    remember_context(payload)
    for msg in reversed(st.session_state.messages):
        if msg.get("awaiting"):
            msg["awaiting"] = False
            break
    st.session_state.messages.append({
        "role": "assistant", "kind": "decision",
        "text": payload.get("final_answer") or "Workflow terminé.",
        "ticket": payload.get("created_ticket"),
    })
    st.session_state.pending = None
    st.rerun()


# ============================================================ traitement d'une demande

def process_request(text: str, photo_file, *, mode: str, equipment_id: str | None) -> None:
    photo = None
    user_msg = {"role": "user", "text": text, "photo": None, "ocr": ""}
    if photo_file is not None:
        content = bytes(photo_file.getbuffer())
        mime = PHOTO_MIME.get(Path(photo_file.name).suffix.lower(), "image/png")
        photo = (photo_file.name, content, mime)
        user_msg["photo"] = content
    render_user_message(user_msg)

    assistant: dict = {"role": "assistant"}
    with st.chat_message("assistant"):
        with st.status("Traitement de votre demande…", expanded=True) as status:
            st.caption("Le traitement peut prendre plusieurs minutes. Ne cliquez pas ailleurs et ne "
                       "rechargez pas la page : la réponse ne s'afficherait pas.")

            def on_step(_node: str, label: str) -> None:
                status.update(label=f"{label}…")
                status.write(f"✓ {label}")

            try:
                payload = api().ask(text, mode=mode, equipment_id=equipment_id, photo=photo, on_step=on_step)
                status.update(label="Réponse prête", state="complete", expanded=False)
                user_msg["ocr"] = payload.get("ocr_text", "")
                assistant["payload"] = payload
                remember_context(payload)
                if payload["status"] == "awaiting_approval":
                    assistant["awaiting"] = True
                    st.session_state.pending = {
                        "thread_id": payload["thread_id"], "approval_request": payload["approval_request"],
                    }
            except ApiError as exc:
                status.update(label="La demande n'a pas abouti", state="error")
                assistant.update(kind="error", text=handle_api_error(exc))

    st.session_state.messages.extend([user_msg, assistant])
    st.rerun()


# ============================================================ pages

def assistant_page() -> None:
    mode, equipment_id = sidebar_workspace()
    st.markdown(
        "<div class='page-head'><h1>Assistant de maintenance</h1>"
        "<p>Réponses tirées des manuels, avec sources. Aucun ticket sans votre validation.</p></div>",
        unsafe_allow_html=True,
    )
    if st.session_state.notice:
        st.warning(st.session_state.notice)
        st.session_state.notice = None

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
            "(plaque signalétique, pièce, panneau) avec le bouton + de la zone de saisie.</p></div>",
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
            render_assistant_message(msg)
    render_pending_approval()

    pending = bool(st.session_state.pending)
    prompt = st.chat_input(
        "Validez ou refusez d'abord le brouillon de ticket…" if pending
        else "Décrivez votre question ou l'incident observé…",
        disabled=pending, accept_file=True, file_type=["png", "jpg", "jpeg"], key="composer",
    )
    queued = st.session_state.queued_question
    if queued and not pending:
        st.session_state.queued_question = None
        process_request(queued, None, mode=mode, equipment_id=equipment_id)
    elif prompt and (prompt.text or "").strip():
        photo = prompt.files[0] if prompt.files else None
        process_request(prompt.text.strip(), photo, mode=mode, equipment_id=equipment_id)


def documents_page() -> None:
    st.markdown(
        "<div class='page-head'><h1>Base documentaire</h1>"
        "<p>Manuels interrogés par l'assistant. Chaque document n'est visible que des groupes autorisés.</p></div>",
        unsafe_allow_html=True,
    )
    client = api()
    try:
        corpus = client.documents()
    except ApiError as exc:
        st.error(handle_api_error(exc))
        return
    st.session_state.doc_titles = {d["document_id"]: d["title"] for d in corpus["documents"]}
    c1, c2, c3 = st.columns(3)
    c1.metric("Documents visibles", len(corpus["documents"]))
    c2.metric("Extraction", "À jour" if corpus["extracted"] else "À faire")
    c3.metric("Index de recherche", "Prêt" if corpus["indexed"] else "À construire")

    st.markdown("<div class='section-label'>Documents du corpus</div>", unsafe_allow_html=True)
    if not corpus["documents"]:
        st.caption("Aucun document accessible avec vos droits.")
    for doc in corpus["documents"]:
        with st.container(border=True):
            left, right = st.columns([3, 2], vertical_alignment="center")
            left.markdown(
                f"**{html.escape(doc['title'])}**<br><span class='muted'>{html.escape(doc['document_id'])} · "
                f"version {html.escape(doc['version'])} · {html.escape(doc['equipment_type'])}</span>",
                unsafe_allow_html=True,
            )
            right.markdown(
                " ".join(chip(g, "ok") for g in doc["access_groups"])
                + ("" if doc["pdf_present"] else " " + chip("PDF manquant", "bad")),
                unsafe_allow_html=True,
            )

    st.markdown("<div class='section-label'>Ajouter un manuel</div>", unsafe_allow_html=True)
    can_edit = corpus["can_manage"]
    if not can_edit:
        st.info("Réservé aux comptes du groupe maintenance.", icon=":material/lock:")
        return
    with st.container(border=True):
        uploaded = st.file_uploader("Manuel PDF", type=["pdf"])
        c1, c2, c3 = st.columns(3)
        doc_id = c1.text_input("Identifiant", value=Path(uploaded.name).stem.lower() if uploaded else "")
        equipment_type = c2.text_input("Type d'équipement", value="pompe")
        doc_groups = c3.multiselect("Groupes autorisés", ["maintenance", "lecture"], default=["maintenance"])
        b1, b2 = st.columns(2)
        extract = b1.button("1. Ajouter et extraire", icon=":material/upload_file:", use_container_width=True,
                            disabled=uploaded is None or not doc_groups)
        index = b2.button("2. Reconstruire l'index", icon=":material/manage_search:", use_container_width=True,
                          disabled=not corpus["extracted"])
    try:
        if extract and uploaded:
            with st.spinner("Extraction du texte, des tableaux et des figures…"):
                done = client.add_document(uploaded.name, bytes(uploaded.getbuffer()), document_id=doc_id,
                                           equipment_type=equipment_type, groups=doc_groups)
            totals = done["totals"]
            st.success(f"« {done['document_id']} » ajouté : {totals['pages']} pages, {totals['tables']} tableaux, "
                       f"{totals['images']} images. Reconstruisez l'index pour le rendre interrogeable.")
        if index:
            with st.spinner("Indexation du corpus (1 à 3 minutes)…"):
                client.rebuild_index()
            st.success("Index reconstruit.")
    except ApiError as exc:
        st.error(handle_api_error(exc))


# ============================================================ point d'entrée

def main() -> None:
    st.set_page_config(page_title="MaintiDoc", page_icon="🔧", layout="wide")
    init_state()
    st.markdown(f"<style>{(Path(__file__).parent / 'theme.css').read_text(encoding='utf-8')}</style>",
                unsafe_allow_html=True)
    if not st.session_state.token:
        st.navigation([st.Page(login_page, title="Connexion", icon=":material/login:")],
                      position="hidden").run()
        return
    navigation = st.navigation(
        [
            st.Page(assistant_page, title="Assistant", icon=":material/forum:", url_path="assistant", default=True),
            st.Page(documents_page, title="Base documentaire", icon=":material/library_books:", url_path="documents"),
        ],
        position="top",
    )
    sidebar_identity()
    navigation.run()


if __name__ == "__main__":
    main()
