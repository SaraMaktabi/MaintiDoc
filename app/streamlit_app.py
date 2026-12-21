# app/streamlit_app.py
"""Parcours terrain : PDF → extraction → indexation → photo → OCR → question sourcée."""
import re
import sys
from pathlib import Path

import streamlit as st

# Permettre l'import du package src/
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maintidoc.config import RAW_DIR, EXTRACTED, CHROMA_DIR, resolve_path
from maintidoc.corpus import image_is_authorized, load_manifest, slugify


# ---------- État de session ----------

def init_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "indexed" not in st.session_state:
        st.session_state.indexed = CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir())
    if "ocr_text" not in st.session_state:
        st.session_state.ocr_text = ""
    if "uploaded_photo_path" not in st.session_state:
        st.session_state.uploaded_photo_path = None
    if "pending_workflow" not in st.session_state:
        st.session_state.pending_workflow = None
    if "last_workflow_state" not in st.session_state:
        st.session_state.last_workflow_state = None


# ---------- Actions d'indexation ----------

def run_extraction(pdf_file, *, document_id: str, equipment_type: str, groups: list[str]) -> bool:
    """Enregistre le PDF chargé dans le manifeste puis extrait les documents modifiés."""
    try:
        from maintidoc.corpus import register_document
        from maintidoc.extract import run_extraction as do_extract, summarize

        RAW_DIR.mkdir(parents=True, exist_ok=True)
        target = RAW_DIR / Path(pdf_file.name).name
        target.write_bytes(pdf_file.getbuffer())
        doc = register_document(
            target,
            document_id=slugify(document_id) if document_id.strip() else None,
            equipment_type=equipment_type or "non_classe",
            access_groups=groups,
        )
        totals = summarize(do_extract())
        st.success(
            f"« {doc.document_id} » enregistré. Corpus : {totals['documents']} document(s), "
            f"{totals['pages']} pages, {totals['tables']} tableaux, {totals['images']} images."
        )
        return True
    except Exception as e:
        st.error(f"Erreur d'extraction : {e}")
        return False


def run_indexing() -> bool:
    """Reconstruit l'index LlamaIndex (texte BGE-M3 + images CLIP) de tout le corpus."""
    try:
        from maintidoc.index_llama import build_all

        build_all()
        st.session_state.indexed = True
        st.success("Indexation terminée.")
        return True
    except Exception as e:
        st.error(f"Erreur d'indexation : {e}")
        return False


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


# ---------- Affichage d'une réponse ----------

def render_sources(tool_calls, question: str, tool_results=None, groups=None):
    """Affiche les outils, leurs résultats sourcés et les images autorisées."""
    tool_results = tool_results or []
    if not tool_calls and not tool_results:
        return
    with st.expander("🔧 Outils et sources consultés", expanded=False):
        for tc in tool_calls:
            st.markdown(f"- **`{tc['name']}`** — `{tc['args']}`")

        for result in tool_results:
            st.markdown(f"#### {result['name']}")
            st.markdown(result["content"])

            # Les outils CLIP renvoient les chemins exacts après « chemin: ».
            # Afficher ces fichiers permet de vérifier visuellement le résultat.
            paths = re.findall(r"chemin:\s*(.+)", result["content"])
            for raw_path in paths:
                path = resolve_path(raw_path.strip())
                # Contrôle d'accès à l'affichage, en plus du filtre de recherche.
                if path.exists() and image_is_authorized(path, groups):
                    st.image(str(path), caption=path.name, width=320)

    # Si un outil CLIP a été utilisé, afficher les images
    if any(tc["name"] == "search_clip" for tc in tool_calls):
        with st.expander("🖼️ Images pertinentes", expanded=True):
            _show_clip_images(question, groups)


def _show_clip_images(question: str, groups, n: int = 3):
    """Recherche CLIP limitée aux documents autorisés, puis affichage."""
    try:
        from maintidoc import vector_store
        from maintidoc.rag import citation_label

        hits = vector_store.query_images(
            vector_store.embed_clip_text(question), groups=groups, n=n
        )
        if not hits:
            st.caption("(aucune image autorisée)")
            return
        cols = st.columns(len(hits))
        for hit, col in zip(hits, cols):
            meta = hit["metadata"]
            path = resolve_path(meta.get("image_path", ""))
            with col:
                if path.exists() and image_is_authorized(path, groups):
                    st.image(str(path), caption=citation_label(meta), use_container_width=True)
                else:
                    st.caption(f"(image indisponible : {path.name})")
    except Exception as e:
        st.caption(f"(impossible d'afficher les images : {e})")


def render_uncited_warning(uncited: list[str]):
    """Signale les phrases de la réponse qui ne citent aucune source."""
    if uncited:
        st.warning(
            f"{len(uncited)} phrase(s) sans référence [Source N] : à vérifier "
            "dans le document avant toute utilisation."
        )


STATUS_DISPLAY = {
    "answered": ("✅", "Réponse sourcée"),
    "needs_clarification": ("❓", "Clarification nécessaire"),
    "abstained": ("⛔", "Pas de réponse fondée"),
}
CONTENT_TYPE_LABELS = {
    "text": "passage", "table": "tableau",
    "image_description": "figure (description)", "image": "figure",
}


def _render_evidence(evidence: dict, groups):
    st.markdown(
        f"**{evidence['ref']} · {evidence['document_id']} p.{evidence['page']} "
        f"{evidence['element_id']}** — {CONTENT_TYPE_LABELS.get(evidence['content_type'], evidence['content_type'])} · "
        f"recherche : {', '.join(evidence['retrievers'])} · "
        f"pertinence : {evidence['rerank_score'] if evidence['rerank_score'] is not None else '—'}"
    )
    path = evidence.get("image_path")
    if path and image_is_authorized(path, groups) and resolve_path(path).exists():
        st.image(str(resolve_path(path)), width=320)
    st.text(evidence["text"][:1500])


def render_structured(result: dict, groups):
    """Affiche une réponse structurée (étape 2) : statut, citations, incertitudes, preuves."""
    answer = result["answer"]
    icon, label = STATUS_DISPLAY.get(answer["status"], ("ℹ️", answer["status"]))
    st.markdown(f"**{icon} {label}**")
    st.markdown(answer["answer"])
    if answer.get("clarification_question"):
        st.info(f"**Question de clarification :** {answer['clarification_question']}", icon="❓")

    observation = result.get("visual_observation")
    if observation:
        with st.expander("📷 Observation visuelle (photo — pas une source documentaire)", expanded=False):
            st.markdown(observation["description"])
            if observation.get("visible_text"):
                st.caption(f"Texte visible : {observation['visible_text']}")
            st.caption(
                f"Équipement identifié : {'oui' if observation['equipment_identified'] else 'non'} · "
                f"Photo lisible : {'oui' if observation['image_legible'] else 'non'} · "
                f"Correspondance avec la figure : {observation['matches_reference']}"
            )

    if answer.get("uncertainties"):
        st.warning("**Incertitudes**\n\n" + "\n".join(f"- {u}" for u in answer["uncertainties"]))
    if answer.get("proposed_action"):
        st.caption(f"Action proposée : {answer['proposed_action']}")

    cited_keys = {(c["document_id"], c["page"], c["element_id"]) for c in answer.get("citations", [])}
    cited = [e for e in result.get("evidence", [])
             if (e["document_id"], e["page"], e["element_id"]) in cited_keys]
    others = [e for e in result.get("evidence", []) if e not in cited]
    if cited:
        st.markdown("**Sources citées**")
        for e in cited:
            with st.expander(f"📄 {e['document_id']} — page {e['page']} — {e['element_id']}"):
                _render_evidence(e, groups)
    if others:
        with st.expander(f"🔎 Autres extraits retrouvés, non cités ({len(others)})"):
            for e in others:
                _render_evidence(e, groups)
                st.divider()
    run = result["run"]
    st.caption(
        f"Modèle {run['llm_model']}"
        + (f" · VLM {run['vlm_model']}" if run.get("vlm_model") else "")
        + f" · prompts {', '.join(run['prompts'].values())} · reranker {run['reranker']}"
        f" · index {run['index_version']} · {run['llm_calls']} appel(s) modèle · {run['latency_s']} s"
    )


def render_message(msg: dict):
    with st.chat_message(msg["role"]):
        if msg.get("structured"):
            render_structured(msg["structured"], st.session_state.get("user_groups", []))
            return
        st.markdown(msg["content"])
        render_uncited_warning(msg.get("uncited_sentences", []))
        if msg["role"] == "assistant" and msg.get("tool_calls"):
            render_sources(
                msg["tool_calls"], msg.get("question", ""), msg.get("tool_results", []),
                st.session_state.get("user_groups", []),
            )
        if msg.get("workflow_state"):
            state = msg["workflow_state"]
            history_count = len(state.get("equipment_history", []))
            ticket_count = len(state.get("open_tickets", []))
            if state.get("created_ticket") and ticket_count == 0:
                ticket_count = 1
            st.caption(
                f"🛠️ MCP consulté · {history_count} intervention(s) · "
                f"{ticket_count} ticket(s) ouvert(s)"
            )


def render_mcp_context(state: dict):
    """Affiche un contexte MCP lisible sans tableaux graphiques Streamlit."""
    history = state.get("equipment_history", [])
    tickets = list(state.get("open_tickets", []))
    created_ticket = state.get("created_ticket")
    if created_ticket and not any(
        ticket.get("ticket_id") == created_ticket.get("ticket_id") for ticket in tickets
    ):
        tickets.insert(0, created_ticket)
    metric_history, metric_tickets = st.columns(2)
    metric_history.metric("Interventions", len(history))
    metric_tickets.metric("Tickets ouverts", len(tickets))

    if state.get("orchestrator_plan"):
        with st.expander("🤖 Parcours multi-agent", expanded=True):
            st.markdown(f"**Orchestrateur**  \n{state['orchestrator_plan']}")
            trouble_status = "Terminé" if state.get("troubleshooting_result") else "Non exécuté"
            warranty_status = "Terminé" if state.get("warranty_result") else "Non exécuté"
            st.markdown(
                f"<div class='agent-flow'>"
                f"<span>🔧 Dépanneur<br><small>{trouble_status}</small></span>"
                f"<b>→</b><span>🛡️ Garantie<br><small>{warranty_status}</small></span>"
                f"<b>→</b><span>🧭 Synthèse<br><small>Orchestrateur</small></span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            if state.get("warranty_result"):
                st.caption(f"Garantie : {state['warranty_result']}")

    if state.get("workflow_error"):
        st.error(state["workflow_error"])
    elif state.get("decision_reason"):
        st.info(state["decision_reason"], icon="ℹ️")

    with st.expander("Dernières interventions", expanded=bool(history)):
        if not history:
            st.caption("Aucune intervention trouvée.")
        for item in history:
            st.markdown(
                f"**{item.get('event_date', 'Date inconnue')} · "
                f"{item.get('action', 'Intervention')}**  \n"
                f"{item.get('description', '')}  \n"
                f"<small>Technicien : {item.get('technician', '—')}</small>",
                unsafe_allow_html=True,
            )

    with st.expander("Tickets en cours", expanded=bool(tickets)):
        if not tickets:
            st.caption("Aucun ticket ouvert pour cet équipement.")
        for ticket in tickets:
            st.markdown(
                f"**{ticket.get('ticket_id', 'Ticket')} · "
                f"{ticket.get('status', 'OPEN')}**  \n"
                f"{ticket.get('title', '')}"
            )


def render_pending_approval():
    """Affiche l'interruption LangGraph et reprend le graphe après décision humaine."""
    pending = st.session_state.pending_workflow
    if not pending:
        return
    request = pending["approval_request"]
    draft = request["draft"]
    st.markdown(
        """
        <div class="approval-heading">
          <span class="approval-icon">⏸</span>
          <div><strong>Décision requise</strong><br><small>Le workflow est en pause. Aucun ticket n'a été créé.</small></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Diagnostic ✓  ·  Historique ✓  ·  Brouillon ✓  ·  Validation en attente")
    with st.container(border=True, key="approval_card"):
        st.markdown(f"### {draft['title']}")
        info_equipment, info_user = st.columns(2)
        info_equipment.caption("ÉQUIPEMENT")
        info_equipment.code(request["equipment_id"], language=None)
        info_user.caption("DEMANDEUR")
        info_user.code(request["user_id"], language=None)

        with st.expander("Consulter la description exacte du ticket", expanded=True):
            st.markdown(draft["description"])

        st.caption(
            f"🔒 Approbation liée à cette version · Empreinte {request['draft_hash'][:16]}…"
        )
        approve_col, reject_col = st.columns(2)
        approve = approve_col.button(
            "✅ Approuver et créer le ticket",
            type="primary",
            use_container_width=True,
            key=f"approve_{pending['thread_id']}",
        )
        reject = reject_col.button(
            "Refuser le brouillon",
            use_container_width=True,
            key=f"reject_{pending['thread_id']}",
        )
    if not approve and not reject:
        return

    from maintidoc.workflow import get_workflow

    with st.spinner("Reprise du workflow sécurisé…"):
        result = get_workflow().resume(
            thread_id=pending["thread_id"],
            action="approve" if approve else "reject",
            user_id=request["user_id"],
            draft_hash=request["draft_hash"],
        )
    state = result["state"]
    st.session_state.last_workflow_state = state
    st.session_state.messages.append({
        "role": "assistant",
        "content": state.get("final_answer", "Workflow terminé."),
        "workflow_state": state,
    })
    st.session_state.pending_workflow = None
    st.rerun()


def render_visual_context(photo):
    """Affiche la photo terrain et le texte OCR que le technicien peut corriger."""
    if photo is None:
        st.markdown(
            "<div class='empty-state'>📷<br><strong>Aucune photo</strong><br>"
            "<small>Ajoutez une pièce, une plaque ou un panneau si nécessaire.</small></div>",
            unsafe_allow_html=True,
        )
        return
    photo_path = RAW_DIR / "user_photo.png"
    photo_path.write_bytes(photo.getbuffer())
    st.session_state.uploaded_photo_path = str(photo_path)
    st.image(photo, caption="Photo utilisateur", use_container_width=True)
    try:
        from maintidoc.agent import _ocr_photo
        if not st.session_state.ocr_text:
            detected = _ocr_photo(str(photo_path))
            st.session_state.ocr_text = "" if detected.startswith("(OCR indisponible") else detected
    except Exception as exc:
        st.warning(f"OCR indisponible : {exc}")
    st.session_state.ocr_text = st.text_area(
        "Texte OCR (modifiable)", value=st.session_state.ocr_text,
        key="ocr_editor", height=120,
    )


# ---------- Page principale ----------

def main():
    st.set_page_config(page_title="MaintiDoc", page_icon="🔧", layout="wide")
    init_state()
    st.markdown("""<style>
    :root {--brand:#155e75;--brand-dark:#164e63;--soft:#ecfeff;--border:#dce7eb;--ink:#16313c}
    .block-container {max-width:1500px;padding-top:1.25rem;padding-bottom:6rem}
    .hero {background:linear-gradient(120deg,var(--brand-dark),#0e7490);color:white;padding:1.35rem 1.6rem;border-radius:18px;margin-bottom:.6rem;box-shadow:0 8px 24px rgba(15,78,99,.15)}
    .hero h1 {font-size:2rem;margin:0 0 .2rem 0}.hero p {margin:0;opacity:.9}
    .hero-badges {display:flex;gap:.5rem;flex-wrap:wrap;margin-top:.8rem}
    .hero-badge {background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.25);padding:.25rem .6rem;border-radius:999px;font-size:.78rem}
    [data-testid="stSidebar"] {border-right:1px solid var(--border)}
    [data-testid="stChatMessage"] {border:1px solid var(--border);border-radius:16px;padding:.35rem .55rem;margin-bottom:.65rem;background:white}
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {background:#fbfeff}
    .approval-heading {display:flex;align-items:center;gap:.75rem;background:#fff7ed;border:1px solid #fdba74;border-radius:14px;padding:.8rem 1rem;margin:.75rem 0 .55rem}
    .approval-icon {font-size:1.35rem}.approval-heading small {color:#9a3412}
    .empty-state {text-align:center;border:1px dashed #b8cdd5;background:#f8fcfd;padding:1.6rem .8rem;border-radius:14px;color:#52717c}
    .conversation-empty {border:1px dashed #b8cdd5;background:#f8fcfd;padding:1.4rem;border-radius:16px;margin:.5rem 0 1rem}
    .conversation-empty h3 {margin-top:0;color:var(--ink)}
    .agent-flow {display:flex;align-items:center;justify-content:space-between;gap:.35rem;margin:.75rem 0}
    .agent-flow span {flex:1;text-align:center;background:#f0f9ff;border:1px solid #bae6fd;border-radius:10px;padding:.55rem .3rem;color:#164e63}
    .agent-flow small {color:#52717c}.agent-flow b {color:#0891b2}
    div[data-testid="stMetric"] {background:#f8fcfd;border:1px solid var(--border);padding:.5rem .7rem;border-radius:12px}
    div[data-testid="stExpander"] {border-color:var(--border);border-radius:12px}
    .stButton button {border-radius:10px}
    </style>""", unsafe_allow_html=True)

    # ----- Sidebar : session puis administration documentaire -----
    with st.sidebar:
        st.title("🔧 MaintiDoc")
        st.caption("Espace technicien")

        st.subheader("Session active")
        workflow_mode = st.toggle(
            "Workflow maintenance",
            value=True,
            help="Consulte l'historique, vérifie les tickets et prépare un brouillon contrôlé.",
        )
        user_id = st.selectbox(
            "Utilisateur",
            ["tech-demo", "readonly-demo", "no-access-demo"],
        )
        user_groups = get_user_groups(user_id)
        st.session_state.user_groups = user_groups
        st.caption(
            "Groupes documentaires : "
            + (", ".join(f"`{g}`" for g in user_groups) or "**aucun** (aucun document visible)")
        )
        equipment_id = st.selectbox(
            "Équipement",
            ["PUMP-ADH-140-02", "PUMP-ADH-120-01"],
            disabled=not workflow_mode,
        )
        if workflow_mode:
            st.success("Multi-agent + MCP HTTP actifs", icon="✅")
        else:
            st.info("Mode documentaire : réponse structurée et sourcée", icon="📚")

        with st.expander("📚 Base documentaire", expanded=not st.session_state.indexed):
            manifest = load_manifest()
            st.caption(
                f"{len(manifest)} document(s) au manifeste : "
                + ", ".join(f"`{d.document_id}`" for d in manifest)
            )
            uploaded = st.file_uploader("Ajouter un PDF au corpus", type=["pdf"])
            if uploaded is not None:
                new_doc_id = st.text_input(
                    "Identifiant du document", value=slugify(Path(uploaded.name).stem)
                )
                new_equipment = st.text_input("Type d'équipement", value="pompe")
                new_groups = st.multiselect(
                    "Groupes autorisés", ["maintenance", "lecture"], default=["maintenance"]
                )
            col1, col2 = st.columns(2)
            with col1:
                extract_btn = st.button(
                    "Extraire",
                    disabled=uploaded is None or not new_groups,
                    use_container_width=True,
                )
            with col2:
                index_btn = st.button(
                    "Indexer", disabled=not EXTRACTED.exists(), use_container_width=True
                )
            st.caption(
                f"PDF {'✓' if any(d.pdf_path.exists() for d in manifest) else '—'} · "
                f"Extraction {'✓' if EXTRACTED.exists() else '—'} · "
                f"Index {'✓' if st.session_state.indexed else '—'}"
            )

        st.divider()
        if st.button("Nouvelle conversation", icon="🗑️", use_container_width=True):
            st.session_state.messages = []
            st.session_state.ocr_text = ""
            st.session_state.uploaded_photo_path = None
            st.session_state.pending_workflow = None
            st.session_state.last_workflow_state = None
            st.rerun()

    mode_label = "LangGraph multi-agent + MCP HTTP" if workflow_mode else "RAG multimodal + reranking + VLM"
    st.markdown(
        f"""
        <div class="hero">
          <h1>Assistant de maintenance</h1>
          <p>Diagnostic documentaire, historique d'interventions et tickets sous contrôle humain.</p>
          <div class="hero-badges">
            <span class="hero-badge">{mode_label}</span>
            <span class="hero-badge">{equipment_id if workflow_mode else 'Tous documents'}</span>
            <span class="hero-badge">Validation humaine obligatoire</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("MaintiDoc ne pilote aucun équipement et ne remplace pas un technicien habilité.")

    # ----- Actions -----
    if extract_btn and uploaded:
        with st.spinner("Extraction en cours…"):
            run_extraction(
                uploaded,
                document_id=new_doc_id,
                equipment_type=new_equipment,
                groups=new_groups,
            )

    if index_btn:
        with st.spinner("Indexation LlamaIndex en cours (peut prendre 1–3 min)…"):
            run_indexing()

    if not st.session_state.indexed:
        st.info("Chargez un PDF, cliquez **1. Extraire** puis **2. Indexer** pour commencer.")
        return

    left, right = st.columns([2.25, 1], gap="large")
    with left:
        st.subheader("Conversation")
        if not st.session_state.messages:
            st.markdown(
                """
                <div class="conversation-empty">
                  <h3>Comment puis-je vous aider ?</h3>
                  <p>Posez une question sur le manuel, décrivez un incident ou demandez la préparation d'un ticket.</p>
                  <small>Exemple : « La pompe présente du bruit et des vibrations anormales. Consulte l'historique et prépare un ticket si nécessaire. »</small>
                </div>
                """,
                unsafe_allow_html=True,
            )
        for msg in st.session_state.messages:
            render_message(msg)
        # Le brouillon apparaît dans le flux, immédiatement après la réponse concernée.
        render_pending_approval()

    with right:
        st.subheader("Contexte de travail")
        photo_tab, maintenance_tab = st.tabs(["📷 Photo", "🛠️ Maintenance"])
        with photo_tab:
            photo = st.file_uploader(
                "Ajouter une photo",
                type=["png", "jpg", "jpeg"],
                key="photo_uploader",
                label_visibility="collapsed",
            )
            render_visual_context(photo)
        with maintenance_tab:
            context_state = (
                st.session_state.pending_workflow.get("state", {})
                if st.session_state.pending_workflow
                else st.session_state.last_workflow_state
            )
            if context_state:
                render_mcp_context(context_state)
            else:
                st.markdown(
                    "<div class='empty-state'>🛠️<br><strong>Aucune consultation</strong><br>"
                    "<small>L'historique et les tickets apparaîtront ici.</small></div>",
                    unsafe_allow_html=True,
                )

    pending_decision = bool(st.session_state.pending_workflow)
    input_placeholder = (
        "Décidez d'abord d'approuver ou de refuser le brouillon…"
        if pending_decision
        else "Décrivez votre question ou l'incident observé…"
    )
    if question := st.chat_input(input_placeholder, disabled=pending_decision):
        photo_path = st.session_state.uploaded_photo_path
        display_question = question
        if st.session_state.ocr_text:
            question += f"\n\n[Texte OCR corrigé par le technicien : {st.session_state.ocr_text}]"
        st.session_state.messages.append({"role": "user", "content": display_question})

        with left, st.chat_message("assistant"):
            uncited: list[str] = []
            structured = None
            with st.spinner("Recherche des sources et rédaction de la réponse…"):
                try:
                    if workflow_mode:
                        from maintidoc.workflow import get_workflow
                        workflow_result = get_workflow().start(
                            user_id=user_id,
                            equipment_id=equipment_id,
                            question=question,
                            photo_path=photo_path,
                        )
                        workflow_state = workflow_result["state"]
                        st.session_state.last_workflow_state = workflow_state
                        diagnosis = workflow_state.get("diagnosis", "")
                        if workflow_result["status"] == "awaiting_approval":
                            answer_text = (
                                f"{diagnosis}\n\n"
                                "J'ai consulté l'historique et les tickets ouverts. "
                                "Un brouillon est prêt et attend votre validation explicite."
                            )
                            st.session_state.pending_workflow = workflow_result
                        else:
                            final = workflow_state.get("final_answer", "")
                            answer_text = f"{diagnosis}\n\n{final}".strip()
                        tool_calls = (
                            workflow_state.get("document_tool_calls", [])
                            + workflow_state.get("specialist_tool_calls", [])
                        )
                        tool_results = (
                            workflow_state.get("document_tool_results", [])
                            + workflow_state.get("specialist_tool_results", [])
                        )
                    else:
                        # Étape 2 : réponse structurée (preuves RRF + reranking, VLM, vérification)
                        from maintidoc.answering import answer_question
                        structured = answer_question(
                            display_question,
                            groups=user_groups,
                            photo_path=photo_path,
                            ocr_text=st.session_state.ocr_text,
                        ).model_dump()
                        answer_text = structured["answer"]["answer"]
                        tool_calls = []
                        tool_results = []
                        workflow_state = None
                except Exception as e:
                    st.error(f"Erreur agent : {e}")
                    # Fallback : RAG simple
                    try:
                        from maintidoc.rag import answer as rag_answer
                        r = rag_answer(question, groups=user_groups)
                        answer_text = r["answer"]
                        tool_calls = []
                        tool_results = []
                        workflow_state = None
                    except Exception as e2:
                        answer_text = f"Erreur : {e2}"
                        tool_calls = []
                        tool_results = []
                        workflow_state = None

            if structured:
                render_structured(structured, user_groups)
            else:
                st.markdown(answer_text)
                render_uncited_warning(uncited)
            if tool_calls:
                render_sources(tool_calls, question, tool_results, user_groups)
            if workflow_state:
                render_mcp_context(workflow_state)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer_text,
            "tool_calls": tool_calls,
            "tool_results": tool_results,
            "uncited_sentences": uncited,
            "structured": structured,
            "question": question,
            "workflow_state": workflow_state,
            "ocr_text": result.get("ocr_text", st.session_state.ocr_text) if 'result' in locals() else st.session_state.ocr_text,
        })
        if st.session_state.pending_workflow:
            st.rerun()


if __name__ == "__main__":
    main()
