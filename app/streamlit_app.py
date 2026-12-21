# app/streamlit_app.py
"""Parcours terrain : PDF → extraction → indexation → photo → OCR → question sourcée."""
import re
import sys
from pathlib import Path

import streamlit as st

# Permettre l'import du package src/
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maintidoc.config import RAW_DIR, PDF_PATH, IMAGES_DIR, EXTRACTED, CHROMA_DIR, resolve_path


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

def run_extraction(pdf_file) -> bool:
    """Sauvegarde le PDF uploadé puis lance extract.py."""
    try:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        target = RAW_DIR / "uploaded.pdf"
        target.write_bytes(pdf_file.getbuffer())

        # Copier aussi sous le nom attendu par config.py
        PDF_PATH.write_bytes(pdf_file.getbuffer())

        # Nettoyer les anciennes images
        if IMAGES_DIR.exists():
            for f in IMAGES_DIR.glob("*.png"):
                f.unlink()

        from maintidoc.extract import run_extraction as do_extract
        result = do_extract()
        st.success(
            f"Extraction OK — {len(result['pages'])} pages, "
            f"{len(result['tables'])} tableaux, {len(result['images'])} images."
        )
        return True
    except Exception as e:
        st.error(f"Erreur d'extraction : {e}")
        return False


def run_indexing() -> bool:
    """Lance l'indexation LlamaIndex (texte + CLIP)."""
    try:
        # Reset Chroma pour éviter les conflits d'embedding
        import shutil
        if CHROMA_DIR.exists():
            shutil.rmtree(CHROMA_DIR, ignore_errors=True)

        from maintidoc.index_llama import build_all
        build_all()
        st.session_state.indexed = True
        st.success("Indexation terminée.")
        return True
    except Exception as e:
        st.error(f"Erreur d'indexation : {e}")
        return False


# ---------- Affichage d'une réponse ----------

def render_sources(tool_calls, question: str, tool_results=None):
    """Affiche les outils, leurs résultats sourcés et les images pertinentes."""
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
                if path.exists():
                    st.image(str(path), caption=path.name, width=320)

    # Si un outil CLIP a été utilisé, afficher les images
    if any(tc["name"] == "search_clip" for tc in tool_calls):
        with st.expander("🖼️ Images pertinentes", expanded=True):
            _show_clip_images(question)


def _show_clip_images(question: str, n: int = 3):
    """Interroge la collection CLIP et affiche les images retournées."""
    try:
        import chromadb
        from sentence_transformers import SentenceTransformer
        from maintidoc.config import COLLECTION_IMAGES, CLIP_MODEL

        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        coll = client.get_collection(COLLECTION_IMAGES)
        clip = SentenceTransformer(CLIP_MODEL)
        emb = clip.encode(question, normalize_embeddings=True).tolist()
        res = coll.query(query_embeddings=[emb], n_results=n)

        cols = st.columns(len(res["ids"][0]))
        for i, col in enumerate(cols):
            meta = res["metadatas"][0][i]
            path = resolve_path(meta.get("image_path", ""))
            with col:
                if path.exists():
                    st.image(str(path), caption=f"page {meta.get('page')}", use_container_width=True)
                else:
                    st.caption(f"(image absente : {path.name})")
    except Exception as e:
        st.caption(f"(impossible d'afficher les images : {e})")


def render_uncited_warning(uncited: list[str]):
    """Signale les phrases de la réponse qui ne citent aucune source."""
    if uncited:
        st.warning(
            f"{len(uncited)} phrase(s) sans référence [Source N] : à vérifier "
            "dans le document avant toute utilisation."
        )


def render_message(msg: dict):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_uncited_warning(msg.get("uncited_sentences", []))
        if msg["role"] == "assistant" and msg.get("tool_calls"):
            render_sources(
                msg["tool_calls"], msg.get("question", ""), msg.get("tool_results", [])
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
            disabled=not workflow_mode,
        )
        equipment_id = st.selectbox(
            "Équipement",
            ["PUMP-ADH-140-02", "PUMP-ADH-120-01"],
            disabled=not workflow_mode,
        )
        if workflow_mode:
            st.success("Multi-agent + MCP HTTP actifs", icon="✅")
        else:
            st.info("Mode documentaire uniquement", icon="📚")

        with st.expander("📚 Base documentaire", expanded=not st.session_state.indexed):
            uploaded = st.file_uploader("Charger un PDF", type=["pdf"])
            col1, col2 = st.columns(2)
            with col1:
                extract_btn = st.button(
                    "Extraire", disabled=uploaded is None, use_container_width=True
                )
            with col2:
                index_btn = st.button(
                    "Indexer", disabled=not EXTRACTED.exists(), use_container_width=True
                )
            st.caption(
                f"PDF {'✓' if PDF_PATH.exists() else '—'} · "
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

    mode_label = "LangGraph multi-agent + MCP HTTP" if workflow_mode else "RAG documentaire"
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
            run_extraction(uploaded)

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
            with st.spinner("L'agent réfléchit…"):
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
                        from maintidoc.agent import answer as agent_answer
                        result = agent_answer(question, photo_path=photo_path)
                        answer_text = result["answer"]
                        tool_calls = result.get("tool_calls", [])
                        tool_results = result.get("tool_results", [])
                        uncited = result.get("uncited_sentences", [])
                        workflow_state = None
                except Exception as e:
                    st.error(f"Erreur agent : {e}")
                    # Fallback : RAG simple
                    try:
                        from maintidoc.rag import answer as rag_answer
                        r = rag_answer(question)
                        answer_text = r["answer"]
                        tool_calls = []
                        tool_results = []
                        workflow_state = None
                    except Exception as e2:
                        answer_text = f"Erreur : {e2}"
                        tool_calls = []
                        tool_results = []
                        workflow_state = None

            st.markdown(answer_text)
            render_uncited_warning(uncited)
            if tool_calls:
                render_sources(tool_calls, question, tool_results)
            if workflow_state:
                render_mcp_context(workflow_state)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer_text,
            "tool_calls": tool_calls,
            "tool_results": tool_results,
            "uncited_sentences": uncited,
            "question": question,
            "workflow_state": workflow_state,
            "ocr_text": result.get("ocr_text", st.session_state.ocr_text) if 'result' in locals() else st.session_state.ocr_text,
        })
        if st.session_state.pending_workflow:
            st.rerun()


if __name__ == "__main__":
    main()
