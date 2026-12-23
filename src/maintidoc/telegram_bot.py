"""Bot Telegram MaintiDoc (étape 4), client de l'API FastAPI.

Le bot ne parle qu'à l'API. Il obtient un jeton par utilisateur via ``/auth/telegram``
(clé de service du bot + identifiant Telegram) : l'API retrouve le compte applicatif
dans la table d'association ``telegram_user_id → user_id``. Un compte Telegram non
associé est refusé ; l'association se fait côté serveur :

    uv run python -m maintidoc.main link-telegram <telegram_id> <utilisateur>

Commandes :
    /start, /help            aide et compte associé
    /equipment [ID]          équipements autorisés / choisir l'équipement courant
    /ask <question>          question ou incident sur l'équipement courant
    /analyze                 comment envoyer une photo (photo + légende = question)
    /history, /tickets       historique et tickets ouverts (via MCP)
    /create_ticket <texte>   préparer un brouillon de ticket
    /approve, /cancel        décider du brouillon en attente

Lancement : ``TELEGRAM_BOT_TOKEN=... uv run python -m maintidoc.main bot``.
"""

from __future__ import annotations

import asyncio
import html
import os
import re
import time
from typing import Any

from maintidoc import api_client
from maintidoc.api_client import ApiClient, ApiError
from maintidoc.config import BOT_SERVICE_KEY_ENV
from maintidoc.labels import STATUS_LABELS, TRACE_LABELS
from maintidoc.presentation import compact_citations

MAX_MESSAGE = 3900          # limite Telegram : 4096 caractères
DEFAULT_PHOTO_QUESTION = "Que montre cette photo ? Identifie l'équipement et les anomalies visibles."
STATUS_ICONS = {"answered": "✅", "needs_clarification": "❓", "abstained": "⛔"}
CONTENT_TYPES = {"text": "passage", "table": "tableau", "image_description": "figure", "image": "figure"}

HELP = (
    "<b>MaintiDoc</b> — assistant de maintenance\n\n"
    "/equipment — choisir l'équipement\n"
    "/ask &lt;question&gt; — question ou incident (ou écrivez simplement votre message)\n"
    "/analyze — envoyer une photo (la légende sert de question)\n"
    "/history — dernières interventions\n"
    "/tickets — tickets ouverts\n"
    "/create_ticket &lt;description&gt; — préparer un ticket\n"
    "/approve · /cancel — décider du brouillon en attente\n\n"
    "Aucun ticket n'est créé sans votre approbation explicite."
)


# ============================================================ mise en forme (fonctions pures)

def _clip(text: str, limit: int = MAX_MESSAGE) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _plain(text: str) -> str:
    """Texte Markdown simple → texte échappé pour le mode HTML de Telegram."""
    return html.escape(re.sub(r"\*\*(.+?)\*\*", r"\1", text or ""), quote=False)


def format_answer(payload: dict, titles: dict[str, str] | None = None) -> str:
    titles = titles or {}
    parts: list[str] = []
    result = payload.get("answer_result")
    if result:
        answer = result["answer"]
        parts.append(f"{STATUS_ICONS.get(answer['status'], 'ℹ️')} <b>{STATUS_LABELS.get(answer['status'], answer['status'])}</b>")
        parts.append(_plain(compact_citations(answer["answer"], result.get("evidence", []))))
        if answer.get("clarification_question"):
            parts.append(f"❓ {_plain(answer['clarification_question'])}")
        if answer.get("proposed_action"):
            parts.append(f"💡 <b>Action proposée</b> : {_plain(answer['proposed_action'])}")
        if answer.get("uncertainties"):
            parts.append("⚠️ <b>Points d'attention</b>\n" + "\n".join(f"• {_plain(u)}" for u in answer["uncertainties"]))
        cited = {(c["document_id"], c["page"], c["element_id"]) for c in answer.get("citations", [])}
        sources = [e for e in result.get("evidence", []) if (e["document_id"], e["page"], e["element_id"]) in cited]
        if sources:
            parts.append("📚 <b>Sources</b>\n" + "\n".join(
                f"{e['ref']} — {html.escape(titles.get(e['document_id'], e['document_id']))}, "
                f"p. {e['page']} ({CONTENT_TYPES.get(e['content_type'], e['content_type'])})"
                for e in sources
            ))
    if any(e.startswith("injection") for e in payload.get("security_events") or []):
        parts.append("🛡️ Des instructions suspectes trouvées dans les données ont été écartées.")
    steps = [TRACE_LABELS.get(t, t) for t in payload.get("tool_trace") or []]
    if steps:
        parts.append("🛠 " + " · ".join(steps))
    if payload.get("mode") == "maintenance":
        if payload.get("status") == "awaiting_approval" and payload.get("approval_request"):
            draft = payload["approval_request"]["draft"]
            parts.append(
                f"📝 <b>Brouillon de ticket</b> — {html.escape(draft['title'])}\n{_plain(draft['description'])}\n\n"
                "Rien n'a encore été créé. /approve pour créer le ticket · /cancel pour le refuser."
            )
        elif payload.get("final_answer"):
            icon = "🎫" if payload.get("created_ticket") else "ℹ️"
            parts.append(f"{icon} {_plain(payload['final_answer'])}")
    return _clip("\n\n".join(parts) or "Aucune réponse.")


def format_history(equipment_id: str, items: list[dict]) -> str:
    if not items:
        return f"Aucune intervention enregistrée pour {html.escape(equipment_id)}."
    lines = [f"🗂 <b>Historique — {html.escape(equipment_id)}</b>"]
    for item in items[:10]:
        lines.append(f"<b>{html.escape(str(item.get('event_date', '')))}</b> · {html.escape(str(item.get('action', '')))}\n"
                     f"{html.escape(str(item.get('description', '')))} ({html.escape(str(item.get('technician', '—')))})")
    return _clip("\n\n".join(lines))


def format_tickets(equipment_id: str, items: list[dict]) -> str:
    if not items:
        return f"Aucun ticket ouvert pour {html.escape(equipment_id)}."
    lines = [f"🎫 <b>Tickets ouverts — {html.escape(equipment_id)}</b>"]
    for ticket in items[:10]:
        lines.append(f"<b>{html.escape(str(ticket.get('ticket_id', '')))}</b> [{html.escape(str(ticket.get('status', '')))}] "
                     f"{html.escape(str(ticket.get('title', '')))}")
    return _clip("\n".join(lines))


def unknown_account_message(telegram_user_id: int) -> str:
    return (
        "🔒 Ce compte Telegram n'est associé à aucun utilisateur MaintiDoc.\n"
        f"Communiquez votre identifiant <code>{telegram_user_id}</code> à un administrateur."
    )


# ============================================================ session API par utilisateur Telegram

async def api_for(update, context) -> ApiClient | None:
    """Client API authentifié pour l'auteur du message ; None (et message) si refusé."""
    telegram_id = update.effective_user.id
    tokens: dict = context.bot_data.setdefault("tokens", {})
    cached = tokens.get(telegram_id)
    if cached and cached[1] > time.time() + 60:
        return ApiClient(cached[0], http=api_client.default_http())
    client = ApiClient(http=api_client.default_http())
    try:
        data = await asyncio.to_thread(client.telegram_login, telegram_id, os.getenv(BOT_SERVICE_KEY_ENV, ""))
    except ApiError as exc:
        if exc.status_code == 403:
            await update.message.reply_text(unknown_account_message(telegram_id), parse_mode="HTML")
        else:
            await update.message.reply_text(f"⚠️ {exc.detail}")
        return None
    tokens[telegram_id] = (data["access_token"], time.time() + data["expires_in"])
    return client


async def _profile(client: ApiClient, context) -> dict:
    profile = await asyncio.to_thread(client.me)
    if "titles" not in context.bot_data:
        try:
            docs = await asyncio.to_thread(client.documents)
            context.bot_data["titles"] = {d["document_id"]: d["title"] for d in docs["documents"]}
        except ApiError:
            context.bot_data["titles"] = {}
    return profile


async def _current_equipment(update, context, client: ApiClient) -> str | None:
    profile = await _profile(client, context)
    allowed = [e["equipment_id"] for e in profile["equipment"]]
    current = context.chat_data.get("equipment")
    if current not in allowed:
        current = allowed[0] if allowed else None
        context.chat_data["equipment"] = current
    if current is None:
        await update.message.reply_text("Aucun équipement autorisé pour votre compte.")
    return current


async def _run_with_progress(update, context, call) -> dict | None:
    """Exécute ``call(on_step)`` dans un fil et affiche la progression en éditant un message."""
    progress = await update.message.reply_text("⏳ Traitement de votre demande…")
    loop = asyncio.get_running_loop()
    last: dict[str, str] = {"label": ""}
    edits: list = []

    def on_step(_node: str, label: str) -> None:
        if label != last["label"]:
            last["label"] = label
            edits.append(asyncio.run_coroutine_threadsafe(progress.edit_text(f"⏳ {label}…"), loop))

    async def settle() -> None:
        # Attendre les éditions de progression : aucune ne doit écraser la réponse finale.
        await asyncio.gather(*(asyncio.wrap_future(f) for f in edits), return_exceptions=True)

    try:
        payload = await asyncio.to_thread(call, on_step)
    except ApiError as exc:
        await settle()
        await progress.edit_text(f"⚠️ {exc.detail}")
        return None
    await settle()
    if payload.get("status") == "awaiting_approval":
        context.chat_data["pending"] = {
            "thread_id": payload["thread_id"],
            "draft_hash": payload["approval_request"]["draft_hash"],
        }
    await progress.edit_text(format_answer(payload, context.bot_data.get("titles")), parse_mode="HTML")
    return payload


async def _blocked_by_pending(update, context) -> bool:
    if context.chat_data.get("pending"):
        await update.message.reply_text("Un brouillon de ticket attend votre décision : /approve ou /cancel.")
        return True
    return False


# ============================================================ commandes

async def start(update, context) -> None:
    client = await api_for(update, context)
    if client is None:
        return
    profile = await _profile(client, context)
    equipment = context.chat_data.get("equipment") or (profile["equipment"][0]["equipment_id"] if profile["equipment"] else "—")
    await update.message.reply_text(
        f"Bonjour <b>{html.escape(profile['user_id'])}</b>. Équipement courant : <b>{html.escape(equipment)}</b>.\n\n{HELP}",
        parse_mode="HTML",
    )


async def equipment(update, context) -> None:
    client = await api_for(update, context)
    if client is None:
        return
    profile = await _profile(client, context)
    allowed = {e["equipment_id"]: e for e in profile["equipment"]}
    if context.args:
        choice = context.args[0].strip().upper()
        if choice not in allowed:
            await update.message.reply_text("Équipement inconnu ou non autorisé. /equipment pour la liste.")
            return
        context.chat_data["equipment"] = choice
        await update.message.reply_text(f"Équipement courant : {choice} — {allowed[choice]['name']}.")
        return
    if not allowed:
        await update.message.reply_text("Aucun équipement autorisé pour votre compte.")
        return
    current = context.chat_data.get("equipment")
    lines = [f"{'▶' if eid == current else '•'} <code>{html.escape(eid)}</code> — {html.escape(e['name'])}"
             for eid, e in allowed.items()]
    await update.message.reply_text("Équipements autorisés :\n" + "\n".join(lines) +
                                    "\n\nChoisir : /equipment &lt;ID&gt;", parse_mode="HTML")


async def ask(update, context, question: str | None = None, photo: tuple | None = None) -> None:
    question = (question if question is not None else " ".join(context.args or [])).strip()
    if not question:
        await update.message.reply_text("Usage : /ask <votre question ou description de l'incident>")
        return
    client = await api_for(update, context)
    if client is None or await _blocked_by_pending(update, context):
        return
    equipment_id = await _current_equipment(update, context, client)
    if equipment_id:
        await _run_with_progress(update, context, lambda on_step: client.ask(
            question, mode="maintenance", equipment_id=equipment_id, photo=photo, on_step=on_step))
    else:
        await _run_with_progress(update, context, lambda on_step: client.ask(
            question, mode="documentation", photo=photo, on_step=on_step))


async def text_message(update, context) -> None:
    """Un message libre est traité comme /ask."""
    await ask(update, context, question=update.message.text or "")


async def analyze(update, context) -> None:
    await update.message.reply_text(
        "📷 Envoyez une photo de l'équipement (plaque, pièce, panneau). "
        "Ajoutez votre question en légende ; sans légende, j'identifie l'équipement et les anomalies visibles."
    )


async def photo_message(update, context) -> None:
    largest = update.message.photo[-1]
    telegram_file = await largest.get_file()
    content = bytes(await telegram_file.download_as_bytearray())
    question = (update.message.caption or "").strip() or DEFAULT_PHOTO_QUESTION
    await ask(update, context, question=question, photo=("photo.jpg", content, "image/jpeg"))


async def history(update, context) -> None:
    client = await api_for(update, context)
    if client is None:
        return
    equipment_id = await _current_equipment(update, context, client)
    if not equipment_id:
        return
    try:
        items = await asyncio.to_thread(client.history, equipment_id)
    except ApiError as exc:
        await update.message.reply_text(f"⚠️ {exc.detail}")
        return
    await update.message.reply_text(format_history(equipment_id, items), parse_mode="HTML")


async def tickets(update, context) -> None:
    client = await api_for(update, context)
    if client is None:
        return
    equipment_id = await _current_equipment(update, context, client)
    if not equipment_id:
        return
    try:
        items = await asyncio.to_thread(client.tickets, equipment_id)
    except ApiError as exc:
        await update.message.reply_text(f"⚠️ {exc.detail}")
        return
    await update.message.reply_text(format_tickets(equipment_id, items), parse_mode="HTML")


async def create_ticket(update, context) -> None:
    description = " ".join(context.args or []).strip()
    if not description:
        await update.message.reply_text("Usage : /create_ticket <description du problème>")
        return
    client = await api_for(update, context)
    if client is None or await _blocked_by_pending(update, context):
        return
    equipment_id = await _current_equipment(update, context, client)
    if equipment_id:
        await _run_with_progress(update, context,
                                 lambda on_step: client.draft_ticket(equipment_id, description, on_step=on_step))


async def _decide(update, context, approve: bool) -> None:
    pending = context.chat_data.get("pending")
    if not pending:
        await update.message.reply_text("Aucun brouillon de ticket en attente.")
        return
    client = await api_for(update, context)
    if client is None:
        return
    try:
        if approve:
            payload = await asyncio.to_thread(client.approve, pending["thread_id"], pending["draft_hash"])
        else:
            payload = await asyncio.to_thread(client.cancel, pending["thread_id"])
    except ApiError as exc:
        if exc.status_code in (404, 409):
            context.chat_data.pop("pending", None)
        await update.message.reply_text(f"⚠️ {exc.detail}")
        return
    context.chat_data.pop("pending", None)
    icon = "🎫" if payload.get("created_ticket") else "🚫"
    await update.message.reply_text(f"{icon} {_plain(payload.get('final_answer') or 'Terminé.')}", parse_mode="HTML")


async def approve(update, context) -> None:
    await _decide(update, context, approve=True)


async def cancel(update, context) -> None:
    await _decide(update, context, approve=False)


COMMANDS: dict[str, Any] = {
    "start": start, "help": start, "equipment": equipment, "ask": ask, "analyze": analyze,
    "history": history, "tickets": tickets, "create_ticket": create_ticket,
    "approve": approve, "cancel": cancel,
}


def build_application(token: str):
    from telegram.ext import Application, CommandHandler, MessageHandler, filters

    application = Application.builder().token(token).concurrent_updates(True).build()
    for name, handler in COMMANDS.items():
        application.add_handler(CommandHandler(name, handler))
    application.add_handler(MessageHandler(filters.PHOTO, photo_message))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, text_message))
    return application


def run() -> None:   # pragma: no cover - lancement manuel
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN manquant (jeton donné par @BotFather).")
    if len(os.getenv(BOT_SERVICE_KEY_ENV, "")) < 32:
        raise SystemExit(f"{BOT_SERVICE_KEY_ENV} manquant ou trop court (≥ 32 caractères, identique côté API).")
    build_application(token).run_polling()
