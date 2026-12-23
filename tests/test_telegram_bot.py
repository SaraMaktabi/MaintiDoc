"""Bot Telegram : commandes de bout en bout à travers l'API (sans serveur Telegram)."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from tests.api_fakes import make_api  # noqa: E402
from tests.workflow_fakes import FakeMCPClient  # noqa: E402

from maintidoc import config, telegram_bot as bot  # noqa: E402

TECH_TG, READONLY_TG, STRANGER_TG = 1001, 1002, 9999


class SentMessage:
    def __init__(self, chat: "FakeChat", text: str):
        self.chat, self.text = chat, text

    async def edit_text(self, text, parse_mode=None):
        self.text = text
        self.chat.edits.append(text)


class FakeChat:
    def __init__(self):
        self.sent: list[SentMessage] = []
        self.edits: list[str] = []

    @property
    def last(self) -> str:
        return self.sent[-1].text


class FakeFile:
    async def download_as_bytearray(self):
        from io import BytesIO

        from PIL import Image

        buffer = BytesIO()
        Image.new("RGB", (8, 8), "white").save(buffer, format="PNG")
        return bytearray(buffer.getvalue())


class FakePhoto:
    async def get_file(self):
        return FakeFile()


class BotHarness:
    """Simule un utilisateur Telegram et sa conversation privée avec le bot."""

    def __init__(self, telegram_id: int):
        self.telegram_id = telegram_id
        self.chat = FakeChat()
        self.chat_data: dict = {}
        self.bot_data: dict = {}

    def send(self, handler, text: str = "", args: list[str] | None = None, *, photo: bool = False, caption=None):
        chat = self.chat

        async def reply_text(message, parse_mode=None):
            sent = SentMessage(chat, message)
            chat.sent.append(sent)
            return sent

        message = SimpleNamespace(text=text, caption=caption, photo=[FakePhoto()] if photo else None,
                                  reply_text=reply_text)
        update = SimpleNamespace(effective_user=SimpleNamespace(id=self.telegram_id), message=message)
        context = SimpleNamespace(args=args or [], chat_data=self.chat_data, bot_data=self.bot_data)
        asyncio.run(handler(update, context))
        return chat.last


class TelegramBotTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._audit = mock.patch.object(config, "AUDIT_LOG", Path(self._tmp.name) / "audit.jsonl")
        self._audit.start()
        self.client, self.store, self.workflow = make_api(self._tmp.name)
        self.store.link_telegram(TECH_TG, "tech-demo")
        self.store.link_telegram(READONLY_TG, "readonly-demo")
        self._http = mock.patch("maintidoc.api_client.default_http", return_value=self.client)
        self._http.start()

    def tearDown(self):
        self._http.stop()
        self.client.close()
        self.workflow.close()
        self._audit.stop()
        self._tmp.cleanup()

    def test_unknown_telegram_account_is_refused(self):
        stranger = BotHarness(STRANGER_TG)
        reply = stranger.send(bot.ask, args=["La", "pompe", "vibre"])
        self.assertIn("n'est associé à aucun utilisateur", reply)
        self.assertIn(str(STRANGER_TG), reply)
        self.assertEqual(FakeMCPClient.calls, [])

    def test_start_and_equipment_selection(self):
        tech = BotHarness(TECH_TG)
        self.assertIn("tech-demo", tech.send(bot.start))
        listing = tech.send(bot.equipment)
        self.assertIn("PUMP-ADH-140-02", listing)
        self.assertIn("PUMP-ADH-120-01", listing)
        tech.send(bot.equipment, args=["pump-adh-140-02"])
        self.assertEqual(tech.chat_data["equipment"], "PUMP-ADH-140-02")
        readonly = BotHarness(READONLY_TG)
        self.assertIn("non autorisé", readonly.send(bot.equipment, args=["PUMP-ADH-120-01"]))

    def test_ask_shows_progress_then_answer_and_draft_then_approve(self):
        tech = BotHarness(TECH_TG)
        final = tech.send(bot.ask, args="La pompe vibre anormalement depuis ce matin".split())
        self.assertTrue(any(edit.startswith("⏳") for edit in tech.chat.edits))
        self.assertIn("Réponse sourcée", final)
        self.assertIn("Brouillon de ticket", final)
        self.assertIn("/approve", final)
        self.assertIn("pending", tech.chat_data)
        # Tant que le brouillon attend, pas de nouvelle demande.
        self.assertIn("attend votre décision", tech.send(bot.ask, args=["Autre", "question"]))
        self.assertIn("FAKE-1", tech.send(bot.approve))
        self.assertEqual(len(FakeMCPClient.created), 1)
        self.assertNotIn("pending", tech.chat_data)
        self.assertIn("Aucun brouillon", tech.send(bot.approve))

    def test_cancel_creates_nothing(self):
        tech = BotHarness(TECH_TG)
        tech.send(bot.create_ticket, args="Fuite au niveau de la garniture".split())
        self.assertIn("Aucun ticket", tech.send(bot.cancel))
        self.assertEqual(FakeMCPClient.created, [])

    def test_another_user_cannot_approve_a_draft(self):
        tech = BotHarness(TECH_TG)
        tech.send(bot.create_ticket, args="Fuite au niveau de la garniture".split())
        # Même conversation (groupe), autre utilisateur : l'API refuse, le fil appartient au technicien.
        intruder = BotHarness(READONLY_TG)
        intruder.chat_data = tech.chat_data
        self.assertIn("introuvable", intruder.send(bot.approve))
        self.assertEqual(FakeMCPClient.created, [])

    def test_photo_with_caption_goes_through_the_workflow(self):
        tech = BotHarness(TECH_TG)
        reply = tech.send(bot.photo_message, photo=True, caption="Cette pompe vibre, que vérifier ?")
        self.assertIn("🛠 Documentation · Photo", reply)          # analyze_image dans le tool_trace
        self.assertIn("⏳ Lecture du texte de la photo…", tech.chat.edits)
        self.assertIn("⏳ Analyse de la photo…", tech.chat.edits)

    def test_free_text_is_a_question_and_history_tickets_work(self):
        tech = BotHarness(TECH_TG)
        tech.send(bot.equipment, args=["PUMP-ADH-140-02"])
        self.assertIn("Historique", tech.send(bot.history))
        self.assertIn("Aucun ticket ouvert", tech.send(bot.tickets))
        self.assertIn("Réponse sourcée", tech.send(bot.text_message, text="Quels contrôles après une vibration ?"))

    def test_formatting_escapes_model_output(self):
        payload = {"mode": "documentation", "status": "completed", "answer_result": {
            "answer": {"status": "answered", "answer": "<b>gras</b> & <script>", "citations": [],
                       "uncertainties": []}, "evidence": []}}
        text = bot.format_answer(payload)
        self.assertIn("&lt;b&gt;gras&lt;/b&gt; &amp; &lt;script&gt;", text)
        self.assertLessEqual(len(bot.format_answer({**payload, "answer_result": {
            "answer": {"status": "answered", "answer": "x" * 10000, "citations": []}, "evidence": []}})), 4096)

    def test_citations_are_shown_as_short_refs(self):
        evidence = [{"ref": "E1", "document_id": "manuel_pompe_adh", "page": 25, "element_id": "table_25_0",
                     "content_type": "table"}]
        text = bot.format_answer({"answer_result": {
            "answer": {"status": "answered", "answer": "Joint usé [manuel_pompe_adh p.25 table_25_0].",
                       "citations": [{"document_id": "manuel_pompe_adh", "page": 25, "element_id": "table_25_0"}],
                       "uncertainties": []},
            "evidence": evidence}})
        self.assertIn("Joint usé [E1].", text)
        self.assertIn("E1 — manuel_pompe_adh, p. 25 (tableau)", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
