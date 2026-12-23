"""Client HTTP de l'API MaintiDoc, utilisé par Streamlit et le bot Telegram.

Les clients n'accèdent ni au workflow, ni à la base, ni au serveur MCP : tout passe
par l'API, qui authentifie l'utilisateur et applique les contrôles.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx

import maintidoc.config as config

# Une demande complète prend plusieurs minutes sur CPU.
TIMEOUT = httpx.Timeout(30.0, read=float(config.BUDGET_MAX_SECONDS) + 120.0)


class ApiError(RuntimeError):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def default_http() -> httpx.Client:
    """Connexion HTTP vers l'API (remplacée dans les tests par un TestClient FastAPI)."""
    return httpx.Client(base_url=config.API_URL, timeout=TIMEOUT)


def _detail(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except Exception:
        detail = None
    if isinstance(detail, list):          # erreurs de validation FastAPI
        detail = "; ".join(str(item.get("msg", item)) for item in detail)
    return str(detail or f"Erreur HTTP {response.status_code}")


class ApiClient:
    def __init__(self, token: str | None = None, *, http: httpx.Client | None = None):
        self.token = token
        self.http = http or default_http()

    # ------------------------------------------------------------ bas niveau

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def _request(self, method: str, path: str, **kwargs) -> Any:
        try:
            response = self.http.request(method, path, headers=self._headers(), **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(503, "API MaintiDoc injoignable. Vérifiez qu'elle est démarrée.") from exc
        if response.status_code >= 400:
            raise ApiError(response.status_code, _detail(response))
        if response.headers.get("content-type", "").startswith("application/json"):
            return response.json()
        return response.content

    # ------------------------------------------------------------ authentification

    def login(self, username: str, password: str) -> dict:
        data = self._request("POST", "/auth/token", data={"username": username, "password": password})
        self.token = data["access_token"]
        return data

    def telegram_login(self, telegram_user_id: int, bot_key: str) -> dict:
        try:
            response = self.http.post(
                "/auth/telegram", json={"telegram_user_id": telegram_user_id},
                headers={"X-MaintiDoc-Bot-Key": bot_key},
            )
        except httpx.HTTPError as exc:
            raise ApiError(503, "API MaintiDoc injoignable.") from exc
        if response.status_code >= 400:
            raise ApiError(response.status_code, _detail(response))
        data = response.json()
        self.token = data["access_token"]
        return data

    def me(self) -> dict:
        return self._request("GET", "/me")

    # ------------------------------------------------------------ assistant

    def ask(
        self,
        question: str,
        *,
        mode: str = "maintenance",
        equipment_id: str | None = None,
        photo: tuple[str, bytes, str] | None = None,
        on_step: Callable[[str, str], None] | None = None,
    ) -> dict:
        """Pose une question. ``photo`` = (nom, octets, type MIME).

        Avec ``on_step(nœud, libellé)``, la progression est suivie en direct (NDJSON).
        """
        data = {"question": question, "mode": mode}
        if equipment_id:
            data["equipment_id"] = equipment_id
        files = {"photo": photo} if photo else None
        if on_step is None:
            return self._request("POST", "/ask", data=data, files=files)
        return self._stream("/ask", on_step, data=data, files=files)

    def draft_ticket(self, equipment_id: str, description: str,
                     on_step: Callable[[str, str], None] | None = None) -> dict:
        body = {"equipment_id": equipment_id, "description": description}
        if on_step is None:
            return self._request("POST", "/tickets/draft", json=body)
        return self._stream("/tickets/draft", on_step, json=body)

    def _stream(self, path: str, on_step: Callable[[str, str], None], **kwargs) -> dict:
        try:
            with self.http.stream("POST", path, params={"stream": "true"},
                                  headers=self._headers(), **kwargs) as response:
                if response.status_code >= 400:
                    response.read()
                    raise ApiError(response.status_code, _detail(response))
                for line in response.iter_lines():
                    if not line.strip():
                        continue
                    event = json.loads(line)
                    if event["type"] == "step":
                        on_step(event["node"], event["label"])
                    elif event["type"] == "result":
                        return event["data"]
                    elif event["type"] == "error":
                        raise ApiError(event.get("status", 500), event.get("detail", "Erreur"))
        except httpx.HTTPError as exc:
            raise ApiError(503, "Connexion à l'API interrompue.") from exc
        raise ApiError(502, "Réponse incomplète de l'API.")

    # ------------------------------------------------------------ maintenance

    def history(self, equipment_id: str) -> list[dict]:
        return self._request("GET", f"/history/{equipment_id}")["items"]

    def tickets(self, equipment_id: str) -> list[dict]:
        return self._request("GET", f"/tickets/{equipment_id}")["items"]

    def thread(self, thread_id: str) -> dict:
        return self._request("GET", f"/threads/{thread_id}")

    def approve(self, thread_id: str, draft_hash: str) -> dict:
        return self._request("POST", f"/tickets/{thread_id}/approve", json={"draft_hash": draft_hash})

    def cancel(self, thread_id: str) -> dict:
        return self._request("POST", f"/tickets/{thread_id}/cancel")

    # ------------------------------------------------------------ documents

    def documents(self) -> dict:
        return self._request("GET", "/documents")

    def add_document(self, filename: str, content: bytes, *, document_id: str,
                     equipment_type: str, groups: list[str]) -> dict:
        return self._request(
            "POST", "/documents",
            data={"document_id": document_id, "equipment_type": equipment_type, "groups": groups},
            files={"pdf": (filename, content, "application/pdf")},
        )

    def rebuild_index(self) -> dict:
        return self._request("POST", "/documents/index")

    def evidence_image(self, path: str) -> bytes:
        return self._request("GET", "/evidence-image", params={"path": path})
