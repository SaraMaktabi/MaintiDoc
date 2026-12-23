"""Client MCP local utilisant le transport officiel stdio."""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import socket
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client


# Liste fermée des outils que le client accepte d'appeler (cahier des charges §9 :
# « les outils accessibles sont restreints »). Tout autre nom est refusé localement.
ALLOWED_TOOLS = frozenset({
    "get_equipment_history",
    "get_open_tickets",
    "create_ticket",
    "search_multimodal_documentation",
})


class MaintenanceMCPError(RuntimeError):
    pass


_SERVER_LOCK = threading.Lock()
_MANAGED_SERVERS: list[subprocess.Popen] = []


def _server_reachable(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.35):
            return True
    except OSError:
        return False


def ensure_http_server(server_url: str) -> None:
    """Démarre un serveur MCP HTTP local caché lorsque le port est libre."""
    parsed = urlparse(server_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8000
    if _server_reachable(host, port):
        return
    with _SERVER_LOCK:
        if _server_reachable(host, port):
            return
        env = dict(os.environ)
        env["MAINTIDOC_MCP_HOST"] = host
        env["MAINTIDOC_MCP_PORT"] = str(port)
        src_dir = Path(__file__).resolve().parents[1]
        env["PYTHONPATH"] = os.pathsep.join(
            value for value in [str(src_dir), env.get("PYTHONPATH", "")] if value
        )
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        process = subprocess.Popen(
            [sys.executable, "-m", "maintidoc.mcp_server", "--transport", "streamable-http"],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        _MANAGED_SERVERS.append(process)
        # Le serveur charge LangChain, Chroma et sentence-transformers au démarrage
        # (voir mcp_server.py) : prévoir un délai confortable au premier lancement.
        deadline = time.monotonic() + float(os.getenv("MAINTIDOC_MCP_START_TIMEOUT", "60"))
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise MaintenanceMCPError("Le serveur MCP HTTP s'est arrêté au démarrage")
            if _server_reachable(host, port):
                return
            time.sleep(0.1)
        process.terminate()
        raise MaintenanceMCPError(f"Serveur MCP HTTP indisponible sur {host}:{port}")


@atexit.register
def _stop_managed_servers() -> None:
    for process in _MANAGED_SERVERS:
        if process.poll() is None:
            process.terminate()


class MaintenanceMCPClient:
    def __init__(
        self,
        user_id: str,
        *,
        transport: str = "stdio",
        server_url: str | None = None,
        auto_start_http: bool | None = None,
    ):
        self.user_id = user_id
        self.transport = transport
        self.server_url = server_url or os.getenv(
            "MAINTIDOC_MCP_URL", "http://127.0.0.1:8000/mcp"
        )
        # En déploiement (Docker), le serveur MCP est un service séparé : ne jamais le
        # lancer localement (MAINTIDOC_MCP_AUTOSTART=0).
        if auto_start_http is None:
            auto_start_http = os.getenv("MAINTIDOC_MCP_AUTOSTART", "1") == "1"
        self.auto_start_http = auto_start_http

    def _server_parameters(self) -> StdioServerParameters:
        src_dir = Path(__file__).resolve().parents[1]
        env = dict(os.environ)
        env["MAINTIDOC_MCP_USER_ID"] = self.user_id
        env["PYTHONPATH"] = os.pathsep.join(
            value for value in [str(src_dir), env.get("PYTHONPATH", "")] if value
        )
        return StdioServerParameters(
            command=sys.executable,
            args=["-m", "maintidoc.mcp_server"],
            env=env,
        )

    @staticmethod
    def _decode_result(result: Any) -> Any:
        if getattr(result, "isError", False):
            message = " ".join(
                str(getattr(block, "text", block)) for block in getattr(result, "content", [])
            )
            raise MaintenanceMCPError(message or "Erreur MCP")
        structured = getattr(result, "structuredContent", None)
        if structured is not None:
            # FastMCP enveloppe parfois la valeur sous la clé result.
            return structured.get("result", structured) if isinstance(structured, dict) else structured
        texts = [
            getattr(block, "text", "")
            for block in getattr(result, "content", [])
            if getattr(block, "text", "")
        ]
        if not texts:
            return None
        joined = "\n".join(texts)
        try:
            return json.loads(joined)
        except json.JSONDecodeError:
            return joined

    @asynccontextmanager
    async def _transport_streams(self):
        if self.transport == "streamable-http":
            if self.auto_start_http:
                ensure_http_server(self.server_url)
            timeout = httpx.Timeout(30, read=300)
            headers = {"X-MaintiDoc-User-Id": self.user_id}
            service_key = os.getenv("MAINTIDOC_MCP_SERVICE_KEY")
            if service_key:
                # Prouve au serveur MCP que l'appel vient de l'API, seule à connaître la clé.
                headers["X-MaintiDoc-Service-Key"] = service_key
            async with httpx.AsyncClient(headers=headers, timeout=timeout) as http_client:
                async with streamable_http_client(
                    self.server_url, http_client=http_client
                ) as streams:
                    # MCP v1 retourne (read, write, get_session_id), v2 (read, write).
                    yield streams[0], streams[1]
            return
        async with stdio_client(self._server_parameters()) as streams:
            yield streams[0], streams[1]

    async def _call_async(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        decoded: Any = None
        deferred_error: MaintenanceMCPError | None = None
        async with self._transport_streams() as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)
                try:
                    decoded = self._decode_result(result)
                except MaintenanceMCPError as exc:
                    # Laisser ClientSession et le transport stdio se fermer avant
                    # de propager l'erreur métier, sinon AnyIO l'enveloppe dans un
                    # ExceptionGroup peu lisible sous Windows.
                    deferred_error = exc
        if deferred_error:
            raise deferred_error
        return decoded

    def _call(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        if tool_name not in ALLOWED_TOOLS:
            raise MaintenanceMCPError(f"Outil MCP non autorisé : {tool_name}")
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self._call_async(tool_name, arguments))
        raise MaintenanceMCPError(
            "Le client synchrone MCP ne peut pas être appelé dans une boucle asyncio active"
        )

    def get_equipment_history(self, equipment_id: str) -> list[dict]:
        return self._call("get_equipment_history", {"equipment_id": equipment_id}) or []

    def get_open_tickets(self, equipment_id: str) -> list[dict]:
        return self._call("get_open_tickets", {"equipment_id": equipment_id}) or []

    def create_ticket(
        self,
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
    ) -> dict:
        return self._call(
            "create_ticket",
            {
                "equipment_id": equipment_id,
                "title": title,
                "description": description,
                "approval_token": approval_token,
            },
        )

    def search_multimodal_documentation(
        self,
        *,
        query: str,
        content_type: str = "text",
        photo_path: str | None = None,
    ) -> str:
        return str(self._call(
            "search_multimodal_documentation",
            {
                "query": query,
                "content_type": content_type,
                "photo_path": photo_path or "",
            },
        ))

    async def list_tools_async(self) -> list[str]:
        async with self._transport_streams() as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                response = await session.list_tools()
                return [tool.name for tool in response.tools]

    def list_tools(self) -> list[str]:
        return asyncio.run(self.list_tools_async())
