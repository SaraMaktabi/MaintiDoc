"""Serveur MCP de démonstration du service de maintenance."""

from __future__ import annotations

import argparse
import hmac
import os

from mcp.server.fastmcp import Context, FastMCP

# Imports lourds faits au démarrage, AVANT que le transport stdio ne lise stdin :
# sous Windows, les importer pendant une lecture bloquante de stdin (dans un
# outil) peut figer le processus.
import sentence_transformers  # noqa: F401  (chargé ici pour la même raison)

from maintidoc.agent import (
    NO_ACCESS_MESSAGE,
    _query_by_type,
    _search_clip_impl,
    _search_clip_photo_impl,
)
from maintidoc.audit import log_event
from maintidoc.maintenance_store import AuthorizationError, MaintenanceStore
from maintidoc.security import ApprovalError
from maintidoc.retrieval import retrieve_evidence


mcp = FastMCP(
    "MaintiDoc Maintenance Service",
    host=os.getenv("MAINTIDOC_MCP_HOST", "127.0.0.1"),
    port=int(os.getenv("MAINTIDOC_MCP_PORT", "8000")),
    streamable_http_path="/mcp",
    stateless_http=True,
)
store = MaintenanceStore()


def _http_request(ctx: Context | None):
    if ctx is None:
        return None
    try:
        return ctx.request_context.request
    except Exception:
        return None


def _caller(ctx: Context | None = None) -> str:
    """Identité issue de l'en-tête HTTP ou de l'environnement stdio.

    En HTTP, si MAINTIDOC_MCP_SERVICE_KEY est définie (déploiement Docker), l'en-tête
    d'identité n'est accepté que s'il est accompagné de cette clé : seule l'API, qui a
    authentifié l'utilisateur, peut parler au serveur MCP au nom de quelqu'un.
    """
    request = _http_request(ctx)
    if request:
        expected = os.getenv("MAINTIDOC_MCP_SERVICE_KEY")
        if expected and not hmac.compare_digest(
            request.headers.get("x-maintidoc-service-key", ""), expected
        ):
            log_event("mcp_access_denied", reason="service_key")
            raise AuthorizationError("Appel MCP refusé : clé de service absente ou invalide.")
        user_id = request.headers.get("x-maintidoc-user-id")
        if user_id:
            return user_id
    return os.getenv("MAINTIDOC_MCP_USER_ID", "anonymous")


def _audited(tool: str, user_id: str, equipment_id: str | None, call):
    """Exécute un outil et journalise l'appel (métadonnées seulement)."""
    try:
        result = call()
    except (AuthorizationError, ApprovalError) as exc:
        log_event(
            "mcp_access_denied", tool=tool, user_id=user_id,
            equipment_id=equipment_id, reason=type(exc).__name__,
        )
        raise
    log_event("mcp_call", tool=tool, user_id=user_id, equipment_id=equipment_id)
    return result


@mcp.tool()
def get_equipment_history(equipment_id: str, ctx: Context) -> list[dict]:
    """Retourne les dernières interventions autorisées pour un équipement."""
    user_id = _caller(ctx)
    return _audited(
        "get_equipment_history", user_id, equipment_id,
        lambda: store.get_equipment_history(user_id, equipment_id),
    )


@mcp.tool()
def get_open_tickets(equipment_id: str, ctx: Context) -> list[dict]:
    """Retourne les tickets ouverts ou en cours pour un équipement."""
    user_id = _caller(ctx)
    return _audited(
        "get_open_tickets", user_id, equipment_id,
        lambda: store.get_open_tickets(user_id, equipment_id),
    )


def _search_evidence(query: str, *, groups: list[str], photo_path: str | None) -> str:
    """Recherche multimodale complète (RRF + reranking), au format [Source N | étiquette]."""
    if not groups:
        return NO_ACCESS_MESSAGE
    output = retrieve_evidence(query, groups=groups, photo_path=photo_path)
    if not output.evidence:
        return "(aucune source suffisamment pertinente)"
    blocks = []
    for i, c in enumerate(output.evidence, start=1):
        extra = f"\nchemin: {c.image_path}" if c.image_path else ""
        blocks.append(
            f"[Source {i} | {c.label}] ({c.content_type}, pertinence={c.rerank_score}){extra}\n"
            f"{c.text[:900]}"
        )
    return "\n\n---\n\n".join(blocks)


@mcp.tool()
def search_multimodal_documentation(
    query: str,
    ctx: Context,
    content_type: str = "auto",
    photo_path: str = "",
) -> str:
    """Recherche le corpus documentaire (texte, tableaux, images ou photo terrain).

    Seuls les documents autorisés pour les groupes de l'appelant sont consultés ;
    les groupes sont lus côté serveur, jamais fournis par le client.
    """
    user_id = _caller(ctx)
    groups = store.get_user_groups(user_id)
    log_event(
        "mcp_call", tool="search_multimodal_documentation", user_id=user_id,
        content_type=content_type, denied=not groups or None,
    )
    if content_type == "auto":
        return _search_evidence(query, groups=groups, photo_path=photo_path or None)
    if content_type == "photo" and photo_path:
        return _search_clip_photo_impl(photo_path, n=3, groups=groups)
    if content_type == "image":
        return _search_clip_impl(query, n=3, groups=groups)
    mapped_type = "table" if content_type == "table" else "text"
    return _query_by_type(
        query, mapped_type, n=4 if mapped_type == "text" else 2, groups=groups
    )


@mcp.tool()
def create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    approval_token: str,
    ctx: Context,
) -> dict:
    """Crée un ticket uniquement avec une approbation humaine valide."""
    user_id = _caller(ctx)
    return _audited(
        "create_ticket", user_id, equipment_id,
        lambda: store.create_ticket(
            caller_user_id=user_id,
            equipment_id=equipment_id,
            title=title,
            description=description,
            approval_token=approval_token,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default=os.getenv("MAINTIDOC_MCP_TRANSPORT", "stdio"),
    )
    args = parser.parse_args()
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
