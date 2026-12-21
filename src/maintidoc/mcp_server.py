"""Serveur MCP de démonstration du service de maintenance."""

from __future__ import annotations

import argparse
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
from maintidoc.maintenance_store import MaintenanceStore
from maintidoc.retrieval import retrieve_evidence


mcp = FastMCP(
    "MaintiDoc Maintenance Service",
    host=os.getenv("MAINTIDOC_MCP_HOST", "127.0.0.1"),
    port=int(os.getenv("MAINTIDOC_MCP_PORT", "8000")),
    streamable_http_path="/mcp",
    stateless_http=True,
)
store = MaintenanceStore()


def _caller(ctx: Context | None = None) -> str:
    """Identité issue de l'en-tête HTTP ou de l'environnement stdio."""
    if ctx is not None:
        try:
            request = ctx.request_context.request
            if request:
                user_id = request.headers.get("x-maintidoc-user-id")
                if user_id:
                    return user_id
        except Exception:
            pass
    return os.getenv("MAINTIDOC_MCP_USER_ID", "anonymous")


@mcp.tool()
def get_equipment_history(equipment_id: str, ctx: Context) -> list[dict]:
    """Retourne les dernières interventions autorisées pour un équipement."""
    return store.get_equipment_history(_caller(ctx), equipment_id)


@mcp.tool()
def get_open_tickets(equipment_id: str, ctx: Context) -> list[dict]:
    """Retourne les tickets ouverts ou en cours pour un équipement."""
    return store.get_open_tickets(_caller(ctx), equipment_id)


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
    groups = store.get_user_groups(_caller(ctx))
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
    return store.create_ticket(
        caller_user_id=_caller(ctx),
        equipment_id=equipment_id,
        title=title,
        description=description,
        approval_token=approval_token,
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
