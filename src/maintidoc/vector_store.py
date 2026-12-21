"""Accès à la base vectorielle (ChromaDB) et aux modèles d'embedding.

Tout le reste du code passe par ce module : changer de base (Qdrant par
exemple) ne demande de réécrire que ces fonctions.

Contrôle d'accès en deux temps :
1. le filtre de groupes est appliqué DANS la requête vectorielle (``where``) ;
2. chaque résultat est revérifié (``is_authorized``) avant d'être renvoyé.
Sans groupe, aucune requête n'est faite (refus par défaut).
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from typing import Any

import chromadb

from maintidoc.config import (
    CHROMA_DIR,
    CLIP_IMAGE_MODEL,
    CLIP_TEXT_MODEL,
    COLLECTION_IMAGES,
    COLLECTION_TEXT,
    EMBED_MODEL_TEXT,
)
from maintidoc.corpus import access_key, is_authorized, normalize_groups


# ---------- Modèles (chargés une seule fois par processus) ----------

@lru_cache(maxsize=1)
def text_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL_TEXT)


@lru_cache(maxsize=1)
def clip_image_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(CLIP_IMAGE_MODEL)


@lru_cache(maxsize=1)
def clip_text_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(CLIP_TEXT_MODEL)


def embed_texts(texts: list[str]) -> list[list[float]]:
    return text_model().encode(texts, normalize_embeddings=True).tolist()


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]


def embed_image(image) -> list[float]:
    return clip_image_model().encode(image, normalize_embeddings=True).tolist()


def embed_clip_text(text: str) -> list[float]:
    return clip_text_model().encode(text, normalize_embeddings=True).tolist()


# ---------- Collections ----------

@lru_cache(maxsize=1)
def client():
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def text_collection():
    return client().get_collection(COLLECTION_TEXT)


def image_collection():
    return client().get_collection(COLLECTION_IMAGES)


def reset_collection(name: str, extra_metadata: dict | None = None):
    """Supprime puis recrée une collection (distance cosinus)."""
    try:
        client().delete_collection(name)
    except Exception:
        pass
    return client().create_collection(
        name, metadata={"hnsw:space": "cosine", **(extra_metadata or {})}
    )


def index_version() -> str:
    """Version de l'index texte, enregistrée à l'indexation (traçabilité des réponses)."""
    try:
        return str((text_collection().metadata or {}).get("index_version", "inconnue"))
    except Exception:
        return "absente"


# ---------- Filtres ----------

def access_filter(groups: Iterable[str] | None) -> dict | None:
    """Clause ``where`` Chroma : au moins un des groupes de l'utilisateur."""
    clauses = [{access_key(g): True} for g in normalize_groups(groups)]
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$or": clauses}


def build_where(groups: Iterable[str] | None, **equals: Any) -> dict | None:
    """Combine le filtre d'accès et des égalités (ex. content_type="table").

    Renvoie None si l'utilisateur n'a aucun groupe : l'appelant ne doit alors
    rien interroger.
    """
    access = access_filter(groups)
    if access is None:
        return None
    clauses = [access] + [{key: value} for key, value in equals.items() if value is not None]
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _rows_from_query(res: dict) -> list[dict]:
    if not res.get("ids") or not res["ids"][0]:
        return []
    documents = (res.get("documents") or [[None] * len(res["ids"][0])])[0]
    return [
        {
            "id": res["ids"][0][i],
            "distance": res["distances"][0][i],
            "metadata": res["metadatas"][0][i] or {},
            "text": documents[i] or "",
        }
        for i in range(len(res["ids"][0]))
    ]


def filter_authorized(rows: list[dict], groups: Iterable[str] | None) -> list[dict]:
    """Seconde vérification, juste avant l'affichage ou l'envoi au LLM."""
    return [row for row in rows if is_authorized(row.get("metadata"), groups)]


# ---------- Requêtes ----------

def query_text(
    question: str,
    *,
    groups: Iterable[str] | None,
    content_type: str | None = None,
    n: int = 5,
    collection=None,
) -> list[dict]:
    """Recherche sémantique dans la collection texte (passages, tableaux, descriptions)."""
    where = build_where(groups, content_type=content_type)
    if where is None:
        return []
    coll = collection if collection is not None else text_collection()
    res = coll.query(
        query_embeddings=[embed_query(question)],
        n_results=n,
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    return filter_authorized(_rows_from_query(res), groups)


def get_text_rows(
    *,
    groups: Iterable[str] | None,
    content_type: str | None = None,
    collection=None,
) -> list[dict]:
    """Tous les éléments autorisés d'un type (utilisé par la recherche lexicale)."""
    where = build_where(groups, content_type=content_type)
    if where is None:
        return []
    coll = collection if collection is not None else text_collection()
    rows = coll.get(where=where, include=["documents", "metadatas"])
    result = [
        {"id": doc_id, "distance": None, "metadata": meta or {}, "text": doc or ""}
        for doc_id, doc, meta in zip(
            rows.get("ids", []), rows.get("documents", []), rows.get("metadatas", [])
        )
    ]
    return filter_authorized(result, groups)


def query_images(
    embedding: list[float],
    *,
    groups: Iterable[str] | None,
    n: int = 3,
    collection=None,
) -> list[dict]:
    """Recherche CLIP dans la collection d'images, limitée aux documents autorisés."""
    where = build_where(groups)
    if where is None:
        return []
    coll = collection if collection is not None else image_collection()
    res = coll.query(
        query_embeddings=[embedding],
        n_results=n,
        where=where,
        include=["metadatas", "distances"],
    )
    return filter_authorized(_rows_from_query(res), groups)
