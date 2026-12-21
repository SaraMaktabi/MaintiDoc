"""Recherche multimodale : fusion RRF de plusieurs recherches, puis reranking.

Recherches combinées (toutes filtrées par les groupes de l'utilisateur) :
- ``semantic``   : BGE-M3 sur passages, tableaux et descriptions de figures ;
- ``lexical``    : correspondance de mots exacts (références, valeurs) ;
- ``clip_text``  : CLIP multilingue, texte de la question -> figures ;
- ``clip_photo`` : CLIP, photo du technicien -> figures (si une photo est fournie).

Les listes sont fusionnées par Reciprocal Rank Fusion (score = Σ 1/(k + rang)),
puis les meilleurs candidats sont reclassés par un cross-encoder
(``RERANKER_MODE`` : none | base | finetuned).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from maintidoc import vector_store
from maintidoc.config import (
    RERANK_CANDIDATES,
    RERANK_MIN_SCORE,
    RERANK_TOP_K,
    RERANKER_FINETUNED_DIR,
    RERANKER_MODE,
    RERANKER_MODEL,
)
from maintidoc.corpus import normalize_groups
from maintidoc.rag import RRF_K, _lexical_score, _query_tokens

# Une photo quasi identique à une figure du corpus (distance cosinus CLIP) reste une
# preuve même si le reranker textuel la juge peu pertinente pour la question.
STRONG_PHOTO_MATCH = 0.15


@dataclass
class Candidate:
    id: str
    metadata: dict
    text: str
    content_type: str
    retrievers: list[str] = field(default_factory=list)
    rrf_score: float = 0.0
    rerank_score: float | None = None
    photo_distance: float | None = None

    @property
    def image_path(self) -> str | None:
        return self.metadata.get("image_path")

    @property
    def label(self) -> str:
        m = self.metadata
        return f"{m.get('document_id', '?')} p.{m.get('page', '?')} {m.get('element_id', '?')}"


@dataclass
class RetrievalOutput:
    evidence: list[Candidate]
    candidates: list[Candidate]
    reranker: str


# ---------- Recherches élémentaires ----------

def _image_row_to_candidate_row(row: dict) -> dict:
    """Une figure trouvée par CLIP est représentée par sa description indexée."""
    meta = row["metadata"]
    return {**row, "text": meta.get("description", ""), "content_type": "image"}


def gather(
    question: str,
    *,
    groups: Iterable[str] | None,
    photo_path: str | None = None,
    n: int = RERANK_CANDIDATES,
) -> dict[str, list[dict]]:
    """Exécute chaque recherche et renvoie les listes classées, par nom de recherche."""
    lists: dict[str, list[dict]] = {}

    semantic = vector_store.query_text(question, groups=groups, n=n)
    lists["semantic"] = [{**r, "content_type": r["metadata"].get("content_type", "text")}
                         for r in semantic]

    tokens = _query_tokens(question)
    if tokens:
        scored = []
        for row in vector_store.get_text_rows(groups=groups):
            score = _lexical_score(tokens, row["text"])
            if score > 0:
                scored.append((score, row))
        scored.sort(key=lambda item: item[0], reverse=True)
        lists["lexical"] = [
            {**r, "content_type": r["metadata"].get("content_type", "text")}
            for _, r in scored[:n]
        ]

    clip_hits = vector_store.query_images(
        vector_store.embed_clip_text(question), groups=groups, n=5
    )
    lists["clip_text"] = [_image_row_to_candidate_row(r) for r in clip_hits]

    if photo_path and Path(photo_path).exists():
        from PIL import Image

        embedding = vector_store.embed_image(Image.open(photo_path).convert("RGB"))
        photo_hits = vector_store.query_images(embedding, groups=groups, n=5)
        lists["clip_photo"] = [_image_row_to_candidate_row(r) for r in photo_hits]
    return lists


def rrf_fuse(ranked_lists: dict[str, list[dict]], k: int = RRF_K) -> list[Candidate]:
    """Reciprocal Rank Fusion. Un même élément (même id) trouvé par plusieurs
    recherches cumule les scores ; ses recherches d'origine sont conservées."""
    fused: dict[str, Candidate] = {}
    for name, rows in ranked_lists.items():
        for rank, row in enumerate(rows):
            candidate = fused.get(row["id"])
            if candidate is None:
                candidate = Candidate(
                    id=row["id"],
                    metadata=row["metadata"],
                    text=row.get("text", ""),
                    content_type=row.get("content_type", "text"),
                )
                fused[row["id"]] = candidate
            elif candidate.content_type == "image" and row.get("content_type") != "image":
                # Préférer les métadonnées de la collection texte (description indexée).
                candidate.metadata = {**row["metadata"], **candidate.metadata}
                candidate.text = row.get("text") or candidate.text
                candidate.content_type = row.get("content_type", candidate.content_type)
            if name not in candidate.retrievers:
                candidate.retrievers.append(name)
            candidate.rrf_score += 1.0 / (k + rank + 1)
            if name == "clip_photo":
                candidate.photo_distance = row.get("distance")
    return sorted(fused.values(), key=lambda c: c.rrf_score, reverse=True)


# ---------- Reranking ----------

@lru_cache(maxsize=2)
def _cross_encoder(model_path: str):
    import torch
    from sentence_transformers import CrossEncoder

    # Sigmoïde explicite : predict() renvoie une probabilité de pertinence dans [0, 1].
    return CrossEncoder(model_path, max_length=512, activation_fn=torch.nn.Sigmoid())


def reranker_label(mode: str = RERANKER_MODE) -> str:
    if mode == "none":
        return "none"
    if mode == "finetuned":
        version_file = RERANKER_FINETUNED_DIR / "VERSION"
        version = version_file.read_text(encoding="utf-8").strip() if version_file.exists() else "?"
        return f"finetuned:{RERANKER_FINETUNED_DIR.name}@{version}"
    return f"base:{RERANKER_MODEL}"


def _model_path(mode: str) -> str:
    if mode == "finetuned":
        if not RERANKER_FINETUNED_DIR.exists():
            raise FileNotFoundError(
                f"Reranker adapté introuvable ({RERANKER_FINETUNED_DIR}) ; "
                "utilisez MAINTIDOC_RERANKER=base"
            )
        return str(RERANKER_FINETUNED_DIR)
    return RERANKER_MODEL


def rerank(
    question: str,
    candidates: list[Candidate],
    *,
    mode: str = RERANKER_MODE,
    top_k: int = RERANK_TOP_K,
    min_score: float = RERANK_MIN_SCORE,
    scorer=None,
) -> list[Candidate]:
    """Reclasse les candidats et garde les ``top_k`` meilleurs au-dessus de ``min_score``.

    ``scorer`` (liste de paires -> probabilités dans [0, 1]) permet d'injecter un
    modèle de test.
    Sans reranker (mode none), l'ordre RRF est conservé sans seuil.
    """
    if not candidates:
        return []
    if mode == "none":
        return candidates[:top_k]

    if scorer is None:
        model = _cross_encoder(_model_path(mode))
        scorer = model.predict
    pairs = [(question, c.text[:2000]) for c in candidates]
    for candidate, score in zip(candidates, scorer(pairs)):
        candidate.rerank_score = round(float(score), 4)

    ranked = sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)
    kept = [c for c in ranked if (c.rerank_score or 0.0) >= min_score]
    # Une correspondance photo quasi exacte reste une preuve visuelle.
    for candidate in ranked:
        if (
            candidate.photo_distance is not None
            and candidate.photo_distance <= STRONG_PHOTO_MATCH
            and candidate not in kept
        ):
            kept.append(candidate)
    return kept[:top_k]


def retrieve_evidence(
    question: str,
    *,
    groups: Iterable[str] | None,
    photo_path: str | None = None,
    mode: str = RERANKER_MODE,
    top_k: int = RERANK_TOP_K,
) -> RetrievalOutput:
    """Pipeline complet : recherches -> RRF -> reranking. Refus par défaut sans groupe."""
    if not normalize_groups(groups):
        return RetrievalOutput(evidence=[], candidates=[], reranker=reranker_label(mode))
    candidates = rrf_fuse(gather(question, groups=groups, photo_path=photo_path))
    candidates = candidates[:RERANK_CANDIDATES]
    # rerank modifie les candidats ; on garde la liste complète pour l'affichage.
    evidence = rerank(question, candidates, mode=mode, top_k=top_k)
    return RetrievalOutput(evidence=evidence, candidates=candidates, reranker=reranker_label(mode))
