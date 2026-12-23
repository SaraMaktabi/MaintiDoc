"""Mise en forme des réponses pour l'affichage (Streamlit, bot Telegram, ticket).

La réponse du pipeline garde des citations complètes et traçables
(``[manuel_pompe_adh p.25 table_25_0]``). Pour la lecture, on les remplace par les
références courtes des preuves (``[E1, E5]``) ; dans un ticket, qui se lit sans le
panneau des sources, on les retire du texte et on liste les sources une seule fois.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

_CITATION_RUN = re.compile(r"(?:[ \t]*\[[^\[\]\n]{1,200}\])+")
_CITATION = re.compile(r"\[([^\[\]\n]{1,200})\]")
_SPACE_BEFORE_PUNCT = re.compile(r"[ \t]+([.,;:)])")

CONTENT_TYPES = {"text": "passage", "table": "tableau", "image_description": "figure", "image": "figure"}

# Article élidé devant une voyelle (« Le équipement » -> « L'équipement »).
_ELISION = re.compile(r"\b([Ll])[ea] (?!(?:ou|où|un|une|y)\b)([aeéèêiîoôuûAEÉÈÊIÎOÔUÛ])")

# Légende BLIP (anglais) ajoutée à l'indexation des figures ; inutile à l'affichage.
_BLIP_CAPTION = re.compile(r"^Description visuelle : .*?\. (?=Image extraite de la page)", re.S)


def evidence_label(evidence: Mapping) -> str:
    return f"{evidence['document_id']} p.{evidence['page']} {evidence['element_id']}"


def _refs_by_label(evidence: Iterable[Mapping]) -> dict[str, str]:
    return {evidence_label(e): e["ref"] for e in evidence}


def compact_citations(text: str, evidence: Iterable[Mapping]) -> str:
    """``[doc p.25 table_25_0][doc p.25 text_25_0]`` -> `` [E1, E5]`` (preuves connues seulement)."""
    by_label = _refs_by_label(evidence)

    def replace(match: re.Match) -> str:
        refs = [by_label.get(label.strip()) for label in _CITATION.findall(match.group(0))]
        if not refs or not all(refs):
            return match.group(0)
        return " [" + ", ".join(dict.fromkeys(refs)) + "]"

    return _CITATION_RUN.sub(replace, text)


def strip_citations(text: str, evidence: Iterable[Mapping]) -> str:
    """Retire les citations connues du texte (elles sont listées à part)."""
    by_label = _refs_by_label(evidence)

    def replace(match: re.Match) -> str:
        labels = _CITATION.findall(match.group(0))
        return "" if labels and all(label.strip() in by_label for label in labels) else match.group(0)

    return _SPACE_BEFORE_PUNCT.sub(r"\1", _CITATION_RUN.sub(replace, text))


def sources_line(cited: Iterable[Mapping], titles: Mapping[str, str] | None = None) -> str:
    """« Titre : p. 25 (tableau), p. 25 (passage) », un groupe par document."""
    titles = titles or {}
    grouped: dict[str, list[str]] = {}
    for e in cited:
        title = titles.get(e["document_id"]) or e.get("document_title") or e["document_id"]
        grouped.setdefault(title, []).append(
            f"p. {e['page']} ({CONTENT_TYPES.get(e['content_type'], e['content_type'])})"
        )
    return " ; ".join(f"{title} : {', '.join(dict.fromkeys(pages))}" for title, pages in grouped.items())


def fix_elisions(text: str) -> str:
    return _ELISION.sub(r"\1'\2", text)


def display_excerpt(evidence: Mapping) -> str:
    """Extrait affiché : sans la légende anglaise générée automatiquement pour les figures."""
    text = evidence.get("text", "")
    if evidence.get("content_type") == "image_description":
        text = _BLIP_CAPTION.sub("", text)
    return text
