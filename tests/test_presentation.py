"""Mise en forme des réponses : citations compactes, ticket, élisions, légendes BLIP."""

from __future__ import annotations

import unittest

from maintidoc.presentation import (
    compact_citations,
    display_excerpt,
    fix_elisions,
    sources_line,
    strip_citations,
)

EVIDENCE = [
    {"ref": "E1", "document_id": "manuel_pompe_adh", "page": 25, "element_id": "table_25_0",
     "content_type": "table", "document_title": "Manuel ADH"},
    {"ref": "E5", "document_id": "manuel_pompe_adh", "page": 25, "element_id": "text_25_0",
     "content_type": "text", "document_title": "Manuel ADH"},
]
RAW = (
    "Roulements usés [manuel_pompe_adh p.25 table_25_0][manuel_pompe_adh p.25 text_25_0]. "
    "Joint usé [manuel_pompe_adh p.25 table_25_0]."
)


class PresentationTests(unittest.TestCase):
    def test_compact_citations_uses_short_refs(self):
        self.assertEqual(
            compact_citations(RAW, EVIDENCE),
            "Roulements usés [E1, E5]. Joint usé [E1].",
        )

    def test_unknown_brackets_are_kept(self):
        text = "Voir [annexe B] et [manuel_pompe_adh p.25 table_25_0]."
        self.assertEqual(compact_citations(text, EVIDENCE), "Voir [annexe B] et [E1].")

    def test_strip_citations_and_sources_line(self):
        self.assertEqual(strip_citations(RAW, EVIDENCE), "Roulements usés. Joint usé.")
        self.assertEqual(sources_line(EVIDENCE), "Manuel ADH : p. 25 (tableau), p. 25 (passage)")

    def test_fix_elisions(self):
        self.assertEqual(fix_elisions("Le équipement et la entrée"), "L'équipement et l'entrée")
        self.assertEqual(fix_elisions("le ou les joints, la une, le haut"), "le ou les joints, la une, le haut")
        self.assertEqual(fix_elisions("Elle a vérifié"), "Elle a vérifié")

    def test_blip_caption_is_hidden(self):
        evidence = {
            "content_type": "image_description",
            "text": "Description visuelle : a red triangle with a sign. Image extraite de la page 20. "
                    "Contexte textuel de la page : ATTENTION",
        }
        self.assertEqual(
            display_excerpt(evidence),
            "Image extraite de la page 20. Contexte textuel de la page : ATTENTION",
        )
        self.assertEqual(display_excerpt({"content_type": "text", "text": "abc"}), "abc")


if __name__ == "__main__":
    unittest.main()
