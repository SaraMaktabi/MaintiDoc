"""Tests de la phase 1 : manifeste, métadonnées, citations et filtrage par groupe.

Ces tests n'utilisent ni le vrai index ni les modèles d'embedding : une
collection Chroma éphémère et des vecteurs fixes suffisent à vérifier le
contrôle d'accès.

    uv run python -m unittest tests.test_phase1 -v
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# Journal d'audit des tests : jamais dans logs/ du projet.
os.environ.setdefault("MAINTIDOC_AUDIT_LOG", os.path.join(tempfile.gettempdir(), "maintidoc-tests-audit.jsonl"))
os.environ.setdefault("MAINTIDOC_APPROVAL_SECRET", "test-only-secret-" + "x" * 32)

import chromadb

from maintidoc import vector_store
from maintidoc.corpus import (
    DocumentInfo,
    image_is_authorized,
    is_authorized,
    load_manifest,
    register_document,
)
from maintidoc.maintenance_store import MaintenanceStore
from maintidoc.rag import citation_label, format_context, search_by_type


DOC_A = DocumentInfo(
    path="data/raw/a.pdf",
    document_id="manuel_a",
    title="Manuel A",
    version="1.0",
    equipment_type="pompe",
    access_groups=("maintenance",),
)
DOC_B = DocumentInfo(
    path="data/raw/b.pdf",
    document_id="manuel_confidentiel",
    title="Manuel confidentiel",
    version="2.0",
    equipment_type="moteur",
    access_groups=("direction",),
)
FIXED_VECTOR = [1.0, 0.0, 0.0]


def _fake_collection():
    """Deux documents, deux groupes différents, mêmes vecteurs (seul le filtre décide)."""
    client = chromadb.EphemeralClient()
    name = f"test_{uuid.uuid4().hex}"
    collection = client.create_collection(name, metadata={"hnsw:space": "cosine"})
    rows = [
        (DOC_A, "text_9_0", "text", "La pompe ADH 140 a une puissance de 3,0 kW."),
        (DOC_A, "table_9_0", "table", "| ADH 140 | 3.0 kW |"),
        (DOC_B, "text_2_0", "text", "Procédure confidentielle pompe ADH 140 moteur."),
    ]
    collection.add(
        ids=[f"{doc.document_id}:{element}" for doc, element, _, _ in rows],
        embeddings=[FIXED_VECTOR for _ in rows],
        documents=[text for *_, text in rows],
        metadatas=[
            {**doc.metadata(), "element_id": element, "content_type": ctype,
             "page": int(element.split("_")[1])}
            for doc, element, ctype, _ in rows
        ],
    )
    return collection


class ManifestTests(unittest.TestCase):
    def test_project_manifest_is_valid(self):
        docs = load_manifest()
        self.assertGreaterEqual(len(docs), 1)
        for doc in docs:
            self.assertTrue(doc.access_groups)
            self.assertTrue(doc.document_id)

    def test_metadata_has_required_fields_and_group_flags(self):
        meta = DOC_A.metadata()
        for key in ("document_id", "document_title", "document_version",
                    "equipment_type", "access_groups"):
            self.assertIn(key, meta)
        self.assertTrue(meta["access__maintenance"])
        self.assertNotIn("access__direction", meta)

    def test_register_document_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = Path(temp_dir) / "corpus.yaml"
            doc = register_document(
                ROOT / "data" / "raw" / "Moteur Électrique.pdf",
                equipment_type="Moteur",
                access_groups=["maintenance"],
                manifest_path=manifest,
            )
            self.assertEqual(doc.document_id, "moteur_electrique")
            self.assertEqual(doc.path, "data/raw/Moteur Électrique.pdf")
            # Réenregistrer le même identifiant remplace l'entrée au lieu de la dupliquer.
            register_document(
                ROOT / "data" / "raw" / "Moteur Électrique.pdf",
                version="2.0",
                access_groups=["lecture"],
                manifest_path=manifest,
            )
            docs = load_manifest(manifest)
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0].version, "2.0")
            self.assertEqual(docs[0].access_groups, ("lecture",))

    def test_invalid_entries_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = Path(temp_dir) / "corpus.yaml"
            manifest.write_text(
                "documents:\n  - path: a.pdf\n    document_id: doc_a\n    access_groups: []\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_manifest(manifest)


class AccessControlTests(unittest.TestCase):
    def setUp(self):
        self.collection = _fake_collection()
        patcher = mock.patch.object(vector_store, "embed_query", return_value=FIXED_VECTOR)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _search(self, groups, content_type="text"):
        return search_by_type(
            "puissance pompe ADH 140", content_type, 10,
            groups=groups, collection=self.collection,
        )

    def test_user_without_group_receives_nothing(self):
        self.assertEqual(self._search([]), [])
        self.assertEqual(self._search(None), [])
        self.assertEqual(self._search(["groupe_inconnu"]), [])

    def test_filter_is_applied_in_query_and_lexical_search(self):
        hits = self._search(["maintenance"])
        self.assertEqual({h["metadata"]["document_id"] for h in hits}, {"manuel_a"})
        hits = self._search(["direction"])
        self.assertEqual({h["metadata"]["document_id"] for h in hits}, {"manuel_confidentiel"})

    def test_several_groups_see_union(self):
        hits = self._search(["maintenance", "direction"])
        self.assertEqual(
            {h["metadata"]["document_id"] for h in hits},
            {"manuel_a", "manuel_confidentiel"},
        )

    def test_where_clause_combines_access_and_type(self):
        self.assertIsNone(vector_store.build_where([], content_type="text"))
        self.assertEqual(
            vector_store.build_where(["maintenance"], content_type="table"),
            {"$and": [{"access__maintenance": True}, {"content_type": "table"}]},
        )

    def test_second_check_drops_unauthorized_rows(self):
        rows = [{"metadata": DOC_A.metadata()}, {"metadata": DOC_B.metadata()}]
        kept = vector_store.filter_authorized(rows, ["maintenance"])
        self.assertEqual(len(kept), 1)
        self.assertTrue(is_authorized(kept[0]["metadata"], ["maintenance"]))

    def test_image_display_check(self):
        image = ROOT / "data" / "images" / "manuel_pompe_adh" / "page6_img0.png"
        self.assertTrue(image_is_authorized(image, ["maintenance"]))
        self.assertFalse(image_is_authorized(image, []))
        self.assertFalse(image_is_authorized(image, ["direction"]))
        self.assertFalse(image_is_authorized(ROOT / "ailleurs" / "x.png", ["maintenance"]))


class CitationTests(unittest.TestCase):
    def test_citation_names_document_page_and_element(self):
        meta = {**DOC_A.metadata(), "page": 9, "element_id": "table_9_0"}
        self.assertEqual(citation_label(meta), "manuel_a p.9 table_9_0")
        context = format_context([{"metadata": meta, "text": "| ADH 140 | 3.0 kW |"}])
        self.assertTrue(context.startswith("[Source 1 | manuel_a p.9 table_9_0]"))


class UserGroupTests(unittest.TestCase):
    def test_demo_users_groups(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = MaintenanceStore(Path(temp_dir) / "groups.db")
            self.assertEqual(store.get_user_groups("tech-demo"), ["lecture", "maintenance"])
            self.assertEqual(store.get_user_groups("readonly-demo"), ["lecture"])
            self.assertEqual(store.get_user_groups("no-access-demo"), [])
            self.assertEqual(store.get_user_groups("inconnu"), [])

    def test_agent_refuses_without_groups_before_any_llm_call(self):
        from maintidoc import agent

        with mock.patch.object(agent, "build_agent") as build:
            result = agent.answer("Puissance de la pompe ADH 140 ?", groups=[])
        build.assert_not_called()
        self.assertIn("Accès refusé", result["answer"])
        self.assertEqual(result["tool_results"], [])

    def test_mcp_search_uses_server_side_groups(self):
        from maintidoc.mcp_client import MaintenanceMCPClient

        with tempfile.TemporaryDirectory() as temp_dir:
            previous = os.environ.get("MAINTIDOC_MAINTENANCE_DB")
            os.environ["MAINTIDOC_MAINTENANCE_DB"] = str(Path(temp_dir) / "mcp.db")
            try:
                client = MaintenanceMCPClient("no-access-demo")
                result = client.search_multimodal_documentation(
                    query="puissance ADH 140", content_type="table"
                )
                self.assertIn("aucun document autorisé", result)
            finally:
                if previous is None:
                    os.environ.pop("MAINTIDOC_MAINTENANCE_DB", None)
                else:
                    os.environ["MAINTIDOC_MAINTENANCE_DB"] = previous


if __name__ == "__main__":
    unittest.main()
