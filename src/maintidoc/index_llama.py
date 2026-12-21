# src/maintidoc/index_llama.py
"""
Indexation via LlamaIndex.

- Texte, tableaux et descriptions d'images -> nœuds LlamaIndex -> ChromaVectorStore
  (embeddings BGE-M3).
- Images -> embeddings CLIP (collection dédiée).

Chaque élément porte : document_id, document_title, document_version, page,
element_id (text_9_0, table_9_0, figure_6_0), equipment_type, access_groups
(+ un booléen access__<groupe> par groupe, filtrable dans la requête).
Les métadonnées viennent du manifeste config/corpus.yaml.
"""
from __future__ import annotations

from typing import Any

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document, NodeRelationship, RelatedNodeInfo, TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore

from maintidoc import vector_store
from maintidoc.config import COLLECTION_IMAGES, COLLECTION_TEXT, resolve_path
from maintidoc.corpus import DocumentInfo, load_manifest
from maintidoc.extract import load_extracted

# Anciennes collections (avant BGE-M3 / métadonnées par document), supprimées à la réindexation.
LEGACY_COLLECTIONS = ("maintidoc_text", "maintidoc_images")


class SharedSentenceTransformerEmbedding(BaseEmbedding):
    """Adaptateur LlamaIndex vers le modèle partagé de vector_store.

    Garantit que l'indexation et la recherche utilisent exactement les mêmes
    embeddings (même modèle, même normalisation).
    """

    def _get_query_embedding(self, query: str) -> list[float]:
        return vector_store.embed_query(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return vector_store.embed_texts([text])[0]

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return vector_store.embed_texts(texts)


def _split(text: str, metadata: dict[str, Any], splitter: SentenceSplitter) -> list[TextNode]:
    """Découpe un texte ; les métadonnées sont exclues de l'embedding et du calcul de taille."""
    keys = list(metadata)
    document = Document(
        text=text,
        metadata=metadata,
        excluded_embed_metadata_keys=keys,
        excluded_llm_metadata_keys=keys,
    )
    nodes = splitter.get_nodes_from_documents([document])
    for node in nodes:
        # La source du nœud est le document du corpus : LlamaIndex recopie son id
        # dans les champs document_id / ref_doc_id de Chroma.
        node.relationships = {
            NodeRelationship.SOURCE: RelatedNodeInfo(node_id=metadata["document_id"])
        }
    return nodes


def _assign(node: TextNode, document_id: str, element_id: str, chunk_index: int, node_id: str) -> TextNode:
    node.id_ = f"{document_id}:{node_id}"
    node.metadata["element_id"] = element_id
    node.metadata["chunk_index"] = chunk_index
    keys = list(node.metadata)
    node.excluded_embed_metadata_keys = keys
    node.excluded_llm_metadata_keys = keys
    return node


def build_nodes(extracted: dict, manifest: list[DocumentInfo]) -> list[TextNode]:
    """Convertit les documents extraits en nœuds LlamaIndex avec leurs métadonnées.

    element_id :
      text_<page>_<k>        k-ième passage de la page
      table_<page>_<i>       i-ème tableau de la page (morceaux : id du nœud suffixé #c<k>)
      figure_<page>_<i>      description de la i-ème image de la page
    """
    by_id = {doc.document_id: doc for doc in manifest}
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    nodes: list[TextNode] = []

    for extracted_doc in extracted["documents"]:
        doc = by_id.get(extracted_doc["document_id"])
        if doc is None:
            print(f"[skip] {extracted_doc['document_id']} absent du manifeste")
            continue
        base = doc.metadata()
        doc_id = doc.document_id

        for p in extracted_doc["pages"]:
            meta = {**base, "content_type": "text", "page": p["page"]}
            for k, node in enumerate(_split(p["text"], meta, splitter)):
                element_id = f"text_{p['page']}_{k}"
                nodes.append(_assign(node, doc_id, element_id, k, element_id))

        elements = [
            (
                f"table_{t['page']}_{t['table_index']}",
                t["table_markdown"],
                {**base, "content_type": "table", "page": t["page"]},
            )
            for t in extracted_doc["tables"]
        ] + [
            (
                f"figure_{img['page']}_{img['image_index']}",
                img["description"],
                {
                    **base,
                    "content_type": "image_description",
                    "page": img["page"],
                    "image_path": img["image_path"],
                },
            )
            for img in extracted_doc["images"]
        ]
        for element_id, text, meta in elements:
            chunks = _split(text, meta, splitter)
            for k, node in enumerate(chunks):
                node_id = f"{element_id}#c{k}" if len(chunks) > 1 else element_id
                nodes.append(_assign(node, doc_id, element_id, k, node_id))
    return nodes


def compute_index_version(extracted: dict, manifest: list[DocumentInfo]) -> str:
    """Empreinte courte : modèles + documents (id, version, contenu) + date d'indexation."""
    import hashlib
    from datetime import datetime, timezone

    from maintidoc.config import CLIP_IMAGE_MODEL, EMBED_MODEL_TEXT

    by_id = {d.document_id: d for d in manifest}
    parts = [EMBED_MODEL_TEXT, CLIP_IMAGE_MODEL] + sorted(
        f"{d['document_id']}:{d['version']}:{d['sha256']}:"
        f"{','.join(by_id[d['document_id']].access_groups) if d['document_id'] in by_id else ''}"
        for d in extracted["documents"]
    )
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:10]
    return f"{datetime.now(timezone.utc):%Y%m%d}-{digest}"


def build_text_index(
    extracted: dict, manifest: list[DocumentInfo], version: str = "inconnue"
) -> VectorStoreIndex:
    nodes = build_nodes(extracted, manifest)
    print(f"→ {len(nodes)} nœuds LlamaIndex préparés")
    collection = vector_store.reset_collection(
        COLLECTION_TEXT, {"index_version": version}
    )
    storage_context = StorageContext.from_defaults(
        vector_store=ChromaVectorStore(chroma_collection=collection)
    )
    index = VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=SharedSentenceTransformerEmbedding(),
        show_progress=True,
    )
    print(f"→ Collection '{COLLECTION_TEXT}' : {collection.count()} vecteurs")
    return index


def build_images_collection(
    extracted: dict, manifest: list[DocumentInfo], version: str = "inconnue"
) -> None:
    """Encode les images avec CLIP (hors LlamaIndex)."""
    from PIL import Image

    by_id = {doc.document_id: doc for doc in manifest}
    collection = vector_store.reset_collection(COLLECTION_IMAGES, {"index_version": version})
    ids, embeddings, metadatas = [], [], []
    for extracted_doc in extracted["documents"]:
        doc = by_id.get(extracted_doc["document_id"])
        if doc is None:
            continue
        for img in extracted_doc["images"]:
            path = resolve_path(img["image_path"])
            if not path.exists():
                print(f"[skip] image absente : {img['image_path']}")
                continue
            element_id = f"figure_{img['page']}_{img['image_index']}"
            ids.append(f"{doc.document_id}:{element_id}")
            embeddings.append(vector_store.embed_image(Image.open(path).convert("RGB")))
            metadatas.append({
                **doc.metadata(),
                "content_type": "image",
                "page": img["page"],
                "element_id": element_id,
                "image_path": img["image_path"],
                "description": img.get("description", ""),
            })
    if ids:
        collection.add(ids=ids, embeddings=embeddings, metadatas=metadatas)
    print(f"→ Collection '{COLLECTION_IMAGES}' : {collection.count()} images")


def build_all() -> None:
    extracted = load_extracted()
    manifest = load_manifest()
    if not extracted["documents"]:
        raise ValueError("Aucun document extrait : lancez d'abord l'extraction.")
    for name in LEGACY_COLLECTIONS:
        try:
            vector_store.client().delete_collection(name)
            print(f"→ Ancienne collection '{name}' supprimée")
        except Exception:
            pass
    version = compute_index_version(extracted, manifest)
    print(f"→ Version d'index : {version}")
    print("→ Construction de l'index texte via LlamaIndex…")
    build_text_index(extracted, manifest, version)
    print("→ Construction de la collection images via CLIP…")
    build_images_collection(extracted, manifest, version)
    print("\n✓ Indexation LlamaIndex terminée.")


if __name__ == "__main__":
    build_all()
