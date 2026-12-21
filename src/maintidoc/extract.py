# src/maintidoc/extract.py
"""Extraction du texte, des tableaux et des images des PDF du corpus (PyMuPDF + BLIP).

Format de `data/extracted.json` (format_version 2) :

    {"format_version": 2,
     "documents": [{"document_id", "version", "sha256", "path",
                    "pages": [{page, text}],
                    "tables": [{page, table_index, table_markdown}],
                    "images": [{page, image_index, image_path, description}]}]}

Les métadonnées d'accès (groupes, type d'équipement) ne sont pas copiées ici :
l'indexation les relit dans le manifeste, afin qu'un changement de droits ne
nécessite qu'une réindexation.
"""
import hashlib
import json
import shutil
from pathlib import Path

import pymupdf as fitz

from maintidoc.config import IMAGES_DIR, EXTRACTED, resolve_path, to_relative
from maintidoc.corpus import DocumentInfo, load_manifest

FORMAT_VERSION = 2


def extract_text_pages(pdf_path: str) -> list[dict]:
    """Retourne une liste de dicts {page, text} pour chaque page."""
    doc = fitz.open(pdf_path)
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text("text").strip()
        if text:
            pages.append({"page": i + 1, "text": text})
    doc.close()
    return pages


def extract_tables(pdf_path: str) -> list[dict]:
    """
    Extrait les tableaux avec PyMuPDF find_tables().
    Essaie plusieurs stratégies et garde la première qui détecte un tableau.
    """
    tables = []
    doc = fitz.open(pdf_path)

    for page_num, page in enumerate(doc, start=1):
        found_tables = []
        for strategy in ["lines", "lines_strict", "text"]:
            try:
                finder = page.find_tables(strategy=strategy)
                if finder.tables:
                    found_tables = finder.tables
                    break  # on garde la première stratégie qui trouve quelque chose
            except Exception as e:
                print(f"[warn] page {page_num} strategy={strategy}: {e}")
                continue

        for t_idx, table in enumerate(found_tables):
            try:
                md = table.to_markdown()
                if md and md.strip():
                    tables.append({
                        "page": page_num,
                        "table_index": t_idx,
                        "table_markdown": md,
                    })
            except Exception as e:
                print(f"[skip] table page {page_num} #{t_idx}: {e}")

    doc.close()
    return tables


def extract_images(pdf_path: str, output_dir: Path) -> list[dict]:
    """Sauvegarde chaque image en PNG et retourne {page, image_path}."""
    images = []
    doc = fitz.open(pdf_path)
    for page_num, page in enumerate(doc, start=1):
        for img_idx, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            try:
                pix = fitz.Pixmap(doc, xref)
                if pix.n - pix.alpha >= 4:  # CMYK → RGB
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                filename = output_dir / f"page{page_num}_img{img_idx}.png"
                pix.save(filename)
                images.append({
                    "page": page_num,
                    "image_index": img_idx,
                    "image_path": to_relative(filename),
                })
                pix = None
            except Exception as e:
                print(f"[skip] image page {page_num} #{img_idx}: {e}")
    doc.close()
    return images


def describe_image(image_meta: dict, page_text: str) -> str:
    """Légende BLIP + contexte textuel de la page, pour rendre l'image interrogeable."""
    from PIL import Image
    from transformers import BlipProcessor, BlipForConditionalGeneration

    if not hasattr(describe_image, "_model"):
        model_name = "Salesforce/blip-image-captioning-base"
        describe_image._processor = BlipProcessor.from_pretrained(model_name)
        describe_image._model = BlipForConditionalGeneration.from_pretrained(model_name)
    image = Image.open(resolve_path(image_meta["image_path"])).convert("RGB")
    inputs = describe_image._processor(images=image, return_tensors="pt")
    output = describe_image._model.generate(**inputs, max_new_tokens=60)
    caption = describe_image._processor.decode(output[0], skip_special_tokens=True).strip()
    snippet = page_text[:300].replace("\n", " ").strip()
    return (
        f"Description visuelle : {caption}. Image extraite de la page {image_meta['page']}. "
        f"Contexte textuel de la page : {snippet}"
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_extracted() -> dict:
    """Charge extracted.json (format 2) ; renvoie une structure vide sinon."""
    if not EXTRACTED.exists():
        return {"format_version": FORMAT_VERSION, "documents": []}
    with open(EXTRACTED, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"{EXTRACTED} utilise un ancien format ; relancez l'extraction avec force=True "
            "(`uv run python -m maintidoc.main extract --force`)."
        )
    return data


def extract_document(doc: DocumentInfo) -> dict:
    """Extrait un PDF du corpus : texte, tableaux, images décrites."""
    pdf_path = doc.pdf_path
    if not pdf_path.exists():
        raise FileNotFoundError(f"{doc.document_id} : PDF introuvable ({doc.path})")

    image_dir = IMAGES_DIR / doc.document_id
    if image_dir.exists():
        shutil.rmtree(image_dir)
    image_dir.mkdir(parents=True)

    print(f"→ [{doc.document_id}] extraction du texte…")
    pages = extract_text_pages(str(pdf_path))
    print(f"   {len(pages)} pages avec texte")
    tables = extract_tables(str(pdf_path))
    print(f"   {len(tables)} tableaux")
    images = extract_images(str(pdf_path), image_dir)
    print(f"   {len(images)} images dans {to_relative(image_dir)}")

    page_text_by_num = {p["page"]: p["text"] for p in pages}
    for img in images:
        try:
            img["description"] = describe_image(img, page_text_by_num.get(img["page"], ""))
        except Exception as e:
            print(f"[warn] description visuelle indisponible: {e}")
            img["description"] = (
                f"Image extraite de la page {img['page']}. "
                f"Contexte: {page_text_by_num.get(img['page'], '')[:300]}"
            )

    return {
        "document_id": doc.document_id,
        "version": doc.version,
        "sha256": file_sha256(pdf_path),
        "path": doc.path,
        "pages": pages,
        "tables": tables,
        "images": images,
    }


def run_extraction(force: bool = False) -> dict:
    """Extrait tous les documents du manifeste.

    Un document déjà extrait est réutilisé si son PDF (empreinte SHA-256) et sa
    version n'ont pas changé. Les documents retirés du manifeste sont supprimés.
    """
    manifest = load_manifest()
    if not manifest:
        raise ValueError("Le manifeste du corpus (config/corpus.yaml) ne contient aucun document.")

    previous = {} if force else {
        d["document_id"]: d for d in load_extracted().get("documents", [])
    }
    documents = []
    for doc in manifest:
        cached = previous.get(doc.document_id)
        if (
            cached
            and cached.get("version") == doc.version
            and doc.pdf_path.exists()
            and cached.get("sha256") == file_sha256(doc.pdf_path)
        ):
            print(f"→ [{doc.document_id}] inchangé, extraction réutilisée")
            documents.append(cached)
        else:
            documents.append(extract_document(doc))

    kept = {d["document_id"] for d in documents}
    for removed in set(previous) - kept:
        shutil.rmtree(IMAGES_DIR / removed, ignore_errors=True)
        print(f"→ [{removed}] retiré du manifeste, extraction supprimée")

    result = {"format_version": FORMAT_VERSION, "documents": documents}
    with open(EXTRACTED, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"→ Résumé écrit dans {EXTRACTED}")
    return result


def summarize(extracted: dict) -> dict:
    """Totaux pour l'affichage (CLI, Streamlit)."""
    docs = extracted.get("documents", [])
    return {
        "documents": len(docs),
        "pages": sum(len(d["pages"]) for d in docs),
        "tables": sum(len(d["tables"]) for d in docs),
        "images": sum(len(d["images"]) for d in docs),
    }


if __name__ == "__main__":
    run_extraction()
