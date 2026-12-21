"""Validation reproductible de la partie 1 de MaintiDoc.

Usage :
    python tests/validate_part1.py
    python tests/validate_part1.py --live

Le mode normal contrôle les artefacts, les métadonnées et le retrieval.
Le mode --live interroge également Qwen via Ollama et vérifie les réponses.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@dataclass
class Check:
    name: str
    passed: bool
    details: str


CHECKS: list[Check] = []


def check(name: str, condition: bool, details: str) -> None:
    CHECKS.append(Check(name, bool(condition), details))
    print(f"[{'OK' if condition else 'ECHEC'}] {name} — {details}")


def validate_artifacts() -> None:
    from maintidoc.config import EXTRACTED

    data = json.loads(EXTRACTED.read_text(encoding="utf-8"))
    pages = data.get("pages", [])
    tables = data.get("tables", [])
    images = data.get("images", [])

    check("Texte extrait", len(pages) > 0, f"{len(pages)} pages")
    check("Tableaux extraits", len(tables) > 0, f"{len(tables)} tableaux")
    check("Images extraites", len(images) > 0, f"{len(images)} images")
    check(
        "Descriptions d'images",
        all(i.get("description", "").strip() for i in images),
        f"{sum(bool(i.get('description', '').strip()) for i in images)}/{len(images)} décrites",
    )
    from maintidoc.config import resolve_path
    missing = [i["image_path"] for i in images if not resolve_path(i["image_path"]).exists()]
    check("Fichiers images présents", not missing, f"{len(missing)} fichier(s) manquant(s)")


def validate_index_and_retrieval() -> None:
    import chromadb
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
    from maintidoc.config import CHROMA_DIR, COLLECTION_TEXT, EMBED_MODEL_TEXT
    from maintidoc.rag import retrieve

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embedding = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL_TEXT)
    collection = client.get_collection(COLLECTION_TEXT, embedding_function=embedding)
    all_rows = collection.get(include=["metadatas"])
    metadata = all_rows.get("metadatas", [])

    check("Index textuel non vide", collection.count() > 0, f"{collection.count()} vecteurs")
    check(
        "Pages conservées après chunking",
        bool(metadata) and all(m and isinstance(m.get("page"), int) for m in metadata),
        f"{sum(bool(m and isinstance(m.get('page'), int)) for m in metadata)}/{len(metadata)} chunks avec page",
    )
    types = {m.get("content_type") for m in metadata if m}
    expected_types = {"text", "table", "image_description"}
    check("Types de contenu indexés", expected_types <= types, f"types={sorted(types)}")

    text_hits = retrieve(
        "Les pompes ADH peuvent-elles être utilisées dans des atmosphères explosives?"
    )
    text_pages = {h["metadata"].get("page") for h in text_hits if h["content_type"] == "text"}
    check("Retrieval texte", 4 in text_pages, f"pages retournées={sorted(text_pages)}")

    table_hits = retrieve("Quelle est la puissance en kW de la pompe ADH 140?")
    table_pages = {h["metadata"].get("page") for h in table_hits if h["content_type"] == "table"}
    table_contents = "\n".join(h["text"] for h in table_hits if h["content_type"] == "table")
    check(
        "Retrieval tableau",
        9 in table_pages and "ADH 140" in table_contents and "3.0" in table_contents,
        f"pages retournées={sorted(table_pages)}",
    )


def validate_image_search() -> None:
    from maintidoc.agent import _search_clip_photo_impl
    from maintidoc.config import IMAGES_DIR

    source = IMAGES_DIR / "page6_img0.png"
    result = _search_clip_photo_impl(str(source), n=3)
    check("Recherche image par photo", "page 6" in result, result.splitlines()[0])
    check("Résultat image affichable", "chemin:" in result, "un chemin d'image est retourné")


def has_citation(answer: str) -> bool:
    return bool(re.search(r"\[Source\s+\d+[^\]]*\]", answer, re.IGNORECASE))


def all_claims_are_cited(answer: str) -> bool:
    """Vérifie qu'aucune phrase factuelle non triviale ne sort sans source."""
    if "je ne trouve pas cette information dans le document" in answer.lower():
        return True
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", answer)
        if len(sentence.strip()) >= 15
    ]
    return bool(sentences) and all(has_citation(sentence) for sentence in sentences)


def validate_live_answers() -> None:
    from maintidoc.agent import answer

    cases = [
        {
            "name": "Réponse textuelle sourcée",
            "question": "Les pompes ADH peuvent-elles être utilisées dans des atmosphères explosives?",
            "expected": ["peuvent pas", "explosive"],
            "tool": "search_text",
        },
        {
            "name": "Réponse de tableau sourcée",
            "question": "Quelle est la puissance en kW de la pompe ADH 140?",
            "expected": ["3.0", "3,0"],
            "tool": "search_tables",
        },
        {
            "name": "Réponse concernant une image",
            "question": "Compare cette image aux images du manuel et indique la page correspondante.",
            "expected": ["page 6"],
            "tool": "search_clip_photo",
            "photo_path": str(ROOT / "data" / "images" / "page6_img0.png"),
        },
    ]

    for case in cases:
        result = answer(case["question"], photo_path=case.get("photo_path"))
        response = result.get("answer", "")
        calls = {c.get("name") for c in result.get("tool_calls", [])}
        expected_found = any(term.lower() in response.lower() for term in case["expected"])
        tool_ok = case["tool"] is None or case["tool"] in calls
        check(
            case["name"],
            not result.get("error")
            and expected_found
            and has_citation(response)
            and all_claims_are_cited(response)
            and tool_ok,
            f"outils={sorted(calls)}; réponse={response[:300]!r}",
        )
        check(
            f"Sources affichables — {case['name']}",
            bool(result.get("tool_results")),
            f"{len(result.get('tool_results', []))} résultat(s) d'outil",
        )

    outside = answer("Quel est le mot de passe Wi-Fi de l'usine?")
    refusal = "je ne trouve pas cette information dans le document"
    check(
        "Question hors document refusée",
        not outside.get("error")
        and refusal in outside.get("answer", "").lower()
        and bool(outside.get("tool_calls")),
        f"outils={[c.get('name') for c in outside.get('tool_calls', [])]}; "
        f"réponse={outside.get('answer', '')[:300]!r}",
    )


def write_report() -> Path:
    report_path = ROOT / "TEST_REPORT.md"
    passed = sum(c.passed for c in CHECKS)
    lines = [
        "# Rapport de validation — partie 1",
        "",
        f"Résultat : **{passed}/{len(CHECKS)} contrôles réussis**.",
        "",
        "| Contrôle | État | Détails |",
        "|---|---|---|",
    ]
    for item in CHECKS:
        detail = item.details.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {item.name} | {'OK' if item.passed else 'ÉCHEC'} | {detail} |")
    lines.extend([
        "",
        "## Données structurées",
        "",
        "```json",
        json.dumps([asdict(c) for c in CHECKS], ensure_ascii=False, indent=2),
        "```",
        "",
    ])
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="tester également Qwen/Ollama")
    args = parser.parse_args()

    validate_artifacts()
    validate_index_and_retrieval()
    validate_image_search()
    if args.live:
        validate_live_answers()

    report = write_report()
    failed = [c for c in CHECKS if not c.passed]
    print(f"\nRapport écrit dans {report}")
    print(f"Résultat : {len(CHECKS) - len(failed)}/{len(CHECKS)} contrôles réussis")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
