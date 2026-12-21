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


GROUPS = ["maintenance"]
REQUIRED_METADATA = (
    "document_id", "document_title", "document_version", "page",
    "element_id", "equipment_type", "access_groups",
)


def validate_artifacts() -> None:
    from maintidoc.config import resolve_path
    from maintidoc.corpus import load_manifest
    from maintidoc.extract import load_extracted

    manifest = load_manifest()
    docs = load_extracted().get("documents", [])
    check(
        "Documents extraits = manifeste",
        {d.document_id for d in manifest} == {d["document_id"] for d in docs},
        f"{len(docs)} document(s) extrait(s), {len(manifest)} au manifeste",
    )
    pages = [p for d in docs for p in d["pages"]]
    tables = [t for d in docs for t in d["tables"]]
    images = [i for d in docs for i in d["images"]]

    check("Texte extrait", len(pages) > 0, f"{len(pages)} pages")
    check("Tableaux extraits", len(tables) > 0, f"{len(tables)} tableaux")
    check("Images extraites", len(images) > 0, f"{len(images)} images")
    check(
        "Descriptions d'images",
        all(i.get("description", "").strip() for i in images),
        f"{sum(bool(i.get('description', '').strip()) for i in images)}/{len(images)} décrites",
    )
    missing = [i["image_path"] for i in images if not resolve_path(i["image_path"]).exists()]
    check("Fichiers images présents", not missing, f"{len(missing)} fichier(s) manquant(s)")


def validate_index_and_retrieval() -> None:
    from maintidoc import vector_store
    from maintidoc.rag import citation_label, retrieve

    collection = vector_store.text_collection()
    metadata = collection.get(include=["metadatas"]).get("metadatas", [])

    check("Index textuel non vide", collection.count() > 0, f"{collection.count()} vecteurs")
    complete = [
        m for m in metadata
        if m and all(m.get(k) not in (None, "", "None") for k in REQUIRED_METADATA)
    ]
    check(
        "Métadonnées complètes (document, version, page, élément, équipement, groupes)",
        bool(metadata) and len(complete) == len(metadata),
        f"{len(complete)}/{len(metadata)} éléments complets",
    )
    types = {m.get("content_type") for m in metadata if m}
    expected_types = {"text", "table", "image_description"}
    check("Types de contenu indexés", expected_types <= types, f"types={sorted(types)}")

    text_hits = retrieve(
        "Les pompes ADH peuvent-elles être utilisées dans des atmosphères explosives?",
        groups=GROUPS,
    )
    text_pages = {h["metadata"].get("page") for h in text_hits if h["content_type"] == "text"}
    check("Retrieval texte", 4 in text_pages, f"pages retournées={sorted(text_pages)}")

    table_hits = retrieve("Quelle est la puissance en kW de la pompe ADH 140?", groups=GROUPS)
    tables = [h for h in table_hits if h["content_type"] == "table"]
    table_contents = "\n".join(h["text"] for h in tables)
    check(
        "Retrieval tableau",
        bool(tables) and tables[0]["metadata"].get("page") == 9
        and "ADH 140" in table_contents and "3.0" in table_contents,
        f"citations={[citation_label(h['metadata']) for h in tables]}",
    )

    denied = retrieve("Quelle est la puissance en kW de la pompe ADH 140?", groups=[])
    check("Accès refusé sans groupe", denied == [], f"{len(denied)} élément(s) retourné(s)")
    unknown = retrieve("Quelle est la puissance en kW de la pompe ADH 140?", groups=["finance"])
    check("Accès refusé à un groupe non autorisé", unknown == [], f"{len(unknown)} élément(s)")


def validate_image_search() -> None:
    from maintidoc.agent import _search_clip_impl, _search_clip_photo_impl
    from maintidoc.config import IMAGES_DIR

    source = IMAGES_DIR / "manuel_pompe_adh" / "page6_img0.png"
    result = _search_clip_photo_impl(str(source), n=3, groups=GROUPS)
    first = result.splitlines()[0]
    check(
        "Recherche image par photo",
        "manuel_pompe_adh p.6 figure_6_0" in first,
        first,
    )
    check("Résultat image affichable", "chemin:" in result, "un chemin d'image est retourné")
    text_result = _search_clip_impl("vue en coupe de la pompe", n=3, groups=GROUPS)
    check(
        "Recherche CLIP multilingue (requête en français)",
        text_result.startswith("[Source 1 | manuel_pompe_adh"),
        text_result.splitlines()[0],
    )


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
            "expected": ["page 6", "p.6"],
            "tool": "search_clip_photo",
            "photo_path": str(ROOT / "data" / "images" / "manuel_pompe_adh" / "page6_img0.png"),
        },
    ]

    for case in cases:
        result = answer(case["question"], photo_path=case.get("photo_path"), groups=GROUPS)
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

    outside = answer("Quel est le mot de passe Wi-Fi de l'usine?", groups=GROUPS)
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
