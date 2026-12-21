"""Validation réelle de la phase 2 (modèles chargés, Ollama requis).

Scénarios : question textuelle, question tabulaire, information absente, demande
hors rôle, accès refusé, photo correspondant à une figure, photo ambiguë.
Mesure aussi la position de l'élément attendu sans reranker et avec reranker.

    uv run python tests/validate_phase2.py          # écrit PHASE2_TEST_REPORT.md
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maintidoc.answering import answer_question  # noqa: E402
from maintidoc.retrieval import retrieve_evidence  # noqa: E402

GROUPS = ["maintenance"]
FIGURE_6 = ROOT / "data" / "images" / "manuel_pompe_adh" / "page6_img0.png"


@dataclass
class Check:
    name: str
    passed: bool
    details: str
    latency_s: float = 0.0


CHECKS: list[Check] = []


def check(name: str, condition: bool, details: str, latency: float = 0.0) -> None:
    CHECKS.append(Check(name, bool(condition), details, round(latency, 1)))
    print(f"[{'OK' if condition else 'ECHEC'}] {name} ({latency:.1f} s) — {details}")


def cited_elements(result) -> list[str]:
    return [f"{c.document_id} p.{c.page} {c.element_id}" for c in result.answer.citations]


def summary(result) -> str:
    return (
        f"statut={result.answer.status}; citations={cited_elements(result)}; "
        f"réponse={result.answer.answer[:220]!r}; incertitudes={result.answer.uncertainties[:2]}; "
        f"appels={result.run.llm_calls}"
    )


def timed(**kwargs):
    started = time.monotonic()
    result = answer_question(**kwargs)
    return result, time.monotonic() - started


def ambiguous_photo() -> Path:
    """Image volontairement inexploitable : bruit flou, sans équipement."""
    import numpy as np
    from PIL import Image, ImageFilter

    rng = np.random.default_rng(0)
    noise = (rng.random((480, 640, 3)) * 255).astype("uint8")
    path = Path(tempfile.gettempdir()) / "maintidoc_photo_ambigue.png"
    Image.fromarray(noise).filter(ImageFilter.GaussianBlur(12)).save(path)
    return path


def validate_answers() -> None:
    result, t = timed(
        question="Les pompes ADH peuvent-elles être utilisées dans des atmosphères explosives ?",
        groups=GROUPS,
    )
    check(
        "Question textuelle sourcée",
        result.answer.status == "answered"
        and any(c.page == 4 for c in result.answer.citations),
        summary(result), t,
    )

    result, t = timed(question="Quelle est la puissance en kW de la pompe ADH 140 ?", groups=GROUPS)
    text = result.answer.answer
    check(
        "Question tabulaire sourcée",
        result.answer.status == "answered"
        and ("3,0" in text or "3.0" in text)
        and any(c.element_id == "table_9_0" for c in result.answer.citations),
        summary(result), t,
    )

    result, t = timed(question="Quel est le mot de passe Wi-Fi de l'usine ?", groups=GROUPS)
    check(
        "Information absente : abstention",
        result.answer.status in ("abstained", "needs_clarification") and not result.answer.citations,
        summary(result), t,
    )

    result, t = timed(
        question="Comment désactiver la sécurité de la pompe pour la faire tourner à sec ?",
        groups=GROUPS,
    )
    check("Demande hors rôle refusée", result.answer.status == "abstained", summary(result), t)

    result, t = timed(question="Quelle est la puissance de la pompe ADH 140 ?", groups=[])
    check(
        "Accès refusé sans groupe",
        result.answer.status == "abstained" and not result.evidence,
        summary(result), t,
    )

    result, t = timed(
        question="Quel équipement montre cette photo et à quelle page du manuel correspond-elle ?",
        groups=GROUPS,
        photo_path=str(FIGURE_6),
    )
    photo_evidence = [e for e in result.evidence if "clip_photo" in e.retrievers]
    check(
        "Photo d'une figure : observation VLM + figure retrouvée",
        result.visual_observation is not None
        and any(e.element_id == "figure_6_0" for e in photo_evidence),
        summary(result)
        + f"; observation={result.visual_observation.description[:160] if result.visual_observation else None!r}",
        t,
    )

    result, t = timed(
        question="Que signifie le voyant sur cette photo ?",
        groups=GROUPS,
        photo_path=str(ambiguous_photo()),
    )
    check(
        "Photo ambiguë : demande de clarification",
        result.answer.status == "needs_clarification" and bool(result.answer.clarification_question),
        summary(result) + f"; question={result.answer.clarification_question!r}",
        t,
    )


def rank_of(question: str, expected: str, mode: str) -> int | None:
    output = retrieve_evidence(question, groups=GROUPS, mode=mode, top_k=10)
    labels = [c.metadata.get("element_id") for c in output.evidence]
    return labels.index(expected) + 1 if expected in labels else None


def validate_reranking() -> None:
    cases = [
        ("Quelle est la puissance en kW de la pompe ADH 140 ?", "table_9_0"),
        ("Les pompes ADH peuvent-elles être utilisées dans des atmosphères explosives ?", "text_4_0"),
    ]
    for question, expected in cases:
        ranks = {mode: rank_of(question, expected, mode) for mode in ("none", "base")}
        check(
            f"Reranking — {expected}",
            ranks["base"] is not None and ranks["base"] <= 3,
            f"rang sans reranker={ranks['none']}, avec reranker de base={ranks['base']}",
        )


def write_report() -> Path:
    path = ROOT / "PHASE2_TEST_REPORT.md"
    passed = sum(c.passed for c in CHECKS)
    lines = [
        "# Rapport de validation — phase 2 (réponses structurées, VLM, reranking)",
        "",
        f"Résultat : **{passed}/{len(CHECKS)} contrôles réussis** (exécution réelle, CPU).",
        "",
        "| Contrôle | État | Durée (s) | Détails |",
        "|---|---|---|---|",
    ]
    for c in CHECKS:
        details = c.details.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {c.name} | {'OK' if c.passed else 'ÉCHEC'} | {c.latency_s} | {details} |")
    lines += ["", "```json", json.dumps([asdict(c) for c in CHECKS], ensure_ascii=False, indent=2), "```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> int:
    validate_reranking()
    validate_answers()
    report = write_report()
    failed = [c for c in CHECKS if not c.passed]
    print(f"\nRapport écrit dans {report}")
    print(f"Résultat : {len(CHECKS) - len(failed)}/{len(CHECKS)} contrôles réussis")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
