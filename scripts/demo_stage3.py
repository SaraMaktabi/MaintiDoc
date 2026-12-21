"""Démonstration CLI de l'étape 3 avec approbation ou refus explicite."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="tech-demo")
    parser.add_argument("--equipment", default="PUMP-ADH-140-02")
    parser.add_argument(
        "--question",
        default=(
            "La pompe présente du bruit et des vibrations anormales. D'après le tableau "
            "de dépannage, quelles sont les causes possibles ? Consulte les dernières "
            "interventions et prépare un ticket si nécessaire."
        ),
    )
    decision = parser.add_mutually_exclusive_group(required=True)
    decision.add_argument("--approve", action="store_true")
    decision.add_argument("--reject", action="store_true")
    parser.add_argument(
        "--db",
        default=str(ROOT / "data" / "maintenance_demo.db"),
        help="Base SQLite utilisée par le serveur MCP de démonstration.",
    )
    args = parser.parse_args()

    os.environ["MAINTIDOC_MAINTENANCE_DB"] = args.db

    from maintidoc.workflow.service import MaintenanceWorkflow

    workflow = MaintenanceWorkflow()
    first = workflow.start(
        user_id=args.user,
        equipment_id=args.equipment,
        question=args.question,
    )
    state = first["state"]
    print("\n=== Diagnostic documentaire ===")
    print(state.get("diagnosis", ""))
    print("\n=== Historique MCP ===")
    for event in state.get("equipment_history", []):
        print(f"- {event['event_date']} | {event['action']} | {event['description']}")
    print("\n=== Tickets ouverts ===")
    print(state.get("open_tickets", []))

    if first["status"] != "awaiting_approval":
        print("\n=== Fin ===")
        print(state.get("final_answer", "Aucun brouillon généré."))
        return 0

    request = first["approval_request"]
    print("\n=== Brouillon — aucun ticket créé ===")
    print(request["draft"]["title"])
    print(request["draft"]["description"])
    print(f"Empreinte: {request['draft_hash']}")

    action = "approve" if args.approve else "reject"
    final = workflow.resume(
        thread_id=first["thread_id"],
        action=action,
        user_id=args.user,
        draft_hash=request["draft_hash"],
    )
    print("\n=== Résultat après décision humaine ===")
    print(final["state"].get("final_answer", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
