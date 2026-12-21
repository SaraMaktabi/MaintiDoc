"""Service de garantie simulé utilisé par l'agent vérificateur."""

from __future__ import annotations

from datetime import date


WARRANTIES = {
    "PUMP-ADH-140-02": {
        "contract_id": "WAR-ADH-140-2025",
        "start_date": "2025-01-15",
        "end_date": "2027-01-14",
        "coverage": "Pièces et main-d'œuvre, hors mauvaise utilisation",
    },
    "PUMP-ADH-120-01": {
        "contract_id": "WAR-ADH-120-2024",
        "start_date": "2024-03-01",
        "end_date": "2026-02-28",
        "coverage": "Pièces mécaniques uniquement",
    },
}


def check_warranty(equipment_id: str, *, today: date | None = None) -> dict:
    """Retourne un état de garantie déterministe pour l'équipement."""
    today = today or date.today()
    contract = WARRANTIES.get(equipment_id)
    if not contract:
        return {
            "equipment_id": equipment_id,
            "status": "UNKNOWN",
            "covered": False,
            "reason": "Aucun contrat de garantie trouvé.",
        }
    end_date = date.fromisoformat(contract["end_date"])
    covered = today <= end_date
    return {
        "equipment_id": equipment_id,
        **contract,
        "status": "ACTIVE" if covered else "EXPIRED",
        "covered": covered,
        "checked_at": today.isoformat(),
    }
