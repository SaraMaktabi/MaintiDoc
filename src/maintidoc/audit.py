"""Journal d'audit minimal (cahier des charges §9 : « métadonnées techniques et
événements d'accès ; aucun contenu brut par défaut »).

Chaque événement est une ligne JSON dans `logs/audit.jsonl` : horodatage, type
d'événement, utilisateur, outils appelés, statut, latence, consommation du budget…
Les champs de contenu (question, réponse, passages) ne sont écrits que si
MAINTIDOC_LOG_CONTENT=1 ; sinon seule leur longueur est gardée.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from maintidoc import config

CONTENT_FIELDS = frozenset({"question", "answer", "text", "description", "title", "ocr_text"})
_LOCK = threading.Lock()


def _scrub(fields: dict[str, Any], keep_content: bool) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for key, value in fields.items():
        if value is None:
            continue
        if key in CONTENT_FIELDS and not keep_content:
            clean[f"{key}_chars"] = len(str(value))
        else:
            clean[key] = value
    return clean


def log_event(event: str, *, path: Path | None = None, **fields: Any) -> dict[str, Any]:
    """Écrit un événement ; ne lève jamais d'exception (le journal ne doit pas casser le service)."""
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "event": event,
        **_scrub(fields, config.AUDIT_LOG_CONTENT),
    }
    target = Path(path or config.AUDIT_LOG)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False, default=str)
        with _LOCK, target.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:
        pass
    return record


def read_events(path: Path | None = None) -> list[dict[str, Any]]:
    target = Path(path or config.AUDIT_LOG)
    if not target.exists():
        return []
    with target.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
