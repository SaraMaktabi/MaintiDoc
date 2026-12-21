"""Chargement des prompts versionnés (dossier `prompts/`, suivi dans Git).

Chaque fichier `<id>_v<version>.yaml` contient au minimum `id`, `version` et
`system`, et éventuellement `user` (gabarit) ou d'autres champs. Les gabarits
utilisent `{nom}` ; seules les clés fournies sont remplacées, ce qui laisse
intactes les autres accolades.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import yaml

from maintidoc.config import PROMPTS_DIR


@dataclass(frozen=True)
class Prompt:
    id: str
    version: int
    system: str = ""
    user: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def ref(self) -> str:
        """Identifiant versionné, enregistré avec chaque exécution (ex. answer_v1)."""
        return f"{self.id}_v{self.version}"

    def render_system(self, **values: Any) -> str:
        return render(self.system, **values)

    def render_user(self, **values: Any) -> str:
        return render(self.user, **values)


def render(template: str, **values: Any) -> str:
    """Remplace `{clé}` pour les seules clés fournies."""
    def replace(match: re.Match) -> str:
        key = match.group(1)
        return str(values[key]) if key in values else match.group(0)

    return re.sub(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}", replace, template)


def _latest_version(prompt_id: str) -> int:
    versions = [
        int(m.group(1))
        for path in PROMPTS_DIR.glob(f"{prompt_id}_v*.yaml")
        if (m := re.fullmatch(rf"{re.escape(prompt_id)}_v(\d+)\.yaml", path.name))
    ]
    if not versions:
        raise FileNotFoundError(f"Aucun prompt '{prompt_id}' dans {PROMPTS_DIR}")
    return max(versions)


@lru_cache(maxsize=None)
def load_prompt(prompt_id: str, version: int | None = None) -> Prompt:
    """Charge un prompt ; sans version, la plus récente."""
    version = version or _latest_version(prompt_id)
    path = PROMPTS_DIR / f"{prompt_id}_v{version}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if data.get("id") != prompt_id or int(data.get("version", 0)) != version:
        raise ValueError(f"{path.name} : id/version incohérents avec le nom du fichier")
    known = {"id", "version", "system", "user"}
    return Prompt(
        id=prompt_id,
        version=version,
        system=data.get("system", "") or "",
        user=data.get("user", "") or "",
        extra={k: v for k, v in data.items() if k not in known},
    )
