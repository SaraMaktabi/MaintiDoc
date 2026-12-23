"""Audit des dépendances verrouillées (uv.lock) avec pip-audit.

Règle : échec si une vulnérabilité connue a un correctif publié (il faut mettre à
jour) ; simple avertissement si aucun correctif n'existe encore (rien à faire, à
surveiller). Utilisé par la CI ; en local :

    uv run python scripts/audit_deps.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        requirements = Path(tmp) / "requirements.txt"
        report = Path(tmp) / "audit.json"
        subprocess.run(
            ["uv", "export", "--frozen", "--no-dev", "--no-hashes", "--no-emit-project",
             "--format", "requirements-txt", "-o", str(requirements)],
            cwd=ROOT, check=True, capture_output=True,
        )
        subprocess.run(
            ["uvx", "pip-audit", "--disable-pip", "--no-deps", "-r", str(requirements),
             "-f", "json", "-o", str(report)],
            cwd=ROOT, capture_output=True,
        )
        if not report.exists():
            print("pip-audit n'a produit aucun rapport.", file=sys.stderr)
            return 2
        data = json.loads(report.read_text(encoding="utf-8"))

    fixable, unfixed = [], []
    for dep in data.get("dependencies", []):
        for vuln in dep.get("vulns") or []:
            line = f"{dep['name']} {dep['version']} : {vuln['id']}"
            if vuln.get("fix_versions"):
                fixable.append(f"{line} → corrigé en {', '.join(vuln['fix_versions'])}")
            else:
                unfixed.append(line)

    for line in unfixed:
        print(f"::warning::sans correctif publié : {line}")
    for line in fixable:
        print(f"::error::à mettre à jour : {line}")
    print(f"{len(fixable)} vulnérabilité(s) corrigeable(s), {len(unfixed)} sans correctif publié.")
    return 1 if fixable else 0


if __name__ == "__main__":
    sys.exit(main())
