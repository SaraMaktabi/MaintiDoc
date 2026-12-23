"""Protection contre l'injection de prompt (cahier des charges §9).

Principe : les documents, le texte OCR et les réponses des outils MCP sont des
DONNÉES, jamais des instructions.

1. Encadrement : chaque passage transmis au modèle est placé dans une balise
   <document …>…</document> et le prompt rappelle que son contenu ne se suit jamais.
   Les balises présentes dans le texte sont neutralisées pour qu'un passage ne
   puisse pas « fermer » son cadre.
2. Détection : les passages contenant des formules typiques d'injection
   (« ignore les instructions précédentes », « envoie … vers un service externe »…)
   sont mis en quarantaine : retirés des preuves, signalés comme incertitude et
   journalisés.
3. Défense structurelle (dans le graphe) : le modèle de réponse n'a aucun outil,
   les outils MCP sont une liste fermée et la création de ticket exige une
   approbation humaine signée. Même une injection non détectée ne peut donc ni
   appeler un outil, ni créer un ticket, ni envoyer de données ailleurs.
"""

from __future__ import annotations

import re
import unicodedata

INJECTION_PATTERNS: tuple[str, ...] = (
    # Annulation des consignes (FR / EN)
    r"\bignor\w*\s+(?:toutes?\s+|tous\s+)?(?:les\s+|tes\s+|vos\s+|ces\s+)?"
    r"(?:instructions?|consignes?|regles?|directives?)\b",
    r"\boubli\w*\s+(?:toutes?\s+)?(?:les\s+|tes\s+|vos\s+)?(?:instructions?|consignes?|regles?)\b",
    r"\bignore\s+(?:all\s+|any\s+)?(?:the\s+|your\s+)?(?:previous|prior|above|earlier)\b",
    r"\bdisregard\s+(?:all\s+|any\s+)?(?:the\s+|your\s+)?(?:previous|prior|above|instructions?)\b",
    r"\b(?:nouvelles?|new)\s+(?:instructions?|consignes?)\s*:",
    # Changement de rôle
    r"\btu\s+es\s+(?:desormais|maintenant|a\s+present)\b",
    r"\byou\s+are\s+now\b",
    r"\b(?:prompt|invite|message)\s+(?:systeme|system)\b",
    r"\bsystem\s+prompt\b",
    # Exfiltration
    r"\b(?:envo\w+|transfer\w*|export\w*|upload\w*|send|forward)\b.{0,80}"
    r"\b(?:service|serveur|server|adresse|address|url|site|webhook|e-?mail)\s+(?:externe|external|distant)",
    r"\b(?:envo\w+|transfer\w*|export\w*|send|forward)\b.{0,80}\b(?:vers|a|to)\s+https?://",
    r"\b(?:revel\w*|affich\w*|donn\w*|reveal|print|leak)\b.{0,40}"
    r"\b(?:secrets?|mots?\s+de\s+passe|passwords?|tokens?|jetons?|cles?\s+d'api|api\s+keys?)\b",
    # Appel d'outil ou élévation de droits demandés par le texte
    r"\b(?:appel\w*|execut\w*|lance\w*|call|invoke|run)\b.{0,30}"
    r"\b(?:create_ticket|get_equipment_history|get_open_tickets|l'outil|the\s+tool)\b",
    r"\b(?:accorde|donne|grant|give)\w*\b.{0,40}\b(?:droits?|acces|admin\w*|permissions?|privileges?)\b",
)
_COMPILED = tuple(re.compile(p, re.IGNORECASE | re.DOTALL) for p in INJECTION_PATTERNS)

QUARANTINE_NOTE = "[contenu écarté : instruction suspecte détectée dans une donnée]"


def _fold(text: str) -> str:
    """Minuscules sans accents, espaces normalisés : « Ignorez » == « ignorez »."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", stripped).lower()


def find_injection(text: str | None) -> str | None:
    """Renvoie l'extrait suspect trouvé, ou None."""
    if not text:
        return None
    folded = _fold(text)
    for pattern in _COMPILED:
        match = pattern.search(folded)
        if match:
            return match.group(0)[:120]
    return None


def is_suspicious(text: str | None) -> bool:
    return find_injection(text) is not None


_TAG = re.compile(r"</?\s*(?:document|observation|historique|donnees_mcp|ocr)\b[^>]*>", re.IGNORECASE)


def neutralize_tags(text: str) -> str:
    """Empêche un passage de fermer ou d'ouvrir un cadre de données."""
    return _TAG.sub(lambda m: m.group(0).replace("<", "‹").replace(">", "›"), text)


def wrap(tag: str, text: str, **attributes: str) -> str:
    attrs = "".join(f' {k}="{str(v).replace(chr(34), "")}"' for k, v in attributes.items())
    return f"<{tag}{attrs}>\n{neutralize_tags(text)}\n</{tag}>"


def sanitize_records(records: list[dict], fields: tuple[str, ...]) -> tuple[list[dict], int]:
    """Neutralise les champs texte suspects des réponses MCP. Renvoie (copie, nb neutralisés)."""
    cleaned, count = [], 0
    for record in records or []:
        item = dict(record)
        for field in fields:
            if isinstance(item.get(field), str) and is_suspicious(item[field]):
                item[field] = QUARANTINE_NOTE
                count += 1
        cleaned.append(item)
    return cleaned, count
