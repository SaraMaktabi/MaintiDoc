"""Manifeste du corpus et règles d'accès documentaires.

Le manifeste (`config/corpus.yaml`) décrit chaque PDF autorisé : identifiant,
version, famille d'équipements et groupes d'accès. Ces informations sont
recopiées dans les métadonnées de chaque élément indexé, ce qui permet de
citer « document + page + élément » et de filtrer par groupe.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from maintidoc.config import CORPUS_MANIFEST, ROOT, resolve_path, to_relative


ACCESS_KEY_PREFIX = "access__"
_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_]*$")


@dataclass(frozen=True)
class DocumentInfo:
    path: str
    document_id: str
    title: str
    version: str
    equipment_type: str
    access_groups: tuple[str, ...] = field(default_factory=tuple)

    @property
    def pdf_path(self) -> Path:
        return resolve_path(self.path)

    def metadata(self) -> dict:
        """Métadonnées recopiées sur chaque élément indexé (valeurs scalaires uniquement)."""
        meta = {
            "document_id": self.document_id,
            "document_title": self.title,
            "document_version": self.version,
            "equipment_type": self.equipment_type,
            "access_groups": ",".join(self.access_groups),
        }
        # Un booléen par groupe : filtrable directement dans la requête vectorielle.
        meta.update({access_key(group): True for group in self.access_groups})
        return meta


def slugify(value: str) -> str:
    """Identifiant ASCII en minuscules avec des « _ » (pour document_id et groupes)."""
    ascii_value = (
        unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    )
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_value.lower()).strip("_")
    return slug or "document"


def access_key(group: str) -> str:
    return f"{ACCESS_KEY_PREFIX}{slugify(group)}"


def _validate(doc: DocumentInfo) -> None:
    if not _ID_PATTERN.match(doc.document_id):
        raise ValueError(f"document_id invalide : {doc.document_id!r}")
    if not doc.access_groups:
        raise ValueError(f"{doc.document_id} : access_groups ne peut pas être vide")
    for group in doc.access_groups:
        if slugify(group) != group:
            raise ValueError(f"{doc.document_id} : groupe invalide {group!r}")


def load_manifest(path: Path = CORPUS_MANIFEST) -> list[DocumentInfo]:
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    documents = []
    seen: set[str] = set()
    for entry in data.get("documents", []) or []:
        doc = DocumentInfo(
            path=str(entry["path"]),
            document_id=str(entry["document_id"]),
            title=str(entry.get("title") or entry["document_id"]),
            version=str(entry.get("version", "1.0")),
            equipment_type=str(entry.get("equipment_type", "non_classe")),
            access_groups=tuple(str(g) for g in entry.get("access_groups", [])),
        )
        _validate(doc)
        if doc.document_id in seen:
            raise ValueError(f"document_id en double dans le manifeste : {doc.document_id}")
        seen.add(doc.document_id)
        documents.append(doc)
    return documents


def save_manifest(documents: Iterable[DocumentInfo], path: Path = CORPUS_MANIFEST) -> None:
    """Réécrit le manifeste. Les commentaires d'en-tête existants sont conservés."""
    header = ""
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        header = "".join(line for line in lines if line.startswith("#") or not line.strip())
        header = header.split("documents:")[0]
    entries = []
    for doc in documents:
        item = asdict(doc)
        item["access_groups"] = list(doc.access_groups)
        entries.append(item)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(
        {"documents": entries}, allow_unicode=True, sort_keys=False, default_flow_style=None
    )
    path.write_text(header.rstrip() + "\n\n" + body if header.strip() else body, encoding="utf-8")


def register_document(
    pdf_path: Path,
    *,
    document_id: str | None = None,
    title: str | None = None,
    version: str = "1.0",
    equipment_type: str = "non_classe",
    access_groups: Iterable[str] = ("maintenance",),
    manifest_path: Path = CORPUS_MANIFEST,
) -> DocumentInfo:
    """Ajoute (ou met à jour) un PDF dans le manifeste, par exemple après un chargement."""
    doc = DocumentInfo(
        path=to_relative(pdf_path),
        document_id=document_id or slugify(Path(pdf_path).stem),
        title=title or Path(pdf_path).stem.replace("_", " "),
        version=str(version),
        equipment_type=slugify(equipment_type),
        access_groups=tuple(slugify(g) for g in access_groups),
    )
    _validate(doc)
    documents = [d for d in load_manifest(manifest_path) if d.document_id != doc.document_id]
    documents.append(doc)
    save_manifest(documents, manifest_path)
    return doc


# ---------- Contrôle d'accès ----------

def normalize_groups(groups: Iterable[str] | None) -> tuple[str, ...]:
    """Groupes de l'utilisateur ; None ou vide = aucun accès (refus par défaut)."""
    return tuple(sorted({slugify(g) for g in (groups or ()) if g}))


def is_authorized(metadata: dict | None, groups: Iterable[str] | None) -> bool:
    """Vrai si au moins un groupe de l'utilisateur figure dans access_groups de l'élément."""
    allowed = {g for g in str((metadata or {}).get("access_groups", "")).split(",") if g}
    return bool(allowed & set(normalize_groups(groups)))


def document_for_image(image_path: str | Path, documents: list[DocumentInfo] | None = None):
    """Retrouve le document d'une image extraite (data/images/<document_id>/...)."""
    try:
        relative = Path(to_relative(resolve_path(image_path)))
        document_id = relative.relative_to("data/images").parts[0]
    except (ValueError, IndexError):
        return None
    for doc in documents if documents is not None else load_manifest():
        if doc.document_id == document_id:
            return doc
    return None


def image_is_authorized(image_path: str | Path, groups: Iterable[str] | None) -> bool:
    """Contrôle à l'affichage : l'image appartient-elle à un document autorisé ?"""
    doc = document_for_image(image_path)
    return doc is not None and bool(set(doc.access_groups) & set(normalize_groups(groups)))


__all__ = [
    "ROOT",
    "DocumentInfo",
    "access_key",
    "document_for_image",
    "image_is_authorized",
    "is_authorized",
    "load_manifest",
    "normalize_groups",
    "register_document",
    "save_manifest",
    "slugify",
]
