"""Signature et validation des approbations humaines de tickets."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any

import maintidoc.config  # noqa: F401  (charge le fichier .env local s'il existe)


SECRET_ENV = "MAINTIDOC_APPROVAL_SECRET"
MIN_SECRET_LENGTH = 32


class ApprovalError(ValueError):
    """Jeton d'approbation absent, invalide, expiré ou lié à un autre brouillon."""


class MissingSecretError(RuntimeError):
    """Le secret de signature des approbations n'est pas configuré."""


def _secret() -> bytes:
    """Secret injecté à l'exécution (variable d'environnement ou .env), jamais dans Git."""
    value = os.getenv(SECRET_ENV, "")
    if len(value) < MIN_SECRET_LENGTH:
        raise MissingSecretError(
            f"{SECRET_ENV} absent ou trop court (minimum {MIN_SECRET_LENGTH} caractères). "
            "Copiez .env.example vers .env et générez une valeur avec : "
            'python -c "import secrets; print(secrets.token_urlsafe(48))"'
        )
    return value.encode("utf-8")


def _b64encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def draft_hash(equipment_id: str, title: str, description: str) -> str:
    """Hash stable du contenu exact approuvé."""
    canonical = json.dumps(
        {
            "equipment_id": equipment_id,
            "title": title,
            "description": description,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def issue_approval_token(
    *,
    user_id: str,
    equipment_id: str,
    title: str,
    description: str,
    ttl_seconds: int = 600,
) -> str:
    """Émet un jeton seulement après une approbation humaine explicite."""
    now = int(time.time())
    payload = {
        "v": 1,
        "sub": user_id,
        "equipment_id": equipment_id,
        "draft_hash": draft_hash(equipment_id, title, description),
        "iat": now,
        "exp": now + ttl_seconds,
        "jti": secrets.token_urlsafe(18),
    }
    encoded = _b64encode(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    signature = _b64encode(hmac.new(_secret(), encoded.encode("ascii"), hashlib.sha256).digest())
    return f"{encoded}.{signature}"


def verify_approval_token(
    token: str,
    *,
    equipment_id: str,
    title: str,
    description: str,
    expected_user_id: str | None = None,
) -> dict[str, Any]:
    """Vérifie signature, expiration, utilisateur, équipement et contenu exact."""
    try:
        encoded, supplied_signature = token.split(".", 1)
        expected_signature = _b64encode(
            hmac.new(_secret(), encoded.encode("ascii"), hashlib.sha256).digest()
        )
        if not hmac.compare_digest(supplied_signature, expected_signature):
            raise ApprovalError("Signature d'approbation invalide")
        payload = json.loads(_b64decode(encoded).decode("utf-8"))
    except ApprovalError:
        raise
    except Exception as exc:
        raise ApprovalError("Jeton d'approbation mal formé") from exc

    if int(payload.get("exp", 0)) < int(time.time()):
        raise ApprovalError("Jeton d'approbation expiré")
    if payload.get("equipment_id") != equipment_id:
        raise ApprovalError("Le jeton concerne un autre équipement")
    if expected_user_id and payload.get("sub") != expected_user_id:
        raise ApprovalError("Le jeton appartient à un autre utilisateur")
    expected_hash = draft_hash(equipment_id, title, description)
    if not hmac.compare_digest(str(payload.get("draft_hash", "")), expected_hash):
        raise ApprovalError("Le brouillon a changé après l'approbation")
    if not payload.get("jti") or not payload.get("sub"):
        raise ApprovalError("Jeton d'approbation incomplet")
    return payload
