"""Jetons d'accès de l'API (JWT HS256).

L'identité de l'utilisateur vient **uniquement** du jeton signé par l'API : aucun
champ envoyé par le client (formulaire, en-tête, corps JSON) ne peut la remplacer.
"""

from __future__ import annotations

import hmac
import os
import time
import uuid

import jwt

import maintidoc.config as config

ISSUER = "maintidoc-api"
ALGORITHM = "HS256"
MIN_SECRET_LENGTH = 32


class AuthError(PermissionError):
    """Jeton absent, invalide, expiré ou mal formé."""


class MissingAPISecretError(RuntimeError):
    """Le secret de signature des jetons n'est pas configuré."""


def _secret() -> str:
    value = os.getenv(config.API_SECRET_ENV, "")
    if len(value) < MIN_SECRET_LENGTH:
        raise MissingAPISecretError(
            f"{config.API_SECRET_ENV} absent ou trop court (minimum {MIN_SECRET_LENGTH} caractères). "
            'Générez une valeur avec : python -c "import secrets; print(secrets.token_urlsafe(48))"'
        )
    return value


def issue_access_token(user_id: str, *, ttl_minutes: int | None = None, channel: str = "web") -> tuple[str, int]:
    """Renvoie (jeton, durée de validité en secondes)."""
    ttl = 60 * (ttl_minutes if ttl_minutes is not None else config.API_TOKEN_TTL_MIN)
    now = int(time.time())
    payload = {
        "sub": user_id,
        "iss": ISSUER,
        "iat": now,
        "exp": now + ttl,
        "jti": uuid.uuid4().hex,
        "typ": "access",
        "chn": channel,
    }
    return jwt.encode(payload, _secret(), algorithm=ALGORITHM), ttl


def verify_access_token(token: str) -> dict:
    """Claims du jeton ; lève AuthError sinon."""
    try:
        claims = jwt.decode(
            token, _secret(), algorithms=[ALGORITHM], issuer=ISSUER,
            options={"require": ["sub", "exp", "iat", "iss"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthError("Session expirée : reconnectez-vous.") from exc
    except jwt.PyJWTError as exc:
        raise AuthError("Jeton d'accès invalide.") from exc
    if claims.get("typ") != "access" or not isinstance(claims.get("sub"), str):
        raise AuthError("Jeton d'accès invalide.")
    return claims


def service_key_matches(provided: str | None, env_name: str) -> bool:
    """Compare une clé de service à sa valeur attendue, en temps constant.

    Une clé non configurée (ou trop courte) refuse tout : jamais d'accès par défaut.
    """
    expected = os.getenv(env_name, "")
    if len(expected) < MIN_SECRET_LENGTH or not provided:
        return False
    return hmac.compare_digest(provided, expected)
