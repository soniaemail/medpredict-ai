"""Authentication (OAuth2 password flow + JWT, optional external OIDC IdP) and RBAC."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from functools import lru_cache
from typing import Any

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError

from medpredict.config import get_settings

_ph = PasswordHasher()  # Argon2id, OWASP-recommended parameters


class Role(StrEnum):
    admin = "admin"
    clinician = "clinician"
    researcher = "researcher"
    patient = "patient"


class Perm(StrEnum):
    patients_read = "patients:read"
    patients_write = "patients:write"
    patients_delete = "patients:delete"
    self_read = "self:read"
    predict = "predictions:run"
    reports = "reports:write"
    imaging = "imaging:run"
    datasets = "datasets:manage"
    analytics = "analytics:run"
    models_train = "models:train"
    models_read = "models:read"
    genai = "genai:use"
    rag_admin = "rag:manage"
    alerts = "alerts:manage"
    users = "users:manage"
    audit = "audit:read"


ROLE_PERMISSIONS: dict[Role, set[Perm]] = {
    Role.admin: set(Perm),
    Role.clinician: {Perm.patients_read, Perm.patients_write, Perm.predict, Perm.reports, Perm.imaging,
                     Perm.analytics, Perm.models_read, Perm.genai, Perm.alerts},
    # Researchers work on de-identified datasets only — no access to identified patient records.
    Role.researcher: {Perm.datasets, Perm.analytics, Perm.models_train, Perm.models_read, Perm.predict,
                      Perm.genai, Perm.rag_admin, Perm.imaging},
    Role.patient: {Perm.self_read, Perm.genai},
}


def has_permission(role: str, perm: Perm) -> bool:
    try:
        return perm in ROLE_PERMISSIONS[Role(role)]
    except ValueError:
        return False


# --- Passwords ---------------------------------------------------------------------

def hash_password(password: str) -> str:
    return _ph.hash(password)


def verify_password(password: str, hashed: str) -> bool:
    try:
        return _ph.verify(hashed, password)
    except VerifyMismatchError:
        return False
    except Exception:
        return False


def password_policy_errors(password: str) -> list[str]:
    errors = []
    if len(password) < 12:
        errors.append("at least 12 characters")
    if not any(c.isupper() for c in password) or not any(c.islower() for c in password):
        errors.append("upper- and lower-case letters")
    if not any(c.isdigit() for c in password):
        errors.append("a digit")
    if not any(not c.isalnum() for c in password):
        errors.append("a symbol")
    return errors


# --- Tokens ---------------------------------------------------------------------------

def create_token(sub: str, role: str, org_id: str | None, kind: str = "access", extra: dict[str, Any] | None = None) -> str:
    s = get_settings()
    now = datetime.now(UTC)
    ttl = timedelta(minutes=s.access_token_minutes) if kind == "access" else timedelta(days=s.refresh_token_days)
    payload = {
        "sub": sub, "role": role, "org": org_id, "type": kind, "jti": uuid.uuid4().hex,
        "iat": now, "nbf": now, "exp": now + ttl, "iss": "medpredict-ai", "aud": "medpredict-api",
        **(extra or {}),
    }
    return jwt.encode(payload, s.jwt_secret, algorithm=s.jwt_algorithm)


@lru_cache
def _jwks_client():
    s = get_settings()
    url = s.oidc_jwks_url or f"{s.oidc_issuer.rstrip('/')}/.well-known/jwks.json"
    return jwt.PyJWKClient(url, cache_keys=True)


def decode_token(token: str, expected_type: str = "access") -> dict[str, Any]:
    """Validate a first-party HS256 token, or an RS256 token from the configured OIDC issuer."""
    s = get_settings()
    unverified = jwt.decode(token, options={"verify_signature": False})
    if s.oidc_issuer and unverified.get("iss") == s.oidc_issuer:
        key = _jwks_client().get_signing_key_from_jwt(token).key
        claims = jwt.decode(token, key, algorithms=["RS256", "ES256"], audience=s.oidc_audience, issuer=s.oidc_issuer)
        roles = claims.get(s.oidc_role_claim) or []
        role = next((r for r in (roles if isinstance(roles, list) else [roles]) if r in Role.__members__), "patient")
        return {"sub": claims["sub"], "role": role, "org": claims.get("tid") or claims.get("org"), "type": "access",
                "jti": claims.get("jti", claims["sub"]), "exp": claims["exp"], "external": True,
                "email": claims.get("email") or claims.get("preferred_username")}
    claims = jwt.decode(token, s.jwt_secret, algorithms=[s.jwt_algorithm], audience="medpredict-api", issuer="medpredict-ai")
    if claims.get("type") != expected_type:
        raise jwt.InvalidTokenError("Wrong token type")
    return claims
