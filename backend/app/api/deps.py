"""Shared FastAPI dependencies: DB session, current user, permission guards."""

from __future__ import annotations

from dataclasses import dataclass

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from backend.app.core.cache import is_revoked
from backend.app.core.security import Perm, has_permission
from backend.app.core.security import decode_token as _decode
from backend.app.db.base import get_db
from backend.app.db.models import Patient, User

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/token")


@dataclass
class CurrentUser:
    id: str
    role: str
    org_id: str | None
    email: str | None = None
    patient_id: str | None = None
    jti: str | None = None


def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)) -> CurrentUser:
    unauthorized = HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token", headers={"WWW-Authenticate": "Bearer"})
    try:
        claims = _decode(token)
    except jwt.PyJWTError as exc:
        raise unauthorized from exc
    if is_revoked(claims["jti"]):
        raise unauthorized
    if claims.get("external"):
        return CurrentUser(claims["sub"], claims["role"], claims.get("org"), claims.get("email"), jti=claims["jti"])
    user = db.get(User, claims["sub"])
    if user is None or not user.is_active:
        raise unauthorized
    return CurrentUser(user.id, user.role, user.org_id, user.email, user.patient_id, claims["jti"])


def require(*perms: Perm):
    def guard(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
        missing = [p for p in perms if not has_permission(user.role, p)]
        if missing:
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"Missing permission: {', '.join(missing)}")
        return user

    return guard


def get_patient_scoped(patient_id: str, db: Session, user: CurrentUser) -> Patient:
    """Tenant isolation + patient self-access: users only reach patients of their organisation,
    patients only their own record."""
    patient = db.get(Patient, patient_id)
    if patient is None:
        raise HTTPException(404, "Patient not found")
    if user.role == "patient":
        if user.patient_id != patient.id:
            raise HTTPException(403, "Patients may only access their own record")
    elif user.role != "admin" and patient.org_id != user.org_id:
        raise HTTPException(404, "Patient not found")  # do not reveal existence across tenants
    return patient
