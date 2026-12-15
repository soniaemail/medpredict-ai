"""Auth: OAuth2 password flow, refresh-token rotation, logout (revocation), user management."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import jwt
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.api.deps import CurrentUser, get_current_user, require
from backend.app.core.cache import rate_limited, revoke_jti
from backend.app.core.security import (
    Perm,
    create_token,
    decode_token,
    hash_password,
    password_policy_errors,
    verify_password,
)
from backend.app.db.base import get_db
from backend.app.db.models import User
from backend.app.schemas import RefreshRequest, Token, UserCreate, UserOut
from medpredict.config import get_settings

router = APIRouter(prefix="/auth", tags=["auth"])
MAX_FAILED, LOCK_MINUTES = 5, 15


def _issue(user: User) -> Token:
    s = get_settings()
    return Token(access_token=create_token(user.id, user.role, user.org_id),
                 refresh_token=create_token(user.id, user.role, user.org_id, kind="refresh"),
                 expires_in=s.access_token_minutes * 60, role=user.role)


@router.post("/token", response_model=Token, summary="OAuth2 password grant")
def login(request: Request, form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)) -> Token:
    ip = request.client.host if request.client else "unknown"
    if rate_limited(f"login:{ip}", limit=20, window=300) or rate_limited(f"login:{form.username.lower()}", 10, 300):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many login attempts, retry later")
    user = db.scalars(select(User).where(User.email == form.username.lower())).first()
    now = datetime.now(UTC)
    locked = user and user.locked_until and user.locked_until.replace(tzinfo=UTC) > now
    if not user or locked or not user.is_active or not user.hashed_password or not verify_password(form.password, user.hashed_password):
        if user and not locked:
            user.failed_logins += 1
            if user.failed_logins >= MAX_FAILED:
                user.locked_until, user.failed_logins = now + timedelta(minutes=LOCK_MINUTES), 0
            db.commit()
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Incorrect credentials", headers={"WWW-Authenticate": "Bearer"})
    user.failed_logins, user.locked_until, user.last_login = 0, None, now
    return _issue(user)


@router.post("/refresh", response_model=Token, summary="Rotate refresh token")
def refresh(body: RefreshRequest, db: Session = Depends(get_db)) -> Token:
    from backend.app.core.cache import is_revoked

    try:
        claims = decode_token(body.refresh_token, expected_type="refresh")
    except jwt.PyJWTError as exc:
        raise HTTPException(401, "Invalid refresh token") from exc
    if is_revoked(claims["jti"]):  # re-use of a rotated token → possible theft
        raise HTTPException(401, "Refresh token already used")
    user = db.get(User, claims["sub"])
    if not user or not user.is_active:
        raise HTTPException(401, "Invalid refresh token")
    revoke_jti(claims["jti"], int(claims["exp"] - datetime.now(UTC).timestamp()))
    return _issue(user)


@router.post("/logout", status_code=204)
def logout(user: CurrentUser = Depends(get_current_user)) -> None:
    revoke_jti(user.jti or "", get_settings().access_token_minutes * 60)


@router.get("/me", response_model=dict)
def me(user: CurrentUser = Depends(get_current_user)) -> dict:
    from backend.app.core.security import ROLE_PERMISSIONS, Role

    return {"id": user.id, "email": user.email, "role": user.role, "org_id": user.org_id,
            "permissions": sorted(p.value for p in ROLE_PERMISSIONS[Role(user.role)])}


@router.post("/users", response_model=UserOut, status_code=201)
def create_user(body: UserCreate, db: Session = Depends(get_db), admin: CurrentUser = Depends(require(Perm.users))) -> User:
    if errs := password_policy_errors(body.password):
        raise HTTPException(422, f"Password must contain {', '.join(errs)}")
    if db.scalars(select(User).where(User.email == body.email.lower())).first():
        raise HTTPException(409, "Email already registered")
    user = User(email=body.email.lower(), full_name=body.full_name, hashed_password=hash_password(body.password),
                role=body.role, org_id=body.org_id or admin.org_id, patient_id=body.patient_id)
    db.add(user)
    db.flush()
    return user


@router.get("/users", response_model=list[UserOut])
def list_users(db: Session = Depends(get_db), _: CurrentUser = Depends(require(Perm.users))) -> list[User]:
    return list(db.scalars(select(User).order_by(User.created_at)))
