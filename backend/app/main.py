"""MedPredict AI — FastAPI application factory.

Run locally:  uvicorn backend.app.main:app --reload
OpenAPI docs: http://localhost:8000/docs
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import select

from backend.app.api.v1 import admin, ai, auth, data, ml, patients
from backend.app.core.audit import AuditMiddleware
from backend.app.core.security import hash_password
from backend.app.db.base import SessionLocal, init_db
from backend.app.db.models import Organization, User
from medpredict import __version__
from medpredict.config import get_settings

logging.basicConfig(level=logging.INFO, format='{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}')
log = logging.getLogger("medpredict")

DEFAULT_SECRET_PREFIX = "change-me"  # noqa: S105 - sentinel used to reject default secrets
DEFAULT_KEY = "MDEyMzQ1Njc4OTAxMjM0NTY3ODkwMTIzNDU2Nzg5MDE="


def _check_production_secrets() -> None:
    s = get_settings()
    if s.is_production and (s.jwt_secret.startswith(DEFAULT_SECRET_PREFIX) or DEFAULT_KEY in s.encryption_keys):
        raise RuntimeError("Refusing to start in production with default JWT secret / encryption key")


def _bootstrap() -> None:
    """Create the default organisation and, if a password is provided, the first admin account."""
    s = get_settings()
    with SessionLocal() as db:
        org = db.scalars(select(Organization)).first()
        if org is None:
            org = Organization(name="MedPredict Demo Hospital", kind="hospital", country="FR")
            db.add(org)
            db.flush()
        if s.bootstrap_admin_password and not db.scalars(select(User).where(User.role == "admin")).first():
            db.add(User(email=s.bootstrap_admin_email.lower(), full_name="Platform Administrator", role="admin",
                        hashed_password=hash_password(s.bootstrap_admin_password), org_id=org.id))
            log.warning("Bootstrap admin %s created — change its password", s.bootstrap_admin_email)
        db.commit()


@asynccontextmanager
async def lifespan(_: FastAPI):
    _check_production_secrets()
    init_db()  # production: schema managed by Alembic migrations (see docs/DATABASE.md)
    _bootstrap()
    yield


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(
        title="MedPredict AI API",
        version=__version__,
        description="AI Early Disease Detection Platform — predictive analytics, medical imaging, XAI and RAG. "
                    "Clinical decision support only; not a certified medical device.",
        lifespan=lifespan,
        docs_url=None if s.is_production else "/docs",
        redoc_url=None if s.is_production else "/redoc",
    )
    app.add_middleware(AuditMiddleware)
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_origins, allow_credentials=True,
                       allow_methods=["GET", "POST", "PUT", "DELETE"], allow_headers=["Authorization", "Content-Type", "X-Request-ID"])

    for r in (auth.router, patients.router, data.router, ml.router, ai.router, admin.router):
        app.include_router(r, prefix="/api/v1")

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):  # never leak stack traces / PHI
        log.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error",
                                                      "request_id": request.headers.get("x-request-id")})

    return app


app = create_app()
