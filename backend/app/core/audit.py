"""Hash-chained audit logging + security middleware (request id, security headers)."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid
from datetime import UTC, datetime

from sqlalchemy import select
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from backend.app.core.security import decode_token
from backend.app.db.base import SessionLocal
from backend.app.db.models import AuditLog

log = logging.getLogger("medpredict.audit")
_chain_lock = threading.Lock()
GENESIS = "0" * 64


def _digest(prev: str, entry: dict) -> str:
    return hashlib.sha256((prev + json.dumps(entry, sort_keys=True, default=str)).encode()).hexdigest()


def _utc_naive(ts: datetime) -> str:
    if ts.tzinfo is not None:
        ts = ts.astimezone(UTC).replace(tzinfo=None)
    return ts.isoformat(timespec="microseconds")


def _entry_fields(e: AuditLog) -> dict:
    return {"ts": _utc_naive(e.ts) if e.ts else None, "user_id": e.user_id,
            "role": e.role, "action": e.action, "resource": e.resource, "status_code": e.status_code,
            "ip": e.ip, "request_id": e.request_id}


def write_audit(**fields) -> None:
    with _chain_lock, SessionLocal() as db:
        last = db.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(1)).first()
        prev = last.hash if last else GENESIS
        entry = AuditLog(ts=datetime.now(UTC), prev_hash=prev, hash="", **fields)
        entry.hash = _digest(prev, _entry_fields(entry))
        db.add(entry)
        db.commit()


def verify_chain(limit: int | None = None) -> dict:
    """Recompute the hash chain; returns the first broken link if tampering is detected."""
    with SessionLocal() as db:
        q = select(AuditLog).order_by(AuditLog.id)
        prev, n = GENESIS, 0
        for e in db.scalars(q.limit(limit) if limit else q):
            if e.prev_hash != prev or _digest(prev, _entry_fields(e)) != e.hash:
                return {"valid": False, "broken_at_id": e.id, "checked": n}
            prev, n = e.hash, n + 1
        return {"valid": True, "checked": n}


SECURITY_HEADERS = {
    "Strict-Transport-Security": "max-age=63072000; includeSubDomains; preload",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cache-Control": "no-store",  # PHI must not be cached by intermediaries
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
}


class AuditMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        rid = request.headers.get("x-request-id") or str(uuid.uuid4())
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            path = request.url.path
            if path.startswith("/api/") and not path.startswith("/api/v1/health"):
                user_id = role = None
                auth = request.headers.get("authorization", "")
                if auth.lower().startswith("bearer "):
                    try:
                        claims = decode_token(auth[7:])
                        user_id, role = claims.get("sub"), claims.get("role")
                    except Exception:
                        user_id = "invalid-token"
                try:
                    write_audit(user_id=user_id, role=role, action=request.method, resource=path[:300],
                                status_code=status, ip=request.client.host if request.client else None,
                                user_agent=(request.headers.get("user-agent") or "")[:300], request_id=rid,
                                duration_ms=round((time.perf_counter() - t0) * 1000, 2))
                except Exception:  # audit failures are logged loudly but never leak to the client
                    log.exception("AUDIT WRITE FAILED for %s %s", request.method, path)
        response.headers["x-request-id"] = rid
        if not request.url.path.startswith(("/docs", "/redoc", "/openapi.json")):
            response.headers.update(SECURITY_HEADERS)
        return response
