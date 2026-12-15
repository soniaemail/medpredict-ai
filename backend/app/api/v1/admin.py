"""Alerts, audit trail, health probes."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from backend.app.api.deps import CurrentUser, require
from backend.app.core.audit import verify_chain
from backend.app.core.cache import store
from backend.app.core.security import Perm
from backend.app.db.base import get_db
from backend.app.db.models import Alert, AuditLog, Patient
from backend.app.services import imaging_service, risk_engine
from medpredict import __version__

router = APIRouter()


@router.get("/alerts", tags=["alerts"])
def list_alerts(open_only: bool = True, db: Session = Depends(get_db), user: CurrentUser = Depends(require(Perm.alerts))):
    q = select(Alert, Patient.pseudonym).join(Patient, Alert.patient_id == Patient.id, isouter=True)
    if user.role != "admin":
        q = q.where(Patient.org_id == user.org_id)
    if open_only:
        q = q.where(Alert.acknowledged_at.is_(None))
    rows = db.execute(q.order_by(Alert.created_at.desc()).limit(500)).all()
    return [{"id": a.id, "patient_id": a.patient_id, "patient": psn, "severity": a.severity, "message": a.message,
             "source": a.source, "created_at": a.created_at, "acknowledged_at": a.acknowledged_at} for a, psn in rows]


@router.post("/alerts/{alert_id}/ack", tags=["alerts"])
def acknowledge(alert_id: str, db: Session = Depends(get_db), user: CurrentUser = Depends(require(Perm.alerts))):
    a = db.get(Alert, alert_id)
    if a is None:
        raise HTTPException(404, "Alert not found")
    a.acknowledged_by, a.acknowledged_at = user.id, datetime.now(UTC)
    return {"status": "acknowledged"}


@router.get("/admin/audit", tags=["admin"])
def audit(limit: int = Query(200, le=5000), user_id: str | None = None, db: Session = Depends(get_db),
          _: CurrentUser = Depends(require(Perm.audit))):
    q = select(AuditLog).order_by(AuditLog.id.desc()).limit(limit)
    if user_id:
        q = q.where(AuditLog.user_id == user_id)
    return [{"id": e.id, "ts": e.ts, "user_id": e.user_id, "role": e.role, "action": e.action, "resource": e.resource,
             "status": e.status_code, "ip": e.ip, "duration_ms": e.duration_ms, "hash": e.hash[:16]} for e in db.scalars(q)]


@router.get("/admin/audit/verify", tags=["admin"])
def audit_verify(_: CurrentUser = Depends(require(Perm.audit))):
    return verify_chain()


@router.get("/health/live", tags=["health"])
def live():
    return {"status": "ok", "version": __version__}


@router.get("/health/ready", tags=["health"])
def ready(db: Session = Depends(get_db)):
    checks = {}
    try:
        db.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as exc:  # pragma: no cover
        checks["database"] = f"error: {exc.__class__.__name__}"
    try:
        checks["cache"] = "ok" if store().ping() else "error"
    except Exception as exc:  # pragma: no cover
        checks["cache"] = f"error: {exc.__class__.__name__}"
    checks["risk_models"] = risk_engine().available()
    checks["imaging_models"] = imaging_service().ready if _torch() else "torch not installed"
    ok = checks["database"] == "ok" and checks["cache"] == "ok"
    if not ok:
        raise HTTPException(503, checks)
    return {"status": "ready", "checks": checks}


def _torch() -> bool:
    import importlib.util

    return importlib.util.find_spec("torch") is not None
