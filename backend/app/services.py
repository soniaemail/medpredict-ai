"""Process-wide service singletons and helpers shared by routers."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.db.models import Alert, Dataset, Observation, Patient, Prediction
from medpredict.config import get_settings
from medpredict.data.schema import SPEC_BY_NAME
from medpredict.ml.risk import PatientRiskReport, RiskEngine


@lru_cache
def risk_engine() -> RiskEngine:
    return RiskEngine()


@lru_cache
def imaging_service():
    from medpredict.vision.inference import ImagingService

    return ImagingService()


def datasets_dir() -> Path:
    d = get_settings().artifacts_dir / "datasets"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_dataset(db: Session, df: pd.DataFrame, name: str, source: str, owner_id: str | None,
                 parent_id: str | None = None, status: str = "raw", report: dict | None = None) -> Dataset:
    ds = Dataset(name=name, owner_id=owner_id, parent_id=parent_id, storage_path="", rows=len(df),
                 columns=df.shape[1], status=status, source=source, report=report or {})
    db.add(ds)
    db.flush()
    path = datasets_dir() / f"{ds.id}.parquet"
    df.to_parquet(path, index=False)
    ds.storage_path = str(path)
    return ds


def load_dataset(ds: Dataset) -> pd.DataFrame:
    return pd.read_parquet(ds.storage_path)


def age_from(birth_iso: str | None) -> int | None:
    if not birth_iso:
        return None
    b = date.fromisoformat(birth_iso)
    t = date.today()
    return t.year - b.year - ((t.month, t.day) < (b.month, b.day))


def patient_features(db: Session, patient: Patient) -> dict[str, Any]:
    """Latest value per observation code + demographics → canonical feature dict."""
    rows = db.execute(
        select(Observation.code, Observation.value)
        .where(Observation.patient_id == patient.id)
        .order_by(Observation.effective_at)
    ).all()
    feats: dict[str, Any] = {code: value for code, value in rows}  # later values overwrite earlier ones
    feats.update({"age": age_from(patient.birth_date), "sex": patient.sex,
                  "smoking": patient.smoking, "physical_activity": patient.physical_activity})
    for k, v in (patient.family_history or {}).items():
        feats[f"family_history_{k}"] = v
    return {k: v for k, v in feats.items() if v is not None}


def persist_predictions(db: Session, report: PatientRiskReport, features: dict[str, Any],
                        patient_id: str | None, user_id: str | None) -> None:
    h = hashlib.sha256(json.dumps(features, sort_keys=True, default=str).encode()).hexdigest()
    for r in report.risks:
        db.add(Prediction(patient_id=patient_id, user_id=user_id, disease=r.disease, probability=r.probability,
                          band=r.band, model_name=r.model, model_version=r.model_version, inputs_hash=h,
                          explanation=r.factors[:8]))
        if patient_id and r.band in ("high", "very_high"):
            db.add(Alert(patient_id=patient_id, severity="critical" if r.band == "very_high" else "warning",
                         message=f"{r.label}: estimated risk {r.probability:.0%} ({r.band.replace('_', ' ')})",
                         source="risk_model"))
    if patient_id:
        for a in report.alerts:
            db.add(Alert(patient_id=patient_id, severity="critical", message=a, source="lab_rule"))


def observation_meta(code: str) -> tuple[str | None, str | None]:
    spec = SPEC_BY_NAME.get(code)
    return (spec.loinc, spec.unit) if spec else (None, None)


def utcnow() -> datetime:
    return datetime.now(UTC)
