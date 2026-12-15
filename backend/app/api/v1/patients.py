"""Patient records: CRUD, observations timeline, risk scoring, reports, consent and GDPR rights."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.api.deps import CurrentUser, get_current_user, get_patient_scoped, require
from backend.app.core.crypto import blind_index
from backend.app.core.security import Perm, has_permission
from backend.app.db.base import get_db
from backend.app.db.models import Alert, Consent, ImagingStudy, Observation, Patient, Prediction, Report
from backend.app.schemas import (
    ConsentIn,
    ObservationIn,
    ObservationOut,
    PatientCreate,
    PatientOut,
    ReportRequest,
)
from backend.app.services import (
    age_from,
    observation_meta,
    patient_features,
    persist_predictions,
    risk_engine,
)
from medpredict.data.schema import SPEC_BY_NAME
from medpredict.genai.reports import generate_report

router = APIRouter(prefix="/patients", tags=["patients"])


def _out(p: Patient, identified: bool = True) -> PatientOut:
    base = {"id": p.id, "pseudonym": p.pseudonym, "sex": p.sex, "age": age_from(p.birth_date), "created_at": p.created_at}
    if identified:
        base.update(mrn=p.mrn, first_name=p.first_name, last_name=p.last_name, birth_date=p.birth_date)
    return PatientOut(**base)


def _consented(db: Session, patient_id: str, purpose: str) -> bool:
    c = db.scalars(select(Consent).where(Consent.patient_id == patient_id, Consent.purpose == purpose)
                   .order_by(Consent.created_at.desc())).first()
    return bool(c and c.granted and c.revoked_at is None)


@router.post("", response_model=PatientOut, status_code=201)
def create_patient(body: PatientCreate, db: Session = Depends(get_db), user: CurrentUser = Depends(require(Perm.patients_write))):
    idx = blind_index(body.mrn)
    if db.scalars(select(Patient).where(Patient.mrn_index == idx, Patient.org_id == user.org_id)).first():
        raise HTTPException(409, "A patient with this MRN already exists")
    p = Patient(org_id=user.org_id, mrn_index=idx, mrn=body.mrn, first_name=body.first_name, last_name=body.last_name,
                birth_date=body.birth_date.isoformat(), sex=body.sex, smoking=body.smoking,
                physical_activity=body.physical_activity, family_history=body.family_history, created_by=user.id)
    db.add(p)
    db.flush()
    db.add(Consent(patient_id=p.id, purpose="ai_risk_scoring", granted=body.consent_ai_processing))
    db.add(Consent(patient_id=p.id, purpose="care", granted=True, legal_basis="art9_2h_healthcare"))
    return _out(p)


@router.get("", response_model=dict)
def list_patients(
    db: Session = Depends(get_db), user: CurrentUser = Depends(require(Perm.patients_read)),
    mrn: str | None = None, page: int = Query(1, ge=1), size: int = Query(25, ge=1, le=200),
):
    q = select(Patient)
    if user.role != "admin":
        q = q.where(Patient.org_id == user.org_id)
    if mrn:
        q = q.where(Patient.mrn_index == blind_index(mrn))  # exact search on encrypted MRN
    total = db.scalar(select(func.count()).select_from(q.subquery()))
    rows = db.scalars(q.order_by(Patient.created_at.desc()).offset((page - 1) * size).limit(size))
    return {"total": total, "page": page, "items": [_out(p) for p in rows]}


@router.get("/{patient_id}", response_model=PatientOut)
def get_patient(patient_id: str, db: Session = Depends(get_db), user: CurrentUser = Depends(get_current_user)):
    if not (has_permission(user.role, Perm.patients_read) or has_permission(user.role, Perm.self_read)):
        raise HTTPException(403, "Forbidden")
    return _out(get_patient_scoped(patient_id, db, user))


@router.post("/{patient_id}/observations", response_model=list[ObservationOut], status_code=201)
def add_observations(patient_id: str, body: list[ObservationIn], db: Session = Depends(get_db),
                     user: CurrentUser = Depends(require(Perm.patients_write))):
    p = get_patient_scoped(patient_id, db, user)
    out = []
    for o in body:
        spec = SPEC_BY_NAME.get(o.code)
        if spec is None or spec.kind == "categorical":
            raise HTTPException(422, f"Unknown numeric observation code '{o.code}'")
        if spec.low is not None and not (spec.low <= o.value <= spec.high):
            raise HTTPException(422, f"{o.code}={o.value} outside plausible range [{spec.low}, {spec.high}] {spec.unit}")
        loinc, unit = observation_meta(o.code)
        obs = Observation(patient_id=p.id, code=o.code, value=o.value, loinc=loinc, unit=unit,
                          effective_at=o.effective_at or datetime.now(UTC), source=o.source)
        db.add(obs)
        out.append(obs)
    db.flush()
    return out


@router.get("/{patient_id}/observations", response_model=list[ObservationOut])
def timeline(patient_id: str, code: str | None = None, db: Session = Depends(get_db), user: CurrentUser = Depends(get_current_user)):
    p = get_patient_scoped(patient_id, db, user)
    q = select(Observation).where(Observation.patient_id == p.id)
    if code:
        q = q.where(Observation.code == code)
    return list(db.scalars(q.order_by(Observation.effective_at)))


@router.post("/{patient_id}/predict", response_model=dict)
def predict_patient(patient_id: str, explain: bool = True, db: Session = Depends(get_db),
                    user: CurrentUser = Depends(require(Perm.predict, Perm.patients_read))):
    p = get_patient_scoped(patient_id, db, user)
    if not _consented(db, p.id, "ai_risk_scoring"):
        raise HTTPException(403, "No valid consent for AI risk scoring (GDPR art. 9) — record consent first")
    feats = patient_features(db, p)
    report = risk_engine().predict(feats, explain=explain)
    persist_predictions(db, report, feats, p.id, user.id)
    return {"patient": p.pseudonym, "features": feats, **report.to_dict()}


@router.get("/{patient_id}/predictions", response_model=list[dict])
def prediction_history(patient_id: str, db: Session = Depends(get_db), user: CurrentUser = Depends(get_current_user)):
    p = get_patient_scoped(patient_id, db, user)
    rows = db.scalars(select(Prediction).where(Prediction.patient_id == p.id).order_by(Prediction.created_at))
    return [{"disease": r.disease, "probability": r.probability, "band": r.band, "model": r.model_name,
             "version": r.model_version, "created_at": r.created_at} for r in rows]


@router.post("/{patient_id}/report", response_model=dict)
def create_report(patient_id: str, body: ReportRequest, db: Session = Depends(get_db),
                  user: CurrentUser = Depends(require(Perm.reports))):
    p = get_patient_scoped(patient_id, db, user)
    if not _consented(db, p.id, "ai_risk_scoring"):
        raise HTTPException(403, "No valid consent for AI processing")
    feats = patient_features(db, p)
    risk = risk_engine().predict(feats)
    use_llm = body.use_llm and _consented(db, p.id, "llm_processing")
    rep = generate_report(feats, risk, use_llm=use_llm, language=body.language)
    db.add(Report(patient_id=p.id, author_id=user.id, content=rep["markdown"], generated_by=rep["generated_by"]))
    return {**rep, "llm_used": use_llm}


@router.post("/{patient_id}/consents", status_code=201)
def record_consent(patient_id: str, body: ConsentIn, db: Session = Depends(get_db), user: CurrentUser = Depends(get_current_user)):
    p = get_patient_scoped(patient_id, db, user)
    if user.role not in ("admin", "clinician") and user.patient_id != p.id:
        raise HTTPException(403, "Forbidden")
    for c in db.scalars(select(Consent).where(Consent.patient_id == p.id, Consent.purpose == body.purpose, Consent.revoked_at.is_(None))):
        c.revoked_at = datetime.now(UTC)  # keep history; latest decision wins
    db.add(Consent(patient_id=p.id, purpose=body.purpose, granted=body.granted, legal_basis=body.legal_basis))
    return {"status": "recorded", "purpose": body.purpose, "granted": body.granted}


@router.get("/{patient_id}/export", response_model=dict, summary="GDPR art. 15 & 20 — access / portability")
def export_patient(patient_id: str, db: Session = Depends(get_db), user: CurrentUser = Depends(get_current_user)):
    p = get_patient_scoped(patient_id, db, user)
    return {
        "patient": _out(p).model_dump(mode="json"),
        "observations": [ObservationOut.model_validate(o).model_dump(mode="json") for o in p.observations],
        "consents": [{"purpose": c.purpose, "granted": c.granted, "at": c.created_at.isoformat(),
                      "revoked_at": c.revoked_at.isoformat() if c.revoked_at else None} for c in p.consents],
        "predictions": prediction_history(patient_id, db, user),
        "reports": [{"created_at": r.created_at.isoformat(), "content": r.content}
                    for r in db.scalars(select(Report).where(Report.patient_id == p.id))],
        "format": "MedPredict export v1 (JSON); FHIR Bundle available via /fhir in roadmap",
    }


@router.delete("/{patient_id}", status_code=204, summary="GDPR art. 17 — right to erasure")
def erase_patient(patient_id: str, db: Session = Depends(get_db), user: CurrentUser = Depends(require(Perm.patients_delete))):
    p = get_patient_scoped(patient_id, db, user)
    for model in (Alert, Prediction, ImagingStudy, Report):
        for row in db.scalars(select(model).where(model.patient_id == p.id)):
            db.delete(row)
    db.delete(p)  # cascades observations & consents; audit log keeps only the opaque id
