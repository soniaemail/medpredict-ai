"""Model training jobs, registry management, ad-hoc risk prediction and explanations."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.api.deps import CurrentUser, require
from backend.app.api.v1.data import jsonable
from backend.app.core.security import Perm
from backend.app.db.base import SessionLocal, get_db
from backend.app.db.models import Dataset, TrainingJob
from backend.app.schemas import Disease, RiskRequest, TrainRequest
from backend.app.services import load_dataset, persist_predictions, risk_engine
from medpredict.data.schema import TARGETS
from medpredict.ml.explain import lime_explanation
from medpredict.ml.models import MODEL_ZOO, available_models
from medpredict.ml.pipeline import train_disease_model
from medpredict.mlops.tracking import ExperimentTracker, ModelRegistry

router = APIRouter(tags=["machine learning"])
log = logging.getLogger(__name__)


def _run_training(job_id: str) -> None:
    """Executed in a background worker (BackgroundTasks locally; Celery/Arq/K8s Job at scale)."""
    with SessionLocal() as db:
        job = db.get(TrainingJob, job_id)
        job.status = "running"
        db.commit()
        try:
            df = load_dataset(db.get(Dataset, job.dataset_id))
            res = train_disease_model(df, job.disease, models=job.models or None, cv_folds=job.result.get("cv_folds", 5))
            risk_engine().reload()
            job.result = jsonable({"best_model": res.best_model, "version": res.version, "test_metrics": res.test_metrics,
                                   "leaderboard": res.leaderboard, "subgroups": res.subgroups, "run_id": res.run_id})
            job.status = "succeeded"
        except Exception as exc:
            log.exception("Training job %s failed", job_id)
            job.status, job.error = "failed", str(exc)[:2000]
        job.finished_at = datetime.now(UTC)
        db.commit()


@router.get("/ml/algorithms")
def algorithms(_: CurrentUser = Depends(require(Perm.models_read))):
    return [{"key": k, "label": s.label, "available": s.available} for k, s in MODEL_ZOO.items()]


@router.post("/ml/train", status_code=202)
def train(body: TrainRequest, tasks: BackgroundTasks, db: Session = Depends(get_db), user: CurrentUser = Depends(require(Perm.models_train))):
    ds = db.get(Dataset, body.dataset_id)
    if ds is None:
        raise HTTPException(404, "Dataset not found")
    import pyarrow.parquet as pq

    if TARGETS[body.disease] not in pq.read_schema(ds.storage_path).names:
        raise HTTPException(422, f"Dataset has no '{TARGETS[body.disease]}' label column")
    bad = [m for m in body.models or [] if m not in available_models()]
    if bad:
        raise HTTPException(422, f"Unavailable models: {bad}")
    job = TrainingJob(dataset_id=ds.id, disease=body.disease, models=body.models or [], started_by=user.id,
                      result={"cv_folds": body.cv_folds})
    db.add(job)
    db.commit()
    tasks.add_task(_run_training, job.id)
    return {"job_id": job.id, "status": job.status}


@router.get("/ml/jobs/{job_id}")
def job_status(job_id: str, db: Session = Depends(get_db), _: CurrentUser = Depends(require(Perm.models_read))):
    job = db.get(TrainingJob, job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    return {"id": job.id, "disease": job.disease, "status": job.status, "result": job.result, "error": job.error,
            "created_at": job.created_at, "finished_at": job.finished_at}


@router.get("/ml/jobs")
def jobs(db: Session = Depends(get_db), _: CurrentUser = Depends(require(Perm.models_read))):
    return [{"id": j.id, "disease": j.disease, "status": j.status, "created_at": j.created_at}
            for j in db.scalars(select(TrainingJob).order_by(TrainingJob.created_at.desc()).limit(100))]


@router.get("/ml/models")
def models(_: CurrentUser = Depends(require(Perm.models_read))):
    return jsonable(ModelRegistry().list_models())


@router.get("/ml/models/{name}/card")
def model_card(name: Disease, version: str = "production", _: CurrentUser = Depends(require(Perm.models_read))):
    card = ModelRegistry().card(name, int(version) if version.isdigit() else version)
    if card is None:
        raise HTTPException(404, "Model not found")
    return jsonable(card)


@router.post("/ml/models/{name}/promote")
def promote(name: Disease, version: int, _: CurrentUser = Depends(require(Perm.users))):
    try:
        ModelRegistry().set_alias(name, "production", version)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    risk_engine().reload()
    return {"name": name, "production": version}


@router.get("/ml/runs")
def runs(_: CurrentUser = Depends(require(Perm.models_read))):
    return ExperimentTracker().list_runs()[:200]


@router.post("/predict/risk")
def predict_risk(body: RiskRequest, db: Session = Depends(get_db), user: CurrentUser = Depends(require(Perm.predict))):
    """Ad-hoc scoring of a de-identified feature vector (no patient record created)."""
    engine = risk_engine()
    if not engine.available():
        raise HTTPException(503, "No production models — train models first (POST /ml/train or scripts/train_all.py)")
    feats = body.features.model_dump(exclude_none=True)
    report = engine.predict(feats, diseases=body.diseases, explain=body.explain)
    persist_predictions(db, report, feats, None, user.id)
    return jsonable(report.to_dict())


@router.post("/predict/explain/{disease}")
def explain(disease: Disease, body: RiskRequest, _: CurrentUser = Depends(require(Perm.predict))):
    loaded = risk_engine()._get(disease)
    if loaded is None:
        raise HTTPException(503, f"No production model for {disease}")
    rm, _card = loaded
    frame = pd.DataFrame([body.features.model_dump(exclude_none=True)])
    from medpredict.ml.explain import explain_patient

    attrs, base = explain_patient(rm, frame, top_k=12)
    return jsonable({"probability": float(rm.predict_proba(frame)[0]), "base_value": base,
                     "shap": [a.to_dict() for a in attrs], "lime": lime_explanation(rm, frame)})
