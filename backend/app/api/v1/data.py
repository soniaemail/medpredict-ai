"""Datasets (ingestion + cleaning with lineage) and statistical analytics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.api.deps import CurrentUser, require
from backend.app.core.security import Perm
from backend.app.db.base import get_db
from backend.app.db.models import Dataset
from backend.app.schemas import CleanRequest, DatasetOut, GroupTestRequest, RegressionRequest, SurvivalRequest
from backend.app.services import load_dataset, save_dataset
from medpredict.data.cleaning import CleaningPipeline, data_quality_profile
from medpredict.data.ingestion import MAX_UPLOAD_BYTES, load_file
from medpredict.data.synthetic import generate_cohort
from medpredict.stats import analysis as st

router = APIRouter(tags=["data & analytics"])


def jsonable(obj: Any) -> Any:
    """DataFrames / numpy → JSON-safe structures (NaN/inf → null)."""
    if isinstance(obj, pd.DataFrame):
        return jsonable(obj.reset_index().to_dict(orient="records"))
    if isinstance(obj, pd.Series):
        return jsonable(obj.to_dict())
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if math.isnan(obj) or math.isinf(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _get(db: Session, dataset_id: str) -> tuple[Dataset, pd.DataFrame]:
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise HTTPException(404, "Dataset not found")
    return ds, load_dataset(ds)


def _check_cols(df: pd.DataFrame, *cols: str) -> None:
    missing = [c for c in cols if c and c not in df.columns]
    if missing:
        raise HTTPException(422, f"Unknown column(s): {missing}")


# --- Datasets ------------------------------------------------------------------------------

@router.post("/datasets/upload", response_model=DatasetOut, status_code=201)
async def upload(file: UploadFile = File(...), db: Session = Depends(get_db), user: CurrentUser = Depends(require(Perm.datasets))):
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    try:
        df, rep = load_file(raw, file.filename or "upload.csv")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return save_dataset(db, df, file.filename or "upload", f"upload:{file.filename}", user.id, report=rep.__dict__)


@router.post("/datasets/synthetic", response_model=DatasetOut, status_code=201)
def synthetic(n: int = 5000, seed: int = 42, db: Session = Depends(get_db), user: CurrentUser = Depends(require(Perm.datasets))):
    if not 100 <= n <= 200_000:
        raise HTTPException(422, "n must be in [100, 200000]")
    return save_dataset(db, generate_cohort(n, seed), f"synthetic-{n}", "synthetic", user.id)


@router.get("/datasets", response_model=list[DatasetOut])
def list_datasets(db: Session = Depends(get_db), _: CurrentUser = Depends(require(Perm.analytics))):
    return list(db.scalars(select(Dataset).order_by(Dataset.created_at.desc())))


@router.get("/datasets/{dataset_id}/profile")
def profile(dataset_id: str, db: Session = Depends(get_db), _: CurrentUser = Depends(require(Perm.analytics))):
    _, df = _get(db, dataset_id)
    return jsonable({"profile": data_quality_profile(df), "preview": df.head(20)})


@router.post("/datasets/{dataset_id}/clean", response_model=DatasetOut, status_code=201)
def clean(dataset_id: str, body: CleanRequest, db: Session = Depends(get_db), user: CurrentUser = Depends(require(Perm.datasets))):
    ds, df = _get(db, dataset_id)
    cleaned, rep = CleaningPipeline(body.outlier_method, body.outlier_action, body.imputation).run(df)
    return save_dataset(db, cleaned, f"{ds.name}-clean", f"clean:{ds.id}", user.id, parent_id=ds.id,
                        status="cleaned", report=jsonable(rep.to_dict()))


# --- Analytics -----------------------------------------------------------------------------

@router.get("/analytics/{dataset_id}/descriptive")
def descriptive(dataset_id: str, db: Session = Depends(get_db), _: CurrentUser = Depends(require(Perm.analytics))):
    return jsonable(st.descriptive_statistics(_get(db, dataset_id)[1]))


@router.get("/analytics/{dataset_id}/correlation")
def correlation(dataset_id: str, method: str = "spearman", db: Session = Depends(get_db), _: CurrentUser = Depends(require(Perm.analytics))):
    if method not in ("pearson", "spearman", "kendall"):
        raise HTTPException(422, "method must be pearson | spearman | kendall")
    r, p = st.correlation_matrix(_get(db, dataset_id)[1], method=method)
    return jsonable({"r": r.to_dict(), "q_fdr": p.to_dict()})


@router.post("/analytics/{dataset_id}/compare")
def compare(dataset_id: str, body: GroupTestRequest, db: Session = Depends(get_db), _: CurrentUser = Depends(require(Perm.analytics))):
    df = _get(db, dataset_id)[1]
    _check_cols(df, body.variable, body.group)
    return jsonable(st.compare_groups(df, body.variable, body.group).__dict__)


@router.post("/analytics/{dataset_id}/anova")
def anova(dataset_id: str, body: GroupTestRequest, db: Session = Depends(get_db), _: CurrentUser = Depends(require(Perm.analytics))):
    df = _get(db, dataset_id)[1]
    _check_cols(df, body.variable, body.group)
    return jsonable(st.anova(df, body.variable, body.group))


@router.post("/analytics/{dataset_id}/regression/{kind}")
def regression(dataset_id: str, kind: str, body: RegressionRequest, db: Session = Depends(get_db),
               _: CurrentUser = Depends(require(Perm.analytics))):
    df = _get(db, dataset_id)[1]
    _check_cols(df, body.outcome, *body.predictors)
    fn = {"logistic": st.logistic_regression, "linear": st.linear_regression}.get(kind)
    if fn is None:
        raise HTTPException(404, "kind must be logistic | linear")
    return jsonable(fn(df, body.outcome, body.predictors))


@router.post("/analytics/{dataset_id}/survival/kaplan-meier")
def km(dataset_id: str, body: SurvivalRequest, db: Session = Depends(get_db), _: CurrentUser = Depends(require(Perm.analytics))):
    df = _get(db, dataset_id)[1]
    _check_cols(df, body.duration, body.event, body.group or "")
    return jsonable(st.kaplan_meier(df, body.duration, body.event, body.group))


@router.post("/analytics/{dataset_id}/survival/cox")
def cox(dataset_id: str, body: SurvivalRequest, db: Session = Depends(get_db), _: CurrentUser = Depends(require(Perm.analytics))):
    df = _get(db, dataset_id)[1]
    _check_cols(df, body.duration, body.event, *body.covariates)
    if not body.covariates:
        raise HTTPException(422, "covariates required")
    return jsonable(st.cox_regression(df, body.duration, body.event, body.covariates))
