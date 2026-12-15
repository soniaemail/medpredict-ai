"""Training pipeline: leakage-safe preprocessing, model benchmarking with stratified CV,
probability calibration, clinical threshold selection, bootstrap CIs, subgroup fairness
audit, MLflow tracking and registry promotion.

Data split: train 64% (fit) · calibration 16% (isotonic/Platt + Youden threshold) · test 20%.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from medpredict import DISEASE_LABELS
from medpredict.data.cleaning import build_preprocessor
from medpredict.data.schema import CATEGORICAL_FEATURES, FEATURES, TARGETS
from medpredict.ml.models import MODEL_ZOO, available_models, make_model
from medpredict.mlops.tracking import ExperimentTracker, ModelRegistry

log = logging.getLogger(__name__)


@dataclass
class RiskModel:
    """Deployable artefact: calibrated classifier + raw pipeline (for XAI) + metadata."""

    disease: str
    algorithm: str
    calibrated: Any
    pipeline: Pipeline
    features: list[str]
    threshold: float
    background: pd.DataFrame  # small reference sample for SHAP / LIME
    metrics: dict[str, Any] = field(default_factory=dict)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.calibrated.predict_proba(self._align(X))[:, 1]

    def _align(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for f in self.features:
            if f not in X:
                X[f] = np.nan
        return X[self.features]

    @property
    def transformed_feature_names(self) -> list[str]:
        return list(self.pipeline.named_steps["prep"].get_feature_names_out())


@dataclass
class TrainingResult:
    disease: str
    best_model: str
    leaderboard: pd.DataFrame
    test_metrics: dict[str, Any]
    curves: dict[str, Any]
    subgroups: pd.DataFrame
    risk_model: RiskModel
    version: int | None = None
    run_id: str | None = None


# --- Metrics -----------------------------------------------------------------------

def clinical_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    ppv = tp / (tp + fp) if tp + fp else 0.0
    npv = tn / (tn + fn) if tn + fn else 0.0
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "ppv": float(ppv),
        "npv": float(npv),
        "f1": float(2 * ppv * sens / (ppv + sens)) if ppv + sens else 0.0,
        "threshold": float(threshold),
        "prevalence": float(np.mean(y)),
    }


def bootstrap_ci(y: np.ndarray, p: np.ndarray, metric=roc_auc_score, n: int = 500, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            scores.append(metric(y[idx], p[idx]))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    return float(np.clip(thr[np.argmax(tpr - fpr)], 1e-4, 0.9999))


def net_benefit(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
    """Decision-curve analysis (Vickers & Elkin): model vs treat-all vs treat-none."""
    n, prev = len(y), y.mean()
    rows = []
    for t in thresholds:
        pred = p >= t
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        w = t / (1 - t)
        rows.append({"threshold": t, "model": tp / n - fp / n * w, "treat_all": prev - (1 - prev) * w, "treat_none": 0.0})
    return pd.DataFrame(rows)


def subgroup_audit(df: pd.DataFrame, y: np.ndarray, p: np.ndarray, threshold: float) -> pd.DataFrame:
    """Fairness audit: discrimination & sensitivity across sex and age bands."""
    groups = {
        "sex": df["sex"].astype(str).to_numpy() if "sex" in df else None,
        "age_band": pd.cut(df["age"], [0, 40, 60, 75, 120], labels=["<40", "40-59", "60-74", "75+"]).astype(str).to_numpy()
        if "age" in df else None,
    }
    rows = []
    for gname, g in groups.items():
        if g is None:
            continue
        for level in np.unique(g):
            m = g == level
            if m.sum() < 30 or len(np.unique(y[m])) < 2:
                continue
            cm = clinical_metrics(y[m], p[m], threshold)
            rows.append({"attribute": gname, "group": level, "n": int(m.sum()), "roc_auc": cm["roc_auc"],
                         "sensitivity": cm["sensitivity"], "specificity": cm["specificity"], "prevalence": cm["prevalence"]})
    return pd.DataFrame(rows)


# --- Training ------------------------------------------------------------------------

def _pipeline(model_key: str, numeric: list[str], categorical: list[str], pos_weight: float) -> Pipeline:
    spec = MODEL_ZOO[model_key]
    prep = build_preprocessor(numeric, categorical, scaling="standard" if spec.needs_scaling else "none")
    return Pipeline([("prep", prep), ("model", make_model(model_key, pos_weight))])


def _calibrate(pipe: Pipeline, X: pd.DataFrame, y: np.ndarray) -> Any:
    method = "isotonic" if len(y) >= 1000 else "sigmoid"
    try:
        from sklearn.frozen import FrozenEstimator

        return CalibratedClassifierCV(FrozenEstimator(pipe), method=method).fit(X, y)
    except ImportError:  # scikit-learn < 1.6
        return CalibratedClassifierCV(pipe, method=method, cv="prefit").fit(X, y)


def train_disease_model(
    df: pd.DataFrame,
    disease: str,
    models: list[str] | None = None,
    cv_folds: int = 5,
    register: bool = True,
    tracker: ExperimentTracker | None = None,
    random_state: int = 42,
) -> TrainingResult:
    target = TARGETS[disease]
    data = df.dropna(subset=[target]).reset_index(drop=True)
    features = [f for f in FEATURES if f in data.columns]
    categorical = [f for f in CATEGORICAL_FEATURES if f in features]
    numeric = [f for f in features if f not in categorical]
    X, y = data[features], data[target].astype(int).to_numpy()

    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=random_state)
    X_train, X_cal, y_train, y_cal = train_test_split(X_tmp, y_tmp, test_size=0.2, stratify=y_tmp, random_state=random_state)
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    candidates = [m for m in (models or available_models()) if m in available_models()]
    cv = StratifiedKFold(cv_folds, shuffle=True, random_state=random_state)
    rows = []
    for key in candidates:
        t0 = time.perf_counter()
        scores = cross_validate(
            _pipeline(key, numeric, categorical, pos_weight), X_train, y_train, cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision", "brier": "neg_brier_score"}, n_jobs=1,
        )
        rows.append({
            "model": key, "label": MODEL_ZOO[key].label,
            "cv_roc_auc": scores["test_roc_auc"].mean(), "cv_roc_auc_sd": scores["test_roc_auc"].std(),
            "cv_pr_auc": scores["test_pr_auc"].mean(), "cv_brier": -scores["test_brier"].mean(),
            "fit_seconds": time.perf_counter() - t0,
        })
        log.info("%s/%s CV AUC=%.3f", disease, key, rows[-1]["cv_roc_auc"])
    leaderboard = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False).reset_index(drop=True)
    best = leaderboard.iloc[0]["model"]

    tracker = tracker or ExperimentTracker()
    with tracker.run(f"{disease}-{best}", tags={"disease": disease, "algorithm": best}) as run:
        pipe = _pipeline(best, numeric, categorical, pos_weight).fit(X_train, y_train)
        calibrated = _calibrate(pipe, X_cal, y_cal)
        threshold = youden_threshold(y_cal, calibrated.predict_proba(X_cal)[:, 1])

        p_test = calibrated.predict_proba(X_test)[:, 1]
        test = clinical_metrics(y_test, p_test, threshold)
        test["roc_auc_ci"] = bootstrap_ci(y_test, p_test)
        fpr, tpr, _ = roc_curve(y_test, p_test)
        prec, rec, _ = precision_recall_curve(y_test, p_test)
        frac_pos, mean_pred = calibration_curve(y_test, p_test, n_bins=10, strategy="quantile")
        curves = {
            "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
            "pr": {"precision": prec.tolist(), "recall": rec.tolist()},
            "calibration": {"observed": frac_pos.tolist(), "predicted": mean_pred.tolist()},
            "decision_curve": net_benefit(y_test, p_test, np.linspace(0.02, 0.6, 30)).to_dict("list"),
            "confusion": confusion_matrix(y_test, (p_test >= threshold).astype(int)).tolist(),
        }
        subgroups = subgroup_audit(X_test.reset_index(drop=True), y_test, p_test, threshold)

        run.params.update({"disease": disease, "algorithm": best, "n_train": len(y_train), "n_cal": len(y_cal),
                           "n_test": len(y_test), "features": ",".join(features), "pos_weight": round(pos_weight, 3)})
        run.metrics.update({f"test_{k}": v for k, v in test.items() if isinstance(v, float)})
        for _, r in leaderboard.iterrows():
            run.metrics[f"cv_auc_{r['model']}"] = float(r["cv_roc_auc"])

    risk_model = RiskModel(
        disease=disease, algorithm=best, calibrated=calibrated, pipeline=pipe, features=features,
        threshold=threshold, background=X_train.sample(min(200, len(X_train)), random_state=random_state),
        metrics=test,
    )
    result = TrainingResult(disease, best, leaderboard, test, curves, subgroups, risk_model, run_id=run.run_id)

    if register:
        data_hash = hashlib.sha256(pd.util.hash_pandas_object(X, index=False).values.tobytes()).hexdigest()[:16]
        card = {
            "disease": disease, "label": DISEASE_LABELS[disease], "algorithm": best, "features": features,
            "threshold": threshold, "test_metrics": test, "leaderboard": leaderboard.to_dict("records"),
            "subgroups": subgroups.to_dict("records"), "data_fingerprint": data_hash, "mlflow_run_id": run.run_id,
            "intended_use": "Clinical decision support for early risk stratification of adults (18+). "
                            "Not a diagnostic device; must be interpreted by a qualified clinician.",
            "limitations": "Trained on synthetic data unless retrained on an institutional cohort; "
                           "requires local validation and recalibration before clinical use.",
        }
        result.version = ModelRegistry().register(disease, risk_model, card)
    return result


def train_all(df: pd.DataFrame, models: list[str] | None = None, cv_folds: int = 5) -> dict[str, TrainingResult]:
    return {d: train_disease_model(df, d, models=models, cv_folds=cv_folds) for d in TARGETS}
