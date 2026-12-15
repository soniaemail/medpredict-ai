"""Module 8 — Multi-disease risk engine (diabetes, CVD, CKD, hypertension, cancer).

Combines calibrated ML probabilities, per-patient SHAP attributions and guideline-based,
*modifiable-risk-factor* recommendations (ADA 2025, ESC 2021 prevention, KDIGO 2024,
ESH 2023, WHO). Recommendations are decision support, never prescriptions.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from medpredict import DISEASE_LABELS, DISEASES
from medpredict.config import get_settings
from medpredict.ml.explain import explain_patient
from medpredict.ml.pipeline import RiskModel
from medpredict.mlops.tracking import ModelRegistry

log = logging.getLogger(__name__)


def risk_band(p: float) -> str:
    s = get_settings()
    if p >= s.risk_high * 2:
        return "very_high"
    if p >= s.risk_high:
        return "high"
    if p >= s.risk_moderate:
        return "moderate"
    return "low"


@dataclass
class DiseaseRisk:
    disease: str
    label: str
    probability: float
    band: str
    above_threshold: bool
    threshold: float
    model: str
    model_version: int | None
    factors: list[dict[str, Any]] = field(default_factory=list)
    base_rate: float | None = None


@dataclass
class Recommendation:
    category: str
    text: str
    priority: str  # urgent | high | routine
    source: str


@dataclass
class PatientRiskReport:
    risks: list[DiseaseRisk]
    recommendations: list[Recommendation]
    alerts: list[str]
    disclaimer: str = ("Clinical decision support only — probabilities are estimates from a statistical model "
                       "and must be interpreted by a qualified healthcare professional.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "risks": [r.__dict__ for r in self.risks],
            "recommendations": [r.__dict__ for r in self.recommendations],
            "alerts": self.alerts,
            "disclaimer": self.disclaimer,
        }


def guideline_recommendations(p: dict[str, Any]) -> tuple[list[Recommendation], list[str]]:
    """Deterministic, auditable rules on modifiable risk factors + critical-value alerts."""
    rec: list[Recommendation] = []
    alerts: list[str] = []

    def g(k: str) -> float | None:
        v = p.get(k)
        return None if v is None or (isinstance(v, float) and pd.isna(v)) else v

    hba1c, glucose, sbp, dbp = g("hba1c"), g("glucose"), g("systolic_bp"), g("diastolic_bp")
    ldl, egfr, bmi, crp = g("ldl"), g("egfr"), g("bmi"), g("crp")

    if hba1c is not None and hba1c >= 6.5 or glucose is not None and glucose >= 126:
        rec.append(Recommendation("Glycaemia", "Values in the diabetic range: confirm with a repeat HbA1c/fasting glucose and refer for diabetes work-up.", "high", "ADA Standards of Care 2025"))
    elif hba1c is not None and hba1c >= 5.7 or glucose is not None and glucose >= 100:
        rec.append(Recommendation("Glycaemia", "Prediabetes range: structured lifestyle programme (≥7% weight loss, 150 min/week activity); re-test yearly.", "routine", "ADA / DPP trial"))
    if sbp is not None and (sbp >= 180 or (dbp or 0) >= 120):
        alerts.append(f"Severe blood pressure ({sbp:.0f}/{dbp or 0:.0f} mmHg) — assess for hypertensive emergency.")
    elif sbp is not None and (sbp >= 140 or (dbp or 0) >= 90):
        rec.append(Recommendation("Blood pressure", "Elevated office BP: confirm with home or ambulatory monitoring (ABPM) before diagnosis.", "high", "ESH 2023"))
    if ldl is not None and ldl >= 190:
        rec.append(Recommendation("Lipids", "LDL ≥190 mg/dL: evaluate for familial hypercholesterolaemia; lipid-lowering therapy discussion.", "high", "ESC/EAS 2019"))
    elif ldl is not None and ldl >= 130:
        rec.append(Recommendation("Lipids", "Raised LDL: dietary intervention and 10-year CV risk-based statin discussion (SCORE2).", "routine", "ESC 2021 prevention"))
    if egfr is not None and egfr < 15:
        alerts.append(f"eGFR {egfr:.0f} mL/min/1.73m² (G5) — urgent nephrology referral.")
    elif egfr is not None and egfr < 60:
        rec.append(Recommendation("Kidney", "eGFR <60: repeat in 3 months, add urine albumin-to-creatinine ratio (UACR) to stage CKD.", "high", "KDIGO 2024"))
    if p.get("smoking") == "current":
        rec.append(Recommendation("Lifestyle", "Current smoker: offer brief intervention + pharmacotherapy (varenicline/NRT); strongest modifiable CVD & cancer factor.", "high", "WHO / ESC"))
    if bmi is not None and bmi >= 30:
        rec.append(Recommendation("Weight", f"BMI {bmi:.1f} (obesity): multidisciplinary weight-management referral.", "routine", "WHO"))
    if p.get("physical_activity") == "low":
        rec.append(Recommendation("Lifestyle", "Low activity: aim for ≥150 min/week moderate aerobic + 2 days resistance training.", "routine", "WHO 2020"))
    if (g("alcohol_units_week") or 0) > 14:
        rec.append(Recommendation("Lifestyle", "Alcohol above low-risk limits: brief alcohol intervention (AUDIT-C).", "routine", "WHO"))
    if crp is not None and crp > 10:
        rec.append(Recommendation("Inflammation", "CRP >10 mg/L suggests acute inflammation/infection; repeat before using for CV risk.", "routine", "AHA/CDC"))
    if glucose is not None and glucose >= 300:
        alerts.append(f"Glucose {glucose:.0f} mg/dL — check ketones / hyperosmolar state.")
    return rec, alerts


class RiskEngine:
    """Thread-safe lazy loader of the production model for each disease."""

    def __init__(self, registry: ModelRegistry | None = None):
        self.registry = registry or ModelRegistry()
        self._cache: dict[str, tuple[RiskModel, dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def _get(self, disease: str) -> tuple[RiskModel, dict[str, Any]] | None:
        with self._lock:
            if disease not in self._cache:
                try:
                    self._cache[disease] = self.registry.load(disease)
                except FileNotFoundError:
                    return None
            return self._cache[disease]

    def reload(self) -> None:
        with self._lock:
            self._cache.clear()

    def available(self) -> list[str]:
        return [d for d in DISEASES if self.registry.resolve(d) is not None]

    def predict(self, patient: dict[str, Any], diseases: list[str] | None = None, explain: bool = True) -> PatientRiskReport:
        frame = pd.DataFrame([patient])
        risks: list[DiseaseRisk] = []
        for disease in diseases or list(DISEASES):
            loaded = self._get(disease)
            if loaded is None:
                continue
            rm, card = loaded
            prob = float(rm.predict_proba(frame)[0])
            factors, base = ([], None)
            if explain:
                try:
                    attrs, base = explain_patient(rm, frame)
                    factors = [a.to_dict() for a in attrs]
                except Exception as exc:  # explanation must never block a prediction
                    log.warning("Explanation failed for %s: %s", disease, exc)
            risks.append(DiseaseRisk(disease, DISEASE_LABELS[disease], prob, risk_band(prob), prob >= rm.threshold,
                                     rm.threshold, rm.algorithm, card.get("version"), factors, base))
        recs, alerts = guideline_recommendations(patient)
        return PatientRiskReport(sorted(risks, key=lambda r: -r.probability), recs, alerts)


def ensure_models(n: int = 6000, models: list[str] | None = None, cv_folds: int = 3) -> list[str]:
    """Bootstrap: train any missing disease model on a synthetic cohort (first run / demo / CI)."""
    from medpredict.data.synthetic import generate_cohort
    from medpredict.ml.pipeline import train_disease_model

    registry = ModelRegistry()
    missing = [d for d in DISEASES if registry.resolve(d) is None]
    if missing:
        df = generate_cohort(n)
        for d in missing:
            log.info("Training bootstrap model for %s", d)
            train_disease_model(df, d, models=models or ["logistic_regression", "lightgbm", "random_forest"], cv_folds=cv_folds)
    return missing
