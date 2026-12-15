"""Canonical clinical feature schema shared by every module.

Each biomarker is mapped to its LOINC code (FHIR interoperability), unit and the
physiologically plausible range used by the cleaning module to flag impossible values.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Feature:
    name: str
    label: str
    unit: str
    low: float | None = None
    high: float | None = None
    loinc: str | None = None
    kind: str = "numeric"  # numeric | categorical | binary


FEATURE_SPECS: tuple[Feature, ...] = (
    Feature("age", "Age", "years", 18, 110),
    Feature("sex", "Sex", "", kind="categorical"),
    Feature("bmi", "Body-mass index", "kg/m²", 12, 70, "39156-5"),
    Feature("systolic_bp", "Systolic BP", "mmHg", 70, 260, "8480-6"),
    Feature("diastolic_bp", "Diastolic BP", "mmHg", 40, 160, "8462-4"),
    Feature("heart_rate", "Heart rate", "bpm", 30, 220, "8867-4"),
    Feature("glucose", "Fasting glucose", "mg/dL", 40, 600, "2345-7"),
    Feature("hba1c", "HbA1c", "%", 3.5, 18, "4548-4"),
    Feature("cholesterol", "Total cholesterol", "mg/dL", 80, 500, "2093-3"),
    Feature("hdl", "HDL cholesterol", "mg/dL", 10, 150, "2085-9"),
    Feature("ldl", "LDL cholesterol", "mg/dL", 20, 400, "18262-6"),
    Feature("triglycerides", "Triglycerides", "mg/dL", 20, 2000, "2571-8"),
    Feature("creatinine", "Serum creatinine", "mg/dL", 0.2, 15, "2160-0"),
    Feature("egfr", "eGFR (CKD-EPI 2021)", "mL/min/1.73m²", 2, 160, "98979-8"),
    Feature("crp", "C-reactive protein", "mg/L", 0, 300, "1988-5"),
    Feature("smoking", "Smoking status", "", kind="categorical"),
    Feature("physical_activity", "Physical activity", "", kind="categorical"),
    Feature("alcohol_units_week", "Alcohol", "units/week", 0, 150),
    Feature("family_history_diabetes", "Family history — diabetes", "", 0, 1, kind="binary"),
    Feature("family_history_cvd", "Family history — CVD", "", 0, 1, kind="binary"),
    Feature("family_history_cancer", "Family history — cancer", "", 0, 1, kind="binary"),
)

SPEC_BY_NAME: dict[str, Feature] = {f.name: f for f in FEATURE_SPECS}
FEATURES: list[str] = [f.name for f in FEATURE_SPECS]
CATEGORICAL_FEATURES: list[str] = [f.name for f in FEATURE_SPECS if f.kind == "categorical"]
NUMERIC_FEATURES: list[str] = [f.name for f in FEATURE_SPECS if f.kind != "categorical"]
LOINC_TO_FEATURE: dict[str, str] = {f.loinc: f.name for f in FEATURE_SPECS if f.loinc}

TARGETS: dict[str, str] = {
    "diabetes": "has_diabetes",
    "cardiovascular": "has_cvd",
    "kidney": "has_ckd",
    "hypertension": "has_hypertension",
    "cancer": "has_cancer",
}

CATEGORY_LEVELS: dict[str, list[str]] = {
    "sex": ["female", "male"],
    "smoking": ["never", "former", "current"],
    "physical_activity": ["low", "moderate", "high"],
}
