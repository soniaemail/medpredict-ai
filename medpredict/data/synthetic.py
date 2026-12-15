"""Synthetic, clinically-plausible patient cohort generator.

No real patient data ships with the project (RGPD/HIPAA). This generator produces a
cohort whose biomarkers and outcomes follow published risk-factor directions
(Framingham / FINDRISC / KDIGO-style relationships) through latent structural
equations, so that models, statistics and XAI behave realistically.

Outcomes are *simulated 10-year incident disease*; CVD additionally carries
time-to-event data (months) for Kaplan–Meier / Cox analyses.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ckd_epi_2021(creatinine: np.ndarray, age: np.ndarray, female: np.ndarray) -> np.ndarray:
    """Race-free CKD-EPI 2021 creatinine equation (mL/min/1.73 m²)."""
    kappa = np.where(female, 0.7, 0.9)
    alpha = np.where(female, -0.241, -0.302)
    ratio = creatinine / kappa
    egfr = (
        142
        * np.minimum(ratio, 1) ** alpha
        * np.maximum(ratio, 1) ** -1.200
        * 0.9938**age
        * np.where(female, 1.012, 1.0)
    )
    return egfr


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_cohort(
    n: int = 5000,
    seed: int = 42,
    missing_rate: float = 0.04,
    outlier_rate: float = 0.004,
) -> pd.DataFrame:
    """Generate ``n`` synthetic patients with labs, lifestyle, outcomes and survival data."""
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(54, 14, n), 18, 95).round()
    female = rng.random(n) < 0.52
    smoking = rng.choice(["never", "former", "current"], n, p=[0.55, 0.27, 0.18])
    activity = rng.choice(["low", "moderate", "high"], n, p=[0.38, 0.42, 0.20])
    act_score = pd.Series(activity).map({"low": 0, "moderate": 1, "high": 2}).to_numpy()
    current = smoking == "current"
    former = smoking == "former"
    fam_diab = (rng.random(n) < 0.25).astype(int)
    fam_cvd = (rng.random(n) < 0.22).astype(int)
    fam_cancer = (rng.random(n) < 0.18).astype(int)
    alcohol = np.clip(rng.gamma(1.3, 4.5, n) * np.where(female, 0.7, 1.0), 0, 80).round(1)

    bmi = np.clip(rng.normal(27.2, 4.8, n) + 0.03 * (age - 50) - 0.9 * act_score, 15, 60)

    # Metabolic latent -> glycaemia
    metabolic = 0.12 * (bmi - 27) + 0.015 * (age - 50) + 0.45 * fam_diab - 0.25 * act_score
    metabolic += rng.normal(0, 0.6, n)
    hba1c = np.clip(5.45 + 0.42 * metabolic + rng.normal(0, 0.25, n), 4.0, 14.0)
    glucose = np.clip(92 + 14 * metabolic + 6 * (hba1c - 5.5) + rng.normal(0, 8, n), 55, 400)

    # Haemodynamics
    systolic = 117 + 0.45 * (age - 50) + 0.9 * (bmi - 27) + 5 * current + 0.15 * alcohol - 2 * act_score
    systolic = np.clip(systolic + rng.normal(0, 13, n), 85, 230)
    diastolic = np.clip(0.48 * systolic + 15 + rng.normal(0, 7, n), 45, 140)
    heart_rate = np.clip(74 - 3 * act_score + 3 * current + rng.normal(0, 9, n), 42, 140)

    # Lipids (Friedewald for LDL)
    triglycerides = np.clip(np.exp(rng.normal(4.8, 0.38, n) + 0.025 * (bmi - 27) + 0.1 * metabolic), 35, 900)
    hdl = np.clip(51 - 0.6 * (bmi - 27) + 7 * female + 3 * act_score - 2 * current + rng.normal(0, 10, n), 18, 120)
    cholesterol = np.clip(198 + 0.45 * (age - 50) + rng.normal(0, 34, n), 110, 380)
    ldl = np.clip(cholesterol - hdl - triglycerides / 5, 30, 300)

    crp = np.clip(np.exp(rng.normal(0.6, 0.85, n) + 0.05 * (bmi - 27) + 0.35 * current), 0.1, 120)

    # Outcomes ---------------------------------------------------------------
    diab_lp = -2.6 + 3.2 * (hba1c - 5.7) + 0.05 * (bmi - 27) + 0.5 * fam_diab + 0.012 * (age - 50)
    has_diabetes = (rng.random(n) < _sigmoid(diab_lp)).astype(int)

    htn_lp = -0.7 + 0.065 * (systolic - 130) + 0.04 * (diastolic - 80) + 0.02 * (age - 50) + 0.04 * (bmi - 27)
    has_htn = (rng.random(n) < _sigmoid(htn_lp)).astype(int)

    creatinine = np.where(female, 0.72, 0.93) * np.exp(rng.normal(0, 0.16, n))
    # Kidney function declines with age and with the *latent* metabolic / haemodynamic load
    # (not with the outcome labels themselves, which would leak the target).
    creatinine *= 1 + 0.005 * np.maximum(age - 45, 0) + 0.04 * np.maximum(metabolic, 0) + 0.002 * np.maximum(systolic - 130, 0)
    creatinine = np.clip(creatinine, 0.35, 9.0)
    egfr = np.clip(ckd_epi_2021(creatinine, age, female), 4, 150)
    ckd_lp = -2.4 - 0.075 * (egfr - 75) + 0.9 * has_diabetes + 0.55 * has_htn + 0.01 * (age - 60)
    has_ckd = (rng.random(n) < _sigmoid(ckd_lp)).astype(int)

    cvd_lp = (
        0.065 * (age - 55) + 0.85 * current + 0.35 * former + 0.011 * (ldl - 130)
        - 0.02 * (hdl - 50) + 0.022 * (systolic - 130) + 0.65 * has_diabetes
        + 0.45 * fam_cvd + 0.45 * (~female) + 0.012 * crp - 0.15 * act_score
    )
    # Weibull time-to-event (months) with administrative censoring at 24–120 months
    u = rng.random(n)
    shape, base_scale = 1.35, 420.0
    event_time = base_scale * (-np.log(u) / np.exp(cvd_lp)) ** (1 / shape)
    censor_time = rng.uniform(24, 120, n)
    cvd_event = (event_time <= censor_time).astype(int)
    followup = np.minimum(event_time, censor_time).round(1)

    cancer_lp = (
        -3.5 + 0.055 * (age - 55) + 0.95 * current + 0.35 * former + 0.75 * fam_cancer
        + 0.03 * (bmi - 27) + 0.018 * alcohol + 0.015 * crp
    )
    has_cancer = (rng.random(n) < _sigmoid(cancer_lp)).astype(int)

    df = pd.DataFrame(
        {
            "patient_id": [f"P{i:06d}" for i in range(1, n + 1)],
            "age": age.astype(int),
            "sex": np.where(female, "female", "male"),
            "bmi": bmi.round(1),
            "systolic_bp": systolic.round(),
            "diastolic_bp": diastolic.round(),
            "heart_rate": heart_rate.round(),
            "glucose": glucose.round(),
            "hba1c": hba1c.round(1),
            "cholesterol": cholesterol.round(),
            "hdl": hdl.round(),
            "ldl": ldl.round(),
            "triglycerides": triglycerides.round(),
            "creatinine": creatinine.round(2),
            "egfr": egfr.round(1),
            "crp": crp.round(1),
            "smoking": smoking,
            "physical_activity": activity,
            "alcohol_units_week": alcohol,
            "family_history_diabetes": fam_diab,
            "family_history_cvd": fam_cvd,
            "family_history_cancer": fam_cancer,
            "has_diabetes": has_diabetes,
            "has_cvd": cvd_event,
            "has_ckd": has_ckd,
            "has_hypertension": has_htn,
            "has_cancer": has_cancer,
            "followup_months": followup,
            "cvd_event": cvd_event,
        }
    )

    # Real-world messiness: MCAR missing labs + data-entry outliers
    labs = ["bmi", "glucose", "hba1c", "cholesterol", "hdl", "ldl", "triglycerides", "creatinine", "crp", "heart_rate"]
    if missing_rate > 0:
        for col in labs:
            mask = rng.random(n) < missing_rate * rng.uniform(0.5, 1.5)
            df.loc[mask, col] = np.nan
    if outlier_rate > 0:
        for col, factor in (("glucose", 10), ("bmi", 10), ("cholesterol", 10), ("systolic_bp", 3)):
            mask = rng.random(n) < outlier_rate
            df.loc[mask, col] = df.loc[mask, col] * factor  # unit / typing errors
    return df


def simulate_vitals(patient_id: str, hours: int = 72, seed: int | None = None, deteriorating: bool = False) -> pd.DataFrame:
    """Hourly remote-monitoring stream (HR, SBP, SpO2, glucose, temperature) for one patient."""
    rng = np.random.default_rng(seed if seed is not None else abs(hash(patient_id)) % 2**32)
    t = pd.date_range(end=pd.Timestamp.now().floor("h"), periods=hours, freq="h")
    circadian = np.sin(np.linspace(0, hours / 24 * 2 * np.pi, hours))
    drift = np.linspace(0, 1, hours) if deteriorating else np.zeros(hours)
    df = pd.DataFrame(
        {
            "timestamp": t,
            "patient_id": patient_id,
            "heart_rate": 72 + 6 * circadian + 28 * drift + rng.normal(0, 4, hours),
            "systolic_bp": 124 + 5 * circadian + 30 * drift + rng.normal(0, 6, hours),
            "spo2": np.clip(97.5 - 5 * drift + rng.normal(0, 0.7, hours), 80, 100),
            "glucose": 105 + 25 * np.clip(np.sin(np.linspace(0, hours / 8 * np.pi, hours)), 0, None) + rng.normal(0, 8, hours),
            "temperature": 36.8 + 0.2 * circadian + 1.4 * drift + rng.normal(0, 0.12, hours),
        }
    )
    return df.round(1)
