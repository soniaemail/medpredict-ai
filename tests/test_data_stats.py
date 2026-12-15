import json

import numpy as np
import pandas as pd

from medpredict.data.cleaning import CleaningPipeline, build_preprocessor, detect_outliers, plausibility_mask
from medpredict.data.ingestion import ehr_long_to_wide, fhir_bundle_to_frame, load_file
from medpredict.data.synthetic import ckd_epi_2021, simulate_vitals
from medpredict.stats import analysis as st


def test_cohort_shape_and_labels(cohort):
    assert len(cohort) == 2500
    for col in ("has_diabetes", "has_cvd", "has_ckd", "has_hypertension", "has_cancer"):
        assert 0.02 < cohort[col].mean() < 0.5
    assert cohort.isna().sum().sum() > 0  # realistic missingness is injected


def test_ckd_epi_reference_value():
    # 50-year-old female, creatinine 0.7 mg/dL → ~ 105 mL/min/1.73m² (CKD-EPI 2021)
    v = ckd_epi_2021(np.array([0.7]), np.array([50]), np.array([True]))[0]
    assert 100 < v < 110


def test_cleaning_removes_impossible_values(cohort):
    assert plausibility_mask(cohort).values.sum() > 0
    clean, rep = CleaningPipeline().run(cohort)
    assert plausibility_mask(clean).values.sum() == 0
    assert clean.select_dtypes("number").isna().sum().sum() == 0
    assert rep.rows_out == len(clean)


def test_outlier_methods(cohort):
    for method in ("iqr", "zscore", "modified_zscore", "isolation_forest"):
        mask = detect_outliers(cohort, ["glucose", "bmi"], method)
        assert mask.shape == (len(cohort), 2)


def test_preprocessor_handles_missing_and_categories(cohort):
    prep = build_preprocessor(["age", "bmi"], ["sex", "smoking"])
    out = prep.fit_transform(cohort[["age", "bmi", "sex", "smoking"]])
    assert not np.isnan(out).any()


def test_csv_ingestion_normalises_aliases():
    csv = b"Patient ID,Age,Gender,SBP,A1c\n1,54,male,140,6.1\n2,61,female,128,5.6\n"
    df, rep = load_file(csv, "export.csv")
    assert {"age", "sex", "systolic_bp", "hba1c"} <= set(df.columns)
    assert "hba1c" in rep.recognised_features


def test_fhir_bundle_parsing():
    bundle = {"resourceType": "Bundle", "entry": [
        {"resource": {"resourceType": "Patient", "id": "p1", "gender": "female", "birthDate": "1970-01-01"}},
        {"resource": {"resourceType": "Observation", "subject": {"reference": "Patient/p1"}, "effectiveDateTime": "2026-01-01",
                      "code": {"coding": [{"system": "http://loinc.org", "code": "4548-4"}]}, "valueQuantity": {"value": 6.8}}},
        {"resource": {"resourceType": "Observation", "subject": {"reference": "Patient/p1"}, "effectiveDateTime": "2026-02-01",
                      "code": {"coding": [{"system": "http://loinc.org", "code": "85354-9"}]},
                      "component": [{"code": {"coding": [{"system": "http://loinc.org", "code": "8480-6"}]}, "valueQuantity": {"value": 150}},
                                    {"code": {"coding": [{"system": "http://loinc.org", "code": "8462-4"}]}, "valueQuantity": {"value": 95}}]}},
    ]}
    df = fhir_bundle_to_frame(bundle)
    row = df.iloc[0]
    assert row.hba1c == 6.8 and row.systolic_bp == 150 and row.diastolic_bp == 95 and row.sex == "female"
    df2, _ = load_file(json.dumps(bundle).encode(), "bundle.json")
    assert len(df2) == 1


def test_ehr_long_to_wide_takes_latest():
    long = pd.DataFrame({"patient_id": [1, 1, 2], "code": ["4548-4", "4548-4", "2345-7"], "value": [6.0, 7.0, 99],
                         "timestamp": ["2025-01-01", "2026-01-01", "2026-01-01"]})
    wide = ehr_long_to_wide(long)
    assert wide.set_index("patient_id").loc[1, "hba1c"] == 7.0


def test_vitals_stream():
    v = simulate_vitals("P1", hours=48, deteriorating=True, seed=1)
    assert len(v) == 48 and v.heart_rate.iloc[-6:].mean() > v.heart_rate.iloc[:6].mean()


def test_statistics_suite(cohort):
    clean, _ = CleaningPipeline().run(cohort)
    assert {"mean", "skewness", "normality_p"} <= set(st.descriptive_statistics(clean, ["age", "bmi"]).columns)
    r, q = st.correlation_matrix(clean, ["age", "systolic_bp", "bmi"])
    assert r.loc["age", "systolic_bp"] > 0 and q.loc["age", "systolic_bp"] < 0.05
    res = st.compare_groups(clean, "hba1c", "has_diabetes")
    assert res.p_value < 1e-5
    assert st.compare_groups(clean, "smoking", "has_cvd").test in ("Chi-square", "Fisher exact")
    a = st.anova(clean, "systolic_bp", "physical_activity")
    assert 0 <= a["eta_squared"] < 1 and len(a["tukey_hsd"]) == 3
    lr = st.logistic_regression(clean, "has_cvd", ["age", "sex", "smoking"])
    assert lr["table"].loc["smoking_current", "odds_ratio"] > 1  # reference = never smoker
    ols = st.linear_regression(clean, "systolic_bp", ["age", "bmi"])
    assert ols["r2"] > 0
    km = st.kaplan_meier(clean, "followup_months", "cvd_event", "smoking")
    assert km["logrank"]["p_value"] < 0.05 and set(km["curves"]) == {"current", "former", "never"}
    cox = st.cox_regression(clean, "followup_months", "cvd_event", ["age", "sex", "ldl"])
    assert cox["table"].loc["age", "hazard_ratio"] > 1 and cox["concordance"] > 0.6
    t1 = st.table_one(clean, "has_diabetes", ["age", "bmi", "sex"])
    assert "q_value_fdr" in t1
