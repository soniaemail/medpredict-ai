import json

import numpy as np
import pytest

from medpredict.ml.explain import explain_patient, lime_explanation, permutation_importances
from medpredict.ml.models import available_models, make_model
from medpredict.ml.pipeline import clinical_metrics, net_benefit, train_disease_model, youden_threshold
from medpredict.ml.risk import RiskEngine, guideline_recommendations, risk_band
from medpredict.mlops.tracking import ModelRegistry


def test_model_zoo_core_models_available():
    av = available_models()
    for m in ("logistic_regression", "random_forest", "svm", "mlp"):
        assert m in av
        assert hasattr(make_model(m), "fit")


def test_metrics_helpers():
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.1, 0.4, 0.8, 0.7, 0.2, 0.35])
    m = clinical_metrics(y, p, 0.5)
    assert m["roc_auc"] > 0.8 and 0 <= m["sensitivity"] <= 1
    assert 0 < youden_threshold(y, p) < 1
    assert {"model", "treat_all"} <= set(net_benefit(y, p, np.array([0.1, 0.2])).columns)


@pytest.fixture(scope="module")
def trained(cohort):
    return train_disease_model(cohort, "diabetes", models=["logistic_regression", "random_forest"], cv_folds=2)


def test_training_and_registry(trained, cohort):
    assert trained.best_model in ("logistic_regression", "random_forest")
    assert trained.test_metrics["roc_auc"] > 0.7
    lo, hi = trained.test_metrics["roc_auc_ci"]
    assert lo <= trained.test_metrics["roc_auc"] <= hi
    assert not trained.subgroups.empty
    rm, card = ModelRegistry().load("diabetes", trained.version)
    assert card["algorithm"] == trained.best_model
    p = rm.predict_proba(cohort.head(10))
    assert ((p >= 0) & (p <= 1)).all()


def test_registry_detects_tampering(trained):
    reg = ModelRegistry()
    path = reg.root / "diabetes" / f"v{trained.version}" / "card.json"
    original = path.read_text()
    card = json.loads(original)
    card["sha256"] = "0" * 64
    path.write_text(json.dumps(card))
    try:
        with pytest.raises(RuntimeError):
            reg.load("diabetes", trained.version)
    finally:
        path.write_text(original)


def test_explanations(trained, cohort):
    rm = trained.risk_model
    attrs, base = explain_patient(rm, cohort.iloc[[3]])
    assert attrs and 0 <= base <= 1
    sample = cohort.dropna(subset=["has_diabetes"]).sample(300, random_state=0)
    imp = permutation_importances(rm, sample, sample.has_diabetes.to_numpy(), n_repeats=2)
    assert imp.iloc[0].feature in ("hba1c", "glucose", "bmi")
    rules = lime_explanation(rm, cohort.iloc[[3]], num_features=5)
    assert len(rules) == 5 and all("rule" in r for r in rules)


def test_guidelines_and_bands():
    recs, alerts = guideline_recommendations({"hba1c": 6.9, "systolic_bp": 185, "diastolic_bp": 100, "egfr": 45, "smoking": "current"})
    cats = {r.category for r in recs}
    assert {"Glycaemia", "Kidney", "Lifestyle"} <= cats and alerts
    assert risk_band(0.05) == "low" and risk_band(0.5) == "very_high"


def test_risk_engine_end_to_end(trained_models, cohort):
    rep = RiskEngine().predict(cohort.iloc[0].to_dict())
    assert len(rep.risks) == 5
    assert all(0 <= r.probability <= 1 for r in rep.risks)
    assert rep.risks == sorted(rep.risks, key=lambda r: -r.probability)
