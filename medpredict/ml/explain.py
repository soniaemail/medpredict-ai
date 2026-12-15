"""Module 6 — Explainable AI.

* Global: permutation importance (model-agnostic, on calibrated probabilities) and mean |SHAP|.
* Local: SHAP (TreeExplainer for tree ensembles, permutation explainer otherwise),
  LIME with clinically readable rules in raw units, and an occlusion fallback.

SHAP values are computed in the transformed (one-hot / imputed) space and aggregated
back to the original clinical features, so a clinician sees "smoking" rather than
"smoking_current" + "missingindicator_…". Attributions explain the uncalibrated model;
calibration is monotonic, so direction and ranking are preserved.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from medpredict.data.schema import CATEGORY_LEVELS, SPEC_BY_NAME
from medpredict.ml.models import MODEL_ZOO
from medpredict.ml.pipeline import RiskModel

HAS_SHAP = importlib.util.find_spec("shap") is not None
HAS_LIME = importlib.util.find_spec("lime") is not None


@dataclass
class Attribution:
    feature: str
    label: str
    value: object
    contribution: float  # signed, probability units

    def to_dict(self) -> dict:
        return {"feature": self.feature, "label": self.label, "value": self.value, "contribution": self.contribution}


def _raw_feature_of(name: str, raw: list[str]) -> str:
    if name in raw:
        return name
    if name.startswith("missingindicator_"):
        return name.removeprefix("missingindicator_")
    matches = [f for f in raw if name.startswith(f + "_")]
    return max(matches, key=len) if matches else name


def _aggregate(values: np.ndarray, tnames: list[str], raw: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(values, columns=tnames)
    groups = [_raw_feature_of(n, raw) for n in tnames]
    return df.T.groupby(groups, sort=False).sum().T.reindex(columns=raw, fill_value=0.0)


# --- Global ---------------------------------------------------------------------------

def permutation_importances(rm: RiskModel, X: pd.DataFrame, y: np.ndarray, n_repeats: int = 5, seed: int = 0) -> pd.DataFrame:
    """Model-agnostic global importance: mean drop in ROC-AUC when a feature is shuffled."""
    rng = np.random.default_rng(seed)
    Xa = rm._align(X).reset_index(drop=True)
    baseline = roc_auc_score(y, rm.predict_proba(Xa))
    rows = []
    for f in rm.features:
        drops = []
        for _ in range(n_repeats):
            shuffled = Xa.copy()
            shuffled[f] = rng.permutation(shuffled[f].to_numpy())
            drops.append(baseline - roc_auc_score(y, rm.predict_proba(shuffled)))
        rows.append({"feature": f, "importance": float(np.mean(drops)), "std": float(np.std(drops)),
                     "label": SPEC_BY_NAME[f].label if f in SPEC_BY_NAME else f})
    return pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)


def shap_values(rm: RiskModel, X: pd.DataFrame, max_background: int = 100) -> tuple[pd.DataFrame, float]:
    """Return (SHAP values per raw feature [rows × features], base value) in probability units."""
    if not HAS_SHAP:
        return occlusion_values(rm, X), float(rm.predict_proba(rm.background).mean())
    import shap

    prep = rm.pipeline.named_steps["prep"]
    model = rm.pipeline.named_steps["model"]
    tnames = rm.transformed_feature_names
    Z = np.asarray(prep.transform(rm._align(X)), dtype=float)
    bg = np.asarray(prep.transform(rm.background), dtype=float)[:max_background]

    def proba(z: np.ndarray) -> np.ndarray:
        return model.predict_proba(z)[:, 1]

    values: np.ndarray | None = None
    base = float(proba(bg).mean())
    if MODEL_ZOO[rm.algorithm].tree_based:
        try:
            expl = shap.TreeExplainer(model, data=bg, model_output="probability", feature_perturbation="interventional")
            sv = expl.shap_values(Z, check_additivity=False)
            sv = sv[1] if isinstance(sv, list) else sv
            values = sv[..., 1] if sv.ndim == 3 else sv
            ev = expl.expected_value
            base = float(np.atleast_1d(ev)[-1])
        except Exception:
            values = None
    if values is None:
        expl = shap.Explainer(proba, shap.maskers.Independent(bg, max_samples=max_background), algorithm="permutation")
        values = expl(Z, max_evals=max(2 * Z.shape[1] + 1, 200)).values
    return _aggregate(values, tnames, rm.features), base


def occlusion_values(rm: RiskModel, X: pd.DataFrame, n_ref: int = 50) -> pd.DataFrame:
    """Model-agnostic fallback: Δp when a feature is replaced by reference-population values."""
    X = rm._align(X).reset_index(drop=True)
    ref = rm.background.sample(min(n_ref, len(rm.background)), random_state=0).reset_index(drop=True)
    base = rm.predict_proba(X)
    out = np.zeros((len(X), len(rm.features)))
    for j, f in enumerate(rm.features):
        deltas = []
        for i in range(len(X)):
            rep = pd.concat([X.iloc[[i]]] * len(ref), ignore_index=True)
            rep[f] = ref[f].to_numpy()
            deltas.append(base[i] - rm.predict_proba(rep).mean())
        out[:, j] = deltas
    return pd.DataFrame(out, columns=rm.features)


def global_shap_importance(rm: RiskModel, X: pd.DataFrame, n: int = 200) -> pd.DataFrame:
    sample = X.sample(min(n, len(X)), random_state=0)
    sv, _ = shap_values(rm, sample)
    imp = sv.abs().mean().sort_values(ascending=False)
    return pd.DataFrame({"feature": imp.index, "mean_abs_shap": imp.values,
                         "label": [SPEC_BY_NAME[f].label if f in SPEC_BY_NAME else f for f in imp.index]})


# --- Local -------------------------------------------------------------------------------

def explain_patient(rm: RiskModel, patient: pd.DataFrame, top_k: int = 8) -> tuple[list[Attribution], float]:
    sv, base = shap_values(rm, patient)
    row = rm._align(patient).iloc[0]
    contrib = sv.iloc[0].sort_values(key=np.abs, ascending=False).head(top_k)
    attrs = [
        Attribution(f, SPEC_BY_NAME[f].label if f in SPEC_BY_NAME else f,
                    None if pd.isna(row[f]) else (row[f].item() if hasattr(row[f], "item") else row[f]), float(c))
        for f, c in contrib.items()
    ]
    return attrs, base


def lime_explanation(rm: RiskModel, patient: pd.DataFrame, num_features: int = 8) -> list[dict]:
    """LIME in raw clinical units (e.g. 'hba1c > 5.90') — categorical features integer-encoded."""
    if not HAS_LIME:
        raise ImportError("lime is not installed")
    from lime.lime_tabular import LimeTabularExplainer

    feats = rm.features
    cat_idx = [i for i, f in enumerate(feats) if f in CATEGORY_LEVELS]
    cat_names = {i: CATEGORY_LEVELS[feats[i]] for i in cat_idx}

    def encode(df: pd.DataFrame) -> np.ndarray:
        d = df[feats].copy()
        for i in cat_idx:
            f = feats[i]
            d[f] = d[f].map({v: k for k, v in enumerate(CATEGORY_LEVELS[f])})
        return d.astype(float).fillna(d.astype(float).median()).fillna(0).to_numpy()

    def decode(arr: np.ndarray) -> pd.DataFrame:
        d = pd.DataFrame(arr, columns=feats)
        for i in cat_idx:
            f = feats[i]
            d[f] = d[f].round().clip(0, len(CATEGORY_LEVELS[f]) - 1).astype(int).map(dict(enumerate(CATEGORY_LEVELS[f])))
        return d

    bg = encode(rm.background)
    explainer = LimeTabularExplainer(bg, feature_names=feats, categorical_features=cat_idx, categorical_names=cat_names,
                                     class_names=["low", "high"], mode="classification", random_state=0)

    def predict_fn(arr: np.ndarray) -> np.ndarray:
        p = rm.predict_proba(decode(arr))
        return np.column_stack([1 - p, p])

    exp = explainer.explain_instance(encode(rm._align(patient))[0], predict_fn, num_features=num_features, num_samples=2000)
    return [{"rule": rule, "weight": float(w)} for rule, w in exp.as_list()]
