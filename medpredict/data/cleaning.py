"""Module 2 — Data cleaning: plausibility checks, outliers, missing values, scaling, encoding.

Two layers:
* :class:`CleaningPipeline` — dataset-level, auditable cleaning producing a :class:`CleaningReport`
  (used by the dashboard and the ``/datasets/{id}/clean`` endpoint).
* :func:`build_preprocessor` — a leakage-safe scikit-learn ``ColumnTransformer`` fitted *inside*
  model pipelines / cross-validation folds (imputation, scaling, encoding).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (registers IterativeImputer)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

from medpredict.data.schema import CATEGORY_LEVELS, SPEC_BY_NAME

OutlierMethod = Literal["iqr", "zscore", "modified_zscore", "isolation_forest"]
OutlierAction = Literal["flag", "nan", "clip"]
Imputation = Literal["median", "mean", "knn", "iterative", "drop"]
Scaling = Literal["standard", "minmax", "robust", "none"]
Encoding = Literal["onehot", "ordinal"]


@dataclass
class CleaningReport:
    rows_in: int
    rows_out: int = 0
    duplicates_removed: int = 0
    implausible_values: dict[str, int] = field(default_factory=dict)
    outliers: dict[str, int] = field(default_factory=dict)
    missing_before: dict[str, float] = field(default_factory=dict)
    missing_after: dict[str, float] = field(default_factory=dict)
    imputation: str = ""
    steps: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


# --- Outlier detection ----------------------------------------------------------

def detect_outliers(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    method: OutlierMethod = "iqr",
    threshold: float | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Return a boolean mask (same shape as ``df[columns]``) — True where a value is an outlier."""
    cols = columns or df.select_dtypes("number").columns.tolist()
    x = df[cols].astype(float)
    if method == "iqr":
        k = threshold or 1.5
        q1, q3 = x.quantile(0.25), x.quantile(0.75)
        iqr = q3 - q1
        return (x < q1 - k * iqr) | (x > q3 + k * iqr)
    if method == "zscore":
        k = threshold or 3.0
        return ((x - x.mean()) / x.std(ddof=0)).abs() > k
    if method == "modified_zscore":  # Iglewicz & Hoaglin, robust to heavy tails
        k = threshold or 3.5
        med = x.median()
        mad = (x - med).abs().median().replace(0, np.nan)
        return (0.6745 * (x - med) / mad).abs() > k
    if method == "isolation_forest":  # multivariate: flags whole rows
        filled = x.fillna(x.median())
        iso = IsolationForest(contamination=threshold or "auto", random_state=random_state)
        row_flag = iso.fit_predict(filled) == -1
        return pd.DataFrame(np.repeat(row_flag[:, None], len(cols), axis=1), index=df.index, columns=cols)
    raise ValueError(f"Unknown outlier method {method}")


def plausibility_mask(df: pd.DataFrame) -> pd.DataFrame:
    """Flag physiologically impossible values using the clinical ranges of the schema."""
    out = pd.DataFrame(False, index=df.index, columns=df.columns)
    for col in df.columns:
        spec = SPEC_BY_NAME.get(col)
        if spec is None or spec.kind == "categorical" or spec.low is None:
            continue
        v = pd.to_numeric(df[col], errors="coerce")
        out[col] = (v < spec.low) | (v > spec.high)
    return out


# --- Dataset-level pipeline -------------------------------------------------------

class CleaningPipeline:
    """Auditable cleaning: dedupe → coerce types → plausibility → outliers → missing → harmonise categories."""

    def __init__(
        self,
        outlier_method: OutlierMethod = "iqr",
        outlier_action: OutlierAction = "nan",
        imputation: Imputation = "median",
        max_missing_col: float = 0.6,
        exclude: tuple[str, ...] = ("patient_id",),
    ):
        self.outlier_method = outlier_method
        self.outlier_action = outlier_action
        self.imputation = imputation
        self.max_missing_col = max_missing_col
        self.exclude = exclude

    def run(self, df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
        rep = CleaningReport(rows_in=len(df))
        d = df.copy()

        before = len(d)
        d = d.drop_duplicates()
        rep.duplicates_removed = before - len(d)
        rep.steps.append(f"Removed {rep.duplicates_removed} duplicate rows")

        # Harmonise categorical spellings (e.g. 'M', 'Male', 'homme')
        d = harmonise_categories(d)
        protected = [c for c in d.columns if c.startswith(("has_", "cvd_", "followup")) or c in self.exclude]
        numeric = [c for c in d.select_dtypes("number").columns if c not in protected]
        rep.missing_before = d[numeric].isna().mean().round(4).to_dict()

        # 1) Physiologically implausible -> NaN (always: they are errors, not rare patients)
        implausible = plausibility_mask(d[numeric])
        rep.implausible_values = {k: int(v) for k, v in implausible.sum().items() if v}
        d[numeric] = d[numeric].mask(implausible)
        rep.steps.append(f"Set {int(implausible.values.sum())} physiologically implausible values to missing")

        # 2) Statistical outliers on continuous features
        continuous = [c for c in numeric if SPEC_BY_NAME.get(c) is None or SPEC_BY_NAME[c].kind == "numeric"]
        mask = detect_outliers(d, continuous, self.outlier_method)
        rep.outliers = {k: int(v) for k, v in mask.sum().items() if v}
        if self.outlier_action == "nan":
            d[continuous] = d[continuous].mask(mask)
        elif self.outlier_action == "clip":
            lo, hi = d[continuous].quantile(0.01), d[continuous].quantile(0.99)
            d[continuous] = d[continuous].clip(lo, hi, axis=1)
        else:
            d["outlier_flag"] = mask.any(axis=1).astype(int)
        rep.steps.append(f"Outliers ({self.outlier_method}) → {self.outlier_action}: {int(mask.values.sum())} values")

        # 3) Drop columns that are mostly empty
        too_sparse = [c for c in numeric if d[c].isna().mean() > self.max_missing_col]
        if too_sparse:
            d = d.drop(columns=too_sparse)
            numeric = [c for c in numeric if c not in too_sparse]
            rep.steps.append(f"Dropped sparse columns: {too_sparse}")

        # 4) Imputation
        d = impute(d, numeric, self.imputation)
        rep.imputation = self.imputation
        rep.steps.append(f"Imputed missing values with '{self.imputation}'")
        rep.missing_after = d[numeric].isna().mean().round(4).to_dict()
        rep.rows_out = len(d)
        return d, rep


def harmonise_categories(df: pd.DataFrame) -> pd.DataFrame:
    synonyms = {
        "sex": {"m": "male", "h": "male", "homme": "male", "man": "male", "f": "female", "femme": "female", "woman": "female"},
        "smoking": {"no": "never", "non": "never", "0": "never", "ex": "former", "past": "former", "yes": "current", "1": "current"},
        "physical_activity": {"sedentary": "low", "medium": "moderate", "active": "high"},
    }
    d = df.copy()
    for col, mapping in synonyms.items():
        if col in d:
            s = d[col].astype("string").str.strip().str.lower()
            d[col] = s.replace(mapping)
            d.loc[~d[col].isin(CATEGORY_LEVELS[col]), col] = pd.NA
    return d


def impute(df: pd.DataFrame, numeric: list[str], strategy: Imputation = "median") -> pd.DataFrame:
    d = df.copy()
    if strategy == "drop":
        return d.dropna(subset=numeric)
    if strategy in ("median", "mean"):
        d[numeric] = d[numeric].fillna(getattr(d[numeric], strategy)())
    elif strategy == "knn":
        d[numeric] = KNNImputer(n_neighbors=5).fit_transform(d[numeric])
    elif strategy == "iterative":  # MICE-style
        d[numeric] = IterativeImputer(max_iter=10, random_state=42).fit_transform(d[numeric])
    for col in CATEGORY_LEVELS:
        if col in d and d[col].isna().any():
            d[col] = d[col].fillna(d[col].mode().iloc[0])
    return d


# --- Model-time preprocessing (fitted inside CV folds) ---------------------------

_SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


def build_preprocessor(
    numeric: list[str],
    categorical: list[str],
    scaling: Scaling = "standard",
    imputation: Imputation = "median",
    encoding: Encoding = "onehot",
) -> ColumnTransformer:
    if imputation == "knn":
        num_imputer = KNNImputer(n_neighbors=5)
    elif imputation == "iterative":
        num_imputer = IterativeImputer(max_iter=10, random_state=42)
    else:
        num_imputer = SimpleImputer(strategy="mean" if imputation == "mean" else "median", add_indicator=True)
    num_steps: list = [("impute", num_imputer)]
    if scaling != "none":
        num_steps.append(("scale", _SCALERS[scaling]()))

    cats = [CATEGORY_LEVELS.get(c, "auto") for c in categorical]
    if encoding == "onehot":
        enc = OneHotEncoder(categories=cats if all(isinstance(c, list) for c in cats) else "auto",
                            handle_unknown="ignore", sparse_output=False, drop="if_binary")
    else:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", enc)])

    return ColumnTransformer(
        [("num", Pipeline(num_steps), numeric), ("cat", cat_pipe, categorical)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def data_quality_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Column-level quality profile (type, missing %, unique, implausible count, IQR outliers)."""
    num = df.select_dtypes("number")
    implausible = plausibility_mask(df).sum()
    outl = detect_outliers(df, num.columns.tolist(), "iqr").sum() if not num.empty else pd.Series(dtype=int)
    prof = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing_pct": (df.isna().mean() * 100).round(2),
            "unique": df.nunique(),
            "implausible": implausible.reindex(df.columns).fillna(0).astype(int),
            "iqr_outliers": outl.reindex(df.columns).fillna(0).astype(int),
        }
    )
    return prof
