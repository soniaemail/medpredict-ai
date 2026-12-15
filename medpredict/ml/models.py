"""Model zoo. Each entry is a factory so optional libraries are imported only when used.

Available: Random Forest, XGBoost, LightGBM, CatBoost, SVM (RBF), Logistic Regression
(elastic-net), MLP neural network (scikit-learn) and a PyTorch tabular network.
"""

from __future__ import annotations

import importlib.util
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    factory: Callable[[float], Any]  # receives the positive-class weight (imbalance)
    requires: str | None = None
    tree_based: bool = False
    needs_scaling: bool = False

    @property
    def available(self) -> bool:
        return self.requires is None or importlib.util.find_spec(self.requires) is not None


def _logreg(pos_weight: float) -> Any:
    kwargs: dict[str, Any] = {"solver": "saga", "l1_ratio": 0.3, "class_weight": "balanced",
                              "max_iter": 5000, "random_state": 42}
    params = inspect.signature(LogisticRegression).parameters
    if "alpha" in params:  # scikit-learn >= 1.10: alpha = 1 / C, penalty inferred from l1_ratio
        kwargs["alpha"] = 2.0
    else:
        kwargs.update(C=0.5, penalty="elasticnet")
    return LogisticRegression(**kwargs)


def _xgb(pos_weight: float) -> Any:
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.85, colsample_bytree=0.8,
        min_child_weight=3, reg_lambda=1.0, scale_pos_weight=pos_weight, eval_metric="logloss",
        tree_method="hist", n_jobs=-1, random_state=42,
    )


def _lgbm(pos_weight: float) -> Any:
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=400, learning_rate=0.05, num_leaves=24, subsample=0.85, subsample_freq=1,
        colsample_bytree=0.8, scale_pos_weight=pos_weight, random_state=42, n_jobs=-1, verbose=-1,
    )


def _catboost(pos_weight: float) -> Any:
    from catboost import CatBoostClassifier

    return CatBoostClassifier(iterations=500, depth=5, learning_rate=0.05, scale_pos_weight=pos_weight,
                              random_seed=42, verbose=False, allow_writing_files=False)


def _torch_mlp(pos_weight: float) -> Any:
    from medpredict.ml.deep_tabular import TorchTabularClassifier

    return TorchTabularClassifier(hidden=(128, 64), dropout=0.2, epochs=60, pos_weight=pos_weight)


MODEL_ZOO: dict[str, ModelSpec] = {
    "logistic_regression": ModelSpec(
        "logistic_regression", "Logistic Regression (elastic-net)", _logreg, needs_scaling=True,
    ),
    "random_forest": ModelSpec(
        "random_forest", "Random Forest",
        lambda w: RandomForestClassifier(n_estimators=400, max_depth=10, min_samples_leaf=5,
                                         class_weight="balanced_subsample", n_jobs=-1, random_state=42),
        tree_based=True,
    ),
    "xgboost": ModelSpec("xgboost", "XGBoost", _xgb, requires="xgboost", tree_based=True),
    "lightgbm": ModelSpec("lightgbm", "LightGBM", _lgbm, requires="lightgbm", tree_based=True),
    "catboost": ModelSpec("catboost", "CatBoost", _catboost, requires="catboost", tree_based=True),
    "svm": ModelSpec(
        "svm", "SVM (RBF kernel)",
        lambda w: SVC(C=1.0, kernel="rbf", gamma="scale", probability=True, class_weight="balanced", random_state=42),
        needs_scaling=True,
    ),
    "mlp": ModelSpec(
        "mlp", "Neural network (MLP)",
        lambda w: MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3,
                                early_stopping=True, max_iter=400, random_state=42),
        needs_scaling=True,
    ),
    "torch_mlp": ModelSpec("torch_mlp", "Deep neural network (PyTorch)", _torch_mlp, requires="torch", needs_scaling=True),
}


def available_models() -> list[str]:
    return [k for k, s in MODEL_ZOO.items() if s.available]


def make_model(key: str, pos_weight: float = 1.0) -> Any:
    spec = MODEL_ZOO[key]
    if not spec.available:
        raise ImportError(f"Model '{key}' requires the '{spec.requires}' package")
    return spec.factory(pos_weight)
