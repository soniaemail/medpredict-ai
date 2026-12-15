import os
import tempfile
from pathlib import Path

# Isolated, offline test environment — must be set before any medpredict import.
_TMP = Path(tempfile.mkdtemp(prefix="medpredict-test-"))
os.environ.update({
    "MEDPREDICT_ARTIFACTS_DIR": str(_TMP),
    "MEDPREDICT_DATABASE_URL": f"sqlite:///{(_TMP / 'test.db').as_posix()}",
    "MEDPREDICT_LLM_ENABLED": "false",
    "MEDPREDICT_BOOTSTRAP_ADMIN_EMAIL": "admin@test.org",
    "MEDPREDICT_BOOTSTRAP_ADMIN_PASSWORD": "Adm1n!Password#2026",
    "MEDPREDICT_ENV": "test",
    "MLFLOW_DISABLE_AGENT_HINT": "1",
})

import pytest  # noqa: E402

from medpredict.data.synthetic import generate_cohort  # noqa: E402


@pytest.fixture(scope="session")
def cohort():
    return generate_cohort(2500, seed=7)


@pytest.fixture(scope="session")
def trained_models():
    """Small, fast models for every disease (logistic regression, 2-fold CV)."""
    from medpredict.ml.risk import ensure_models

    ensure_models(n=2000, models=["logistic_regression"], cv_folds=2)
    return True
