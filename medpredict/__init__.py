"""MedPredict AI — core library (data, statistics, ML, imaging, GenAI, MLOps).

The library is framework-agnostic: the FastAPI backend and the Streamlit dashboard
are thin layers on top of it. Heavy optional dependencies (PyTorch, XGBoost, SHAP,
MLflow, Anthropic) are imported lazily so the core runs on a minimal install.

Disclaimer: research & clinical-decision-support software. Not a certified medical
device (EU MDR / FDA SaMD); outputs must be reviewed by a qualified clinician.
"""

__version__ = "1.0.0"

DISEASES: tuple[str, ...] = ("diabetes", "cardiovascular", "kidney", "hypertension", "cancer")

DISEASE_LABELS: dict[str, str] = {
    "diabetes": "Type 2 diabetes",
    "cardiovascular": "Cardiovascular disease",
    "kidney": "Chronic kidney disease",
    "hypertension": "Hypertension",
    "cancer": "Cancer (any site)",
}
