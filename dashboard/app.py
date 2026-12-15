"""MedPredict AI — Streamlit dashboard entry point.

    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

st.set_page_config(page_title="MedPredict AI", page_icon=":material/monitor_heart:", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; max-width: 1400px;}
      [data-testid="stMetricValue"] {font-weight: 650;}
      [data-testid="stSidebarNav"] a span {font-size: 0.92rem;}
      h2 {letter-spacing: -0.01em;}
    </style>
    """,
    unsafe_allow_html=True,
)

V = "views"
pages = {
    "Overview": [st.Page(f"{V}/home.py", title="Clinical overview", icon=":material/dashboard:", default=True)],
    "Data": [
        st.Page(f"{V}/ingestion.py", title="Data ingestion", icon=":material/upload_file:"),
        st.Page(f"{V}/cleaning.py", title="Data quality & cleaning", icon=":material/cleaning_services:"),
    ],
    "Analytics": [st.Page(f"{V}/statistics.py", title="Statistical analysis", icon=":material/query_stats:")],
    "Predictive AI": [
        st.Page(f"{V}/ml_lab.py", title="Machine learning lab", icon=":material/model_training:"),
        st.Page(f"{V}/risk.py", title="Risk prediction", icon=":material/vital_signs:"),
        st.Page(f"{V}/explainability.py", title="Explainable AI", icon=":material/psychology_alt:"),
        st.Page(f"{V}/imaging.py", title="Medical imaging", icon=":material/radiology:"),
    ],
    "Generative AI": [
        st.Page(f"{V}/rag.py", title="PubMed evidence (RAG)", icon=":material/menu_book:"),
        st.Page(f"{V}/assistant.py", title="Medical assistant", icon=":material/forum:"),
    ],
    "Operations": [
        st.Page(f"{V}/monitoring.py", title="Patient monitoring", icon=":material/monitor_heart:"),
        st.Page(f"{V}/mlops.py", title="MLOps & governance", icon=":material/hub:"),
    ],
}

with st.sidebar:
    st.markdown("### :material/monitor_heart: MedPredict AI")
    st.caption("Early Disease Detection Platform")

nav = st.navigation(pages)

with st.sidebar:
    st.divider()
    name = st.session_state.get("dataset_name", "Synthetic cohort (n=5,000)")
    st.caption(f":material/database: **Active dataset**  \n{name}")
    st.caption(":material/contrast: Light / dark theme: ⋮ menu → Settings")

nav.run()
