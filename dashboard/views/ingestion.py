import json

import pandas as pd
import streamlit as st

from dashboard import ui
from medpredict.data.ingestion import FHIRClient, ehr_long_to_wide, load_file, load_sql
from medpredict.data.synthetic import generate_cohort

ui.page_header("Data ingestion", "CSV · Excel · JSON / FHIR Bundle · PostgreSQL · FHIR REST API · EHR (EAV) exports", ":material/upload_file:")


def activate(df: pd.DataFrame, name: str, report=None) -> None:
    st.session_state.dataset = df
    st.session_state.dataset_name = name
    st.session_state.pop("dataset_clean", None)
    st.success(f"Active dataset: **{name}** — {len(df):,} rows × {df.shape[1]} columns", icon=":material/check_circle:")
    if report is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Recognised clinical features", len(report.recognised_features))
        c2.metric("Schema coverage", f"{report.coverage:.0%}")
        c3.metric("Unmapped columns", len(report.unknown_columns))
        for w in report.warnings:
            st.warning(w)


tabs = st.tabs([":material/description: Files", ":material/science: Synthetic cohort", ":material/storage: PostgreSQL",
                ":material/local_hospital: FHIR API", ":material/table_rows: EHR export"])

with tabs[0]:
    up = st.file_uploader("Upload CSV, TSV, Excel, JSON (incl. FHIR R4 Bundle) or Parquet",
                          type=["csv", "tsv", "txt", "xlsx", "xls", "json", "ndjson", "parquet"])
    if up is not None:
        try:
            df, rep = load_file(up.getvalue(), up.name)
            activate(df, up.name, rep)
        except Exception as exc:
            st.error(f"Could not read file: {exc}")

with tabs[1]:
    c1, c2, c3 = st.columns(3)
    n = c1.number_input("Patients", 500, 100_000, 5000, step=500)
    seed = c2.number_input("Random seed", 0, 9999, 42)
    miss = c3.slider("Missing-value rate", 0.0, 0.2, 0.04, 0.01)
    st.caption("Latent structural equations reproduce published risk-factor directions (FINDRISC, Framingham, KDIGO); "
               "CKD-EPI 2021 eGFR; Weibull time-to-CVD with administrative censoring.")
    if st.button("Generate cohort", type="primary", icon=":material/auto_awesome:"):
        activate(generate_cohort(int(n), int(seed), missing_rate=miss), f"Synthetic cohort (n={int(n):,})")

with tabs[2]:
    url = st.text_input("SQLAlchemy URL", placeholder="postgresql+psycopg://user:***@host:5432/clinical", type="password")
    sql = st.text_area("Read-only SELECT query", "SELECT * FROM patient_features LIMIT 10000")
    if st.button("Run query", icon=":material/play_arrow:") and url:
        try:
            df, rep = load_sql(sql, url)
            activate(df, "PostgreSQL query", rep)
        except Exception as exc:
            st.error(f"Query failed: {exc}")

with tabs[3]:
    st.caption("Any HL7 FHIR R4 server (e.g. HAPI public test server, Azure Health Data Services, AWS HealthLake). "
               "Patients + LOINC-coded Observations are flattened to one row per patient.")
    base = st.text_input("FHIR base URL", "https://hapi.fhir.org/baseR4")
    token = st.text_input("Bearer token (SMART on FHIR, optional)", type="password")
    maxp = st.slider("Max patients", 5, 200, 20)
    if st.button("Fetch cohort", icon=":material/cloud_download:"):
        try:
            with st.spinner("Querying FHIR server…"):
                df, rep = FHIRClient(base, token or None).fetch_cohort(maxp)
            activate(df, f"FHIR: {base}", rep)
        except Exception as exc:
            st.error(f"FHIR request failed: {exc}")

with tabs[4]:
    st.caption("Long / Entity-Attribute-Value extracts (Epic Clarity, OMOP `measurement`, LIS exports): "
               "one row per (patient, code, value, timestamp). LOINC codes are mapped automatically.")
    up2 = st.file_uploader("EAV file", type=["csv", "xlsx", "parquet"], key="eav")
    mapping = st.text_area("Extra code mapping (JSON)", '{"GLU": "glucose", "A1C": "hba1c"}')
    if up2 is not None:
        try:
            long_df, _ = load_file(up2.getvalue(), up2.name)
            wide = ehr_long_to_wide(long_df, code_map=json.loads(mapping or "{}"))
            df, rep = load_file(wide.to_csv(index=False).encode(), "ehr.csv")
            activate(df, f"EHR export: {up2.name}", rep)
        except Exception as exc:
            st.error(f"Could not pivot EHR export: {exc}")

st.markdown("#### Preview")
st.dataframe(ui.dataset().head(200), width="stretch", height=320)
