import plotly.graph_objects as go
import streamlit as st

from dashboard import ui
from medpredict.data.cleaning import CleaningPipeline, data_quality_profile, detect_outliers

ui.page_header("Data quality & cleaning", "Plausibility rules, outlier detection, imputation and harmonisation — fully audited.", ":material/cleaning_services:")

df = ui.dataset()
prof = data_quality_profile(df)

c = st.columns(4)
c[0].metric("Rows", f"{len(df):,}")
c[1].metric("Missing cells", f"{df.isna().mean().mean():.1%}")
c[2].metric("Implausible values", int(prof.implausible.sum()))
c[3].metric("Duplicate rows", int(df.duplicated().sum()))

left, right = st.columns([3, 2])
with left.container(border=True):
    miss = prof[prof.missing_pct > 0].sort_values("missing_pct")
    fig = go.Figure(go.Bar(x=miss.missing_pct, y=miss.index, orientation="h", marker_color=ui.pal()["series"][0],
                           hovertemplate="%{y}: %{x:.1f}% missing<extra></extra>"))
    fig.update_xaxes(ticksuffix="%")
    ui.chart(ui.style(fig, 360, "Missing values by variable", legend=False))
with right.container(border=True):
    st.markdown("**Column profile**")
    st.dataframe(prof, width="stretch", height=340)

st.markdown("#### Outlier inspection")
num_cols = [c for c in df.select_dtypes("number").columns if not c.startswith(("has_", "cvd_", "family_"))]
col1, col2 = st.columns([1, 3])
var = col1.selectbox("Variable", num_cols, index=num_cols.index("glucose") if "glucose" in num_cols else 0)
method = col1.radio("Method", ["iqr", "modified_zscore", "zscore", "isolation_forest"],
                    format_func={"iqr": "IQR (Tukey)", "modified_zscore": "Modified z-score (MAD)", "zscore": "z-score",
                                 "isolation_forest": "Isolation Forest (multivariate)"}.get)
mask = detect_outliers(df, [var], method)[var]
with col2.container(border=True):
    p = ui.pal()
    fig = go.Figure()
    fig.add_box(x=df.loc[~mask, var], name="Inliers", marker_color=p["series"][0], boxpoints=False)
    fig.add_scatter(x=df.loc[mask, var], y=["Outliers"] * int(mask.sum()), mode="markers", name="Flagged",
                    marker={"color": ui.STATUS["very_high"], "size": 8, "line": {"width": 2, "color": p["surface"]}},
                    hovertemplate=var + " = %{x}<extra>flagged</extra>")
    ui.chart(ui.style(fig, 260, f"{var}: {int(mask.sum())} values flagged"))

st.markdown("#### Run cleaning pipeline")
with st.form("clean"):
    a, b, c3 = st.columns(3)
    om = a.selectbox("Outlier method", ["iqr", "modified_zscore", "zscore", "isolation_forest"])
    oa = b.selectbox("Outlier action", ["nan", "clip", "flag"], format_func={"nan": "Set to missing → impute", "clip": "Winsorise (1–99%)", "flag": "Flag only"}.get)
    imp = c3.selectbox("Imputation", ["median", "mean", "knn", "iterative", "drop"],
                       format_func={"median": "Median", "mean": "Mean", "knn": "k-NN (k=5)", "iterative": "MICE (iterative)", "drop": "Drop rows"}.get)
    go_ = st.form_submit_button("Clean dataset", type="primary", icon=":material/cleaning_services:")
if go_:
    with st.spinner("Cleaning…"):
        cleaned, rep = CleaningPipeline(om, oa, imp).run(df)
    st.session_state.dataset_clean, st.session_state.clean_report = cleaned, rep
if "clean_report" in st.session_state:
    rep = st.session_state.clean_report
    st.success(f"{rep.rows_out:,} rows ready for modelling.", icon=":material/check_circle:")
    for s in rep.steps:
        st.markdown(f"- {s}")
    with st.expander("Implausible values & outliers per variable"):
        st.json({"implausible": rep.implausible_values, "outliers": rep.outliers})
    st.download_button("Download cleaned CSV", st.session_state.dataset_clean.to_csv(index=False).encode(),
                       "medpredict_clean.csv", "text/csv", icon=":material/download:")
