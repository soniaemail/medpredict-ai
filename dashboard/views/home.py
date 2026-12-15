import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import ui
from medpredict import DISEASE_LABELS, DISEASES
from medpredict.data.schema import TARGETS

ui.page_header("Clinical overview", "Population risk profile, model performance and open alerts at a glance.", ":material/dashboard:")

df = ui.dataset()
engine = ui.risk_engine()
reg = ui.registry()

# --- KPI row -----------------------------------------------------------------------------------
cards = st.columns(5)
with cards[0].container(border=True):
    st.metric("Patients in cohort", f"{len(df):,}")
SHORT = {"diabetes": "Diabetes", "cardiovascular": "CVD", "kidney": "CKD", "hypertension": "Hypertension"}
for col, d in zip(cards[1:], SHORT, strict=True):
    t = TARGETS[d]
    if t in df:
        with col.container(border=True):
            st.metric(f"{SHORT[d]} prevalence", f"{df[t].mean():.1%}", help=DISEASE_LABELS[d])

# --- Prevalence by age band (one chart per measure; no dual axis) --------------------------------
left, right = st.columns([3, 2])
with left.container(border=True):
    bands = pd.cut(df["age"], [17, 30, 40, 50, 60, 70, 80, 120], labels=["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"])
    fig = go.Figure()
    for d in DISEASES:
        if TARGETS[d] in df:
            rate = df.groupby(bands, observed=True)[TARGETS[d]].mean()
            fig.add_scatter(x=rate.index.astype(str), y=rate.values, mode="lines+markers", name=DISEASE_LABELS[d],
                            line={"color": ui.disease_color(d), "width": 2}, marker={"size": 8},
                            hovertemplate="%{x}: %{y:.1%}<extra>" + DISEASE_LABELS[d] + "</extra>")
    fig.update_yaxes(tickformat=".0%", title=None)
    chart_title = "Disease prevalence rises with age"
    ui.chart(ui.style(fig, 360, chart_title, hovermode="x unified"))

with right.container(border=True):
    models = pd.DataFrame(reg.list_models())
    st.markdown("**Production models**")
    if models.empty:
        st.info("No models registered yet.")
    else:
        prod = models[models.aliases.apply(lambda a: "production" in a)].copy()
        prod["Condition"] = prod.name.map(DISEASE_LABELS)
        prod["ROC-AUC"] = prod.metrics.apply(lambda m: m.get("roc_auc"))
        prod["Sensitivity"] = prod.metrics.apply(lambda m: m.get("sensitivity"))
        prod["Model"] = prod.algorithm.str.replace("_", " ").str.replace("logistic regression", "LogReg") + " v" + prod.version.astype(str)
        st.dataframe(
            prod[["Condition", "Model", "ROC-AUC", "Sensitivity"]],
            hide_index=True, width="stretch",
            column_config={
                "ROC-AUC": st.column_config.NumberColumn("AUC", format="%.3f"),
                "Sensitivity": st.column_config.NumberColumn("Sens.", format="%.2f"),
            },
        )
        st.caption("Held-out test set · calibrated probabilities · threshold = Youden J on calibration split.")

# --- Population risk stratification ------------------------------------------------------------
st.markdown("#### Population risk stratification")
sample = ui.clean_dataset().sample(min(1500, len(df)), random_state=0)


@st.cache_data(show_spinner="Scoring population…")
def score(_sample: pd.DataFrame, key: int) -> pd.DataFrame:
    from medpredict.ml.risk import risk_band

    out = {}
    for d in engine.available():
        rm, _ = engine._get(d)
        p = rm.predict_proba(_sample)
        out[d] = pd.Series(p).map(risk_band).value_counts(normalize=True)
    return pd.DataFrame(out).reindex(["low", "moderate", "high", "very_high"]).fillna(0)


strat = score(sample, len(sample))
fig = go.Figure()
for band in ["low", "moderate", "high", "very_high"]:
    fig.add_bar(y=[DISEASE_LABELS[d] for d in strat.columns], x=strat.loc[band].values, name=ui.BAND_LABEL[band],
                orientation="h", marker_color=ui.STATUS[band],
                hovertemplate="%{y}<br>" + ui.BAND_LABEL[band] + ": %{x:.1%}<extra></extra>")
fig.update_layout(barmode="stack")
fig.update_xaxes(tickformat=".0%", range=[0, 1])
with st.container(border=True):
    ui.chart(ui.style(fig, 300, "Share of patients per risk band (sample of 1,500)"))
    st.caption("Bands: low < 10% · moderate 10–20% · high 20–40% · very high ≥ 40% estimated 10-year risk.")

ui.disclaimer()
