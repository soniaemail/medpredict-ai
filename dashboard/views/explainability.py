import plotly.graph_objects as go
import streamlit as st

from dashboard import ui
from medpredict import DISEASE_LABELS
from medpredict.data.schema import TARGETS
from medpredict.ml.explain import (
    global_shap_importance,
    lime_explanation,
    permutation_importances,
    shap_values,
)

ui.page_header("Explainable AI", "Global and local explanations: permutation importance, SHAP, LIME and feature attribution.", ":material/psychology_alt:")

engine = ui.risk_engine()
disease = st.selectbox("Model", engine.available(), format_func=DISEASE_LABELS.get)
rm, card = engine._get(disease)
df = ui.dataset()
p = ui.pal()
target = TARGETS[disease]


@st.cache_data(show_spinner="Computing global explanations…")
def global_expl(disease: str, version: int, n: int, dataset_name: str):
    sample = df.dropna(subset=[target]).sample(min(n, len(df)), random_state=0) if target in df else df.sample(min(n, len(df)), random_state=0)
    perm = permutation_importances(rm, sample, sample[target].to_numpy(), n_repeats=3) if target in sample else None
    shap_imp = global_shap_importance(rm, sample, n=min(250, n))
    sv, _ = shap_values(rm, sample.head(250))
    return perm, shap_imp, sv, sample.head(250)


perm, shap_imp, sv, sample = global_expl(disease, card["version"], 800, st.session_state.get("dataset_name", "default"))

st.markdown(f"#### Global — {DISEASE_LABELS[disease]} ({card['algorithm']} v{card['version']})")
a, b = st.columns(2)
with a.container(border=True):
    top = shap_imp.head(12).iloc[::-1]
    fig = go.Figure(go.Bar(x=top.mean_abs_shap, y=top.label, orientation="h", marker_color=p["series"][0],
                           hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_xaxes(title="mean |SHAP| (probability)")
    ui.chart(ui.style(fig, 420, "SHAP feature importance", legend=False))
with b.container(border=True):
    if perm is not None:
        top = perm.head(12).iloc[::-1]
        fig = go.Figure(go.Bar(x=top.importance, y=top.label, orientation="h", marker_color=p["series"][2],
                               error_x={"type": "data", "array": top["std"], "color": p["muted"]},
                               hovertemplate="%{y}: ΔAUC %{x:.3f}<extra></extra>"))
        fig.update_xaxes(title="Drop in ROC-AUC when shuffled")
        ui.chart(ui.style(fig, 420, "Permutation importance", legend=False))

with st.container(border=True):
    feat = st.selectbox("SHAP dependence — feature", [f for f in shap_imp.feature if f in sample and sample[f].dtype.kind in "fi"][:12])
    fig = go.Figure(go.Scatter(
        x=sample[feat], y=sv[feat], mode="markers",
        marker={"size": 8, "color": sv[feat], "colorscale": ui.diverging(), "cmid": 0, "line": {"width": 1, "color": p["surface"]},
                "colorbar": {"title": "SHAP"}},
        hovertemplate=feat + " = %{x}<br>SHAP %{y:+.3f}<extra></extra>"))
    fig.add_hline(y=0, line_color=p["muted"], line_dash="dot")
    fig.update_xaxes(title=feat)
    fig.update_yaxes(title="SHAP value")
    ui.chart(ui.style(fig, 360, f"How {feat} shifts predicted risk", legend=False))

st.markdown("#### Local — explain one patient")
idx = st.slider("Patient (row of the active dataset)", 0, len(df) - 1, 42)
row = df.iloc[[idx]]
prob = float(rm.predict_proba(row)[0])
st.metric(f"Predicted {DISEASE_LABELS[disease].lower()} risk", f"{prob:.1%}", help=f"Decision threshold {rm.threshold:.1%}")
a, b = st.columns(2)
with a.container(border=True):
    from medpredict.ml.explain import explain_patient

    attrs, base = explain_patient(rm, row, top_k=10)
    attrs = attrs[::-1]
    up, down = ui.diverging()[-1][1], ui.diverging()[0][1]
    fig = go.Figure(go.Bar(x=[x.contribution for x in attrs], y=[f"{x.label} = {x.value}" for x in attrs], orientation="h",
                           marker_color=[up if x.contribution > 0 else down for x in attrs],
                           hovertemplate="%{y}<br>%{x:+.2%}<extra></extra>"))
    fig.update_xaxes(tickformat="+.0%")
    ui.chart(ui.style(fig, 420, "SHAP (feature attribution)", legend=False))
with b.container(border=True):
    with st.spinner("Fitting LIME surrogate…"):
        rules = lime_explanation(rm, row, num_features=10)[::-1]
    fig = go.Figure(go.Bar(x=[r["weight"] for r in rules], y=[r["rule"] for r in rules], orientation="h",
                           marker_color=[up if r["weight"] > 0 else down for r in rules],
                           hovertemplate="%{y}<br>weight %{x:+.3f}<extra></extra>"))
    ui.chart(ui.style(fig, 420, "LIME (local surrogate rules, raw units)", legend=False))
st.caption("SHAP and LIME agreeing on the top drivers increases confidence in the explanation; disagreement is a signal to review the case.")
