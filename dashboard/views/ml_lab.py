import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import ui
from medpredict import DISEASE_LABELS
from medpredict.data.schema import TARGETS
from medpredict.ml.models import MODEL_ZOO, available_models

ui.page_header("Machine learning lab", "Benchmark 8 algorithms with stratified cross-validation, calibrate, audit fairness and register to the model registry.", ":material/model_training:")

df = ui.dataset()
labels = [d for d, t in TARGETS.items() if t in df]
if not labels:
    st.warning("The active dataset has no outcome columns (has_diabetes, has_cvd…). Load a labelled dataset.")
    st.stop()

with st.form("train"):
    c1, c2, c3 = st.columns([1, 2, 1])
    disease = c1.selectbox("Target condition", labels, format_func=DISEASE_LABELS.get)
    av = available_models()
    models = c2.multiselect("Algorithms", av, default=[m for m in ["logistic_regression", "random_forest", "xgboost", "lightgbm", "catboost", "svm", "mlp"] if m in av],
                            format_func=lambda k: MODEL_ZOO[k].label)
    folds = c3.slider("CV folds", 3, 10, 5)
    submit = st.form_submit_button("Train & compare", type="primary", icon=":material/rocket_launch:")

if submit and models:
    from medpredict.ml.pipeline import train_disease_model

    with st.status(f"Training {len(models)} models for {DISEASE_LABELS[disease]}…", expanded=True) as status:
        st.write("Stratified split 64/16/20 · leakage-safe preprocessing inside CV folds")
        res = train_disease_model(df, disease, models=models, cv_folds=folds)
        st.write(f"Best: **{MODEL_ZOO[res.best_model].label}** · calibrated & registered as v{res.version} (production)")
        status.update(label="Training complete", state="complete")
    st.session_state.last_training = res
    ui.risk_engine().reload()

res = st.session_state.get("last_training")
if res is None:
    st.info("Configure and launch a training run. Results include the CV leaderboard, ROC/PR, calibration, decision curve and a subgroup fairness audit.")
    st.stop()

p = ui.pal()
t = res.test_metrics
st.markdown(f"#### {DISEASE_LABELS[res.disease]} — {MODEL_ZOO[res.best_model].label} (v{res.version})")
m = st.columns(6)
m[0].metric("ROC-AUC", f"{t['roc_auc']:.3f}", help=f"95% bootstrap CI {t['roc_auc_ci'][0]:.3f}–{t['roc_auc_ci'][1]:.3f}")
m[1].metric("PR-AUC", f"{t['pr_auc']:.3f}", help=f"Prevalence {t['prevalence']:.1%}")
m[2].metric("Sensitivity", f"{t['sensitivity']:.1%}")
m[3].metric("Specificity", f"{t['specificity']:.1%}")
m[4].metric("NPV", f"{t['npv']:.1%}")
m[5].metric("Brier score", f"{t['brier']:.3f}")

with st.container(border=True):
    lb = res.leaderboard.sort_values("cv_roc_auc")
    fig = go.Figure(go.Bar(
        x=lb.cv_roc_auc, y=lb.label, orientation="h", error_x={"type": "data", "array": lb.cv_roc_auc_sd, "color": p["muted"]},
        marker_color=[p["series"][0] if k == res.best_model else ui.rgba(p["series"][0], 0.35) for k in lb.model],
        text=[f"{v:.3f}" for v in lb.cv_roc_auc], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>CV ROC-AUC %{x:.3f}<extra></extra>"))
    fig.update_xaxes(range=[max(0.5, lb.cv_roc_auc.min() - 0.05), 1])
    ui.chart(ui.style(fig, 80 + 36 * len(lb), "Cross-validated ROC-AUC (mean ± SD)", legend=False))
    st.dataframe(res.leaderboard.drop(columns=["model"]).round(4), hide_index=True, width="stretch")

c = res.curves
a, b = st.columns(2)
with a.container(border=True):
    fig = go.Figure()
    fig.add_scatter(x=c["roc"]["fpr"], y=c["roc"]["tpr"], mode="lines", name="Model", line={"color": p["series"][0]},
                    hovertemplate="FPR %{x:.2f} · TPR %{y:.2f}<extra></extra>")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line={"color": p["muted"], "dash": "dot", "width": 1})
    fig.update_xaxes(title="1 − specificity")
    fig.update_yaxes(title="Sensitivity")
    ui.chart(ui.style(fig, 340, "ROC curve (test set)"))
with b.container(border=True):
    fig = go.Figure()
    fig.add_scatter(x=c["calibration"]["predicted"], y=c["calibration"]["observed"], mode="lines+markers", name="Model",
                    line={"color": p["series"][0]}, marker={"size": 8})
    mx = max(max(c["calibration"]["predicted"]), max(c["calibration"]["observed"]))
    fig.add_scatter(x=[0, mx], y=[0, mx], mode="lines", name="Perfect", line={"color": p["muted"], "dash": "dot", "width": 1})
    fig.update_xaxes(title="Predicted risk", tickformat=".0%")
    fig.update_yaxes(title="Observed frequency", tickformat=".0%")
    ui.chart(ui.style(fig, 340, "Calibration (deciles)"))

a, b = st.columns(2)
with a.container(border=True):
    dc = pd.DataFrame(c["decision_curve"])
    fig = go.Figure()
    for i, (col, name) in enumerate([("model", "Model"), ("treat_all", "Treat all"), ("treat_none", "Treat none")]):
        fig.add_scatter(x=dc.threshold, y=dc[col], mode="lines", name=name,
                        line={"color": p["series"][0] if i == 0 else p["muted"], "dash": None if i == 0 else ("dash" if i == 1 else "dot")})
    fig.update_yaxes(range=[min(-0.02, dc.model.min()), max(dc.treat_all.max(), dc.model.max()) * 1.1], title="Net benefit")
    fig.update_xaxes(title="Threshold probability", tickformat=".0%")
    ui.chart(ui.style(fig, 320, "Decision-curve analysis", hovermode="x unified"))
with b.container(border=True):
    cm = np.array(c["confusion"])
    fig = go.Figure(go.Heatmap(z=cm, x=["Pred. negative", "Pred. positive"], y=["Actual negative", "Actual positive"],
                               colorscale=[[0, ui.SEQUENTIAL[0]], [1, ui.SEQUENTIAL[5]]], showscale=False, text=cm, texttemplate="%{text}",
                               xgap=2, ygap=2, hovertemplate="%{y} / %{x}: %{z}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    ui.chart(ui.style(fig, 320, f"Confusion matrix @ threshold {t['threshold']:.2f}", legend=False))

st.markdown("#### Fairness audit — performance across subgroups")
sg = res.subgroups
if not sg.empty:
    with st.container(border=True):
        fig = go.Figure()
        for i, metric in enumerate(["roc_auc", "sensitivity", "specificity"]):
            fig.add_bar(x=sg.attribute + " · " + sg.group.astype(str), y=sg[metric], name=metric.replace("_", " ").upper() if metric == "roc_auc" else metric.title(),
                        marker_color=p["series"][i])
        fig.update_layout(barmode="group")
        fig.update_yaxes(range=[0, 1], tickformat=".0%")
        ui.chart(ui.style(fig, 320, "Subgroup ROC-AUC, sensitivity and specificity"))
        gap = sg.groupby("attribute").roc_auc.agg(lambda s: s.max() - s.min())
        st.caption("Max AUC gap — " + " · ".join(f"{k}: {v:.3f}" for k, v in gap.items()) + ". Gaps > 0.05 warrant investigation before deployment.")
