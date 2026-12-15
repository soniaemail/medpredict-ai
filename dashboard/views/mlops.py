import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import ui
from medpredict import DISEASE_LABELS
from medpredict.config import get_settings
from medpredict.mlops.tracking import ExperimentTracker

ui.page_header("MLOps & governance", "Experiment tracking (MLflow), model registry with promotion/rollback, model cards and data drift.", ":material/hub:")

reg = ui.registry()
s = get_settings()
tabs = st.tabs(["Model registry", "Experiments", "Model card", "Data drift"])

with tabs[0]:
    models = pd.DataFrame(reg.list_models())
    if models.empty:
        st.info("No registered models.")
    else:
        models["condition"] = models.name.map(DISEASE_LABELS)
        models["roc_auc"] = models.metrics.apply(lambda m: m.get("roc_auc"))
        models["aliases"] = models.aliases.apply(lambda a: ", ".join(a))
        st.dataframe(models[["condition", "version", "algorithm", "roc_auc", "aliases", "created_at"]], hide_index=True, width="stretch",
                     column_config={"roc_auc": st.column_config.ProgressColumn("ROC-AUC", min_value=0.5, max_value=1, format="%.3f")})
        c1, c2, c3 = st.columns(3)
        name = c1.selectbox("Model", sorted(models.name.unique()), format_func=DISEASE_LABELS.get)
        version = c2.selectbox("Version", reg.versions(name)[::-1])
        if c3.button("Promote to production", icon=":material/publish:"):
            reg.set_alias(name, "production", int(version))
            ui.risk_engine().reload()
            st.success(f"{DISEASE_LABELS[name]} v{version} is now in production (rollback = promote an older version).")
    st.caption(f"MLflow tracking: `{s.mlflow_tracking_uri or 'sqlite (artifacts/mlflow.db)'}` — open the MLflow UI for full lineage.")

with tabs[1]:
    runs = pd.DataFrame(ExperimentTracker().list_runs())
    if runs.empty:
        st.info("No runs yet.")
    else:
        metrics = pd.json_normalize(runs.metrics).add_prefix("m.")
        view = pd.concat([runs[["run_id", "name", "started_at", "status"]], metrics], axis=1)
        st.dataframe(view, hide_index=True, width="stretch", height=380)

with tabs[2]:
    name = st.selectbox("Model ", reg.list_models() and sorted({m["name"] for m in reg.list_models()}) or [], format_func=DISEASE_LABELS.get)
    card = reg.card(name) if name else None
    if card:
        c1, c2 = st.columns([2, 1])
        with c1:
            st.markdown(f"### {card['label']} — {card['algorithm']} v{card['version']}")
            st.markdown(f"**Intended use.** {card['intended_use']}")
            st.markdown(f"**Limitations.** {card['limitations']}")
            st.markdown(f"**Features ({len(card['features'])}).** " + ", ".join(card["features"]))
            st.markdown(f"**Decision threshold.** {card['threshold']:.3f} (Youden J on calibration split)")
        with c2:
            st.markdown("**Integrity & lineage**")
            st.code(f"sha256: {card['sha256'][:32]}…\ndata:   {card['data_fingerprint']}\nrun:    {card.get('mlflow_run_id')}\ncreated: {card['created_at'][:19]}")
        st.markdown("**Subgroup performance**")
        st.dataframe(pd.DataFrame(card["subgroups"]), hide_index=True, width="stretch")
        st.download_button("Download model card (JSON)", pd.Series(card).to_json(indent=2).encode(), f"model_card_{name}.json", icon=":material/download:")

with tabs[3]:
    st.caption("Population Stability Index between the training reference sample and the active dataset. "
               "PSI < 0.1 stable · 0.1–0.25 moderate shift · > 0.25 significant drift → retrain.")
    engine = ui.risk_engine()
    disease = st.selectbox("Reference model", engine.available(), format_func=DISEASE_LABELS.get, key="drift_model")
    rm, _ = engine._get(disease)
    cur = ui.dataset()

    def psi(ref: pd.Series, new: pd.Series, bins: int = 10) -> float:
        import numpy as np

        ref, new = ref.dropna(), new.dropna()
        if ref.nunique() < 3 or new.empty:
            return float("nan")
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        r = np.histogram(ref, edges)[0] / len(ref) + 1e-6
        n = np.histogram(new.clip(edges[0], edges[-1]), edges)[0] / len(new) + 1e-6
        return float(np.sum((n - r) * np.log(n / r)))

    num = [f for f in rm.features if f in cur and cur[f].dtype.kind in "fi"]
    drift = pd.DataFrame({"feature": num, "psi": [psi(rm.background[f], cur[f]) for f in num]}).dropna().sort_values("psi")
    status = drift.psi.map(lambda v: "very_high" if v > 0.25 else ("moderate" if v > 0.1 else "low"))
    fig = go.Figure(go.Bar(x=drift.psi, y=drift.feature, orientation="h", marker_color=status.map(ui.STATUS),
                           hovertemplate="%{y}: PSI %{x:.3f}<extra></extra>"))
    for x in (0.1, 0.25):
        fig.add_vline(x=x, line_dash="dot", line_color=ui.pal()["muted"])
    ui.chart(ui.style(fig, 80 + 26 * len(drift), "Feature drift (PSI)", legend=False))
    n_sig = int((drift.psi > 0.25).sum())
    (st.error if n_sig else st.success)(f"{n_sig} feature(s) with significant drift.",
                                         icon=":material/warning:" if n_sig else ":material/check_circle:")
