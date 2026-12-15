import numpy as np
import plotly.graph_objects as go
import streamlit as st

from dashboard import ui
from medpredict.stats import analysis as st_an

ui.page_header("Statistical analysis", "Descriptive statistics, correlations, hypothesis tests, ANOVA, regression and survival analysis.", ":material/query_stats:")

df = ui.clean_dataset()
num = [c for c in df.select_dtypes("number").columns if c not in ("followup_months",)]
cont = [c for c in num if not c.startswith(("has_", "cvd_", "family_"))]
cats = [c for c in df.columns if df[c].nunique() <= 6]

tabs = st.tabs(["Descriptive", "Correlation", "Group comparison & ANOVA", "Regression", "Survival analysis"])

with tabs[0]:
    cols = st.multiselect("Variables", cont, default=cont[:10])
    if cols:
        st.dataframe(st_an.descriptive_statistics(df, cols), width="stretch")
        var = st.selectbox("Distribution", cols)
        grp = st.selectbox("Split by", [None, *cats], format_func=lambda x: "—" if x is None else x)
        fig = go.Figure()
        groups = [("All", df)] if grp is None else list(df.groupby(grp))
        for i, (name, sub) in enumerate(groups[:3]):  # ≤3 overlapping series
            fig.add_histogram(x=sub[var], name=str(name), opacity=0.75, nbinsx=50, marker_color=ui.pal()["series"][i],
                              histnorm="probability density")
        fig.update_layout(barmode="overlay")
        ui.chart(ui.style(fig, 320, f"Distribution of {var}", legend=grp is not None))

with tabs[1]:
    method = st.radio("Method", ["spearman", "pearson", "kendall"], horizontal=True)
    sel = st.multiselect("Variables ", cont, default=[c for c in ["age", "bmi", "systolic_bp", "glucose", "hba1c", "ldl", "hdl", "triglycerides", "egfr", "crp"] if c in cont])
    if len(sel) >= 2:
        r, q = st_an.correlation_matrix(df, sel, method)
        text = np.where(q.values < 0.05, np.round(r.values, 2).astype(str), "")
        fig = go.Figure(go.Heatmap(z=r.values, x=sel, y=sel, zmin=-1, zmax=1, colorscale=ui.diverging(), text=text,
                                   texttemplate="%{text}", hovertemplate="%{y} × %{x}<br>r = %{z:.3f}<extra></extra>",
                                   xgap=2, ygap=2, colorbar={"title": "r"}))
        fig.update_yaxes(autorange="reversed")
        ui.chart(ui.style(fig, 520, f"{method.title()} correlation (labels shown where FDR q < 0.05)", legend=False))

with tabs[2]:
    c1, c2 = st.columns(2)
    variable = c1.selectbox("Outcome variable", cont + cats, index=(cont + cats).index("systolic_bp") if "systolic_bp" in cont else 0)
    group = c2.selectbox("Grouping factor", cats, index=cats.index("physical_activity") if "physical_activity" in cats else 0)
    res = st_an.compare_groups(df, variable, group)
    m = st.columns(4)
    m[0].metric("Test (auto-selected)", res.test)
    m[1].metric("Statistic", f"{res.statistic:.3g}")
    m[2].metric("p-value", f"{res.p_value:.2e}")
    m[3].metric(res.effect_name or "Effect size", f"{res.effect_size:.3f}" if res.effect_size is not None else "—")
    if variable in cont:
        fig = go.Figure()
        for i, (name, sub) in enumerate(df.groupby(group)):
            fig.add_box(y=sub[variable], name=str(name), marker_color=ui.pal()["series"][i % 8], boxmean=True)
        ui.chart(ui.style(fig, 320, f"{variable} by {group}", legend=False))
        if df[group].nunique() > 2:
            a = st_an.anova(df, variable, group)
            st.markdown(f"**One-way ANOVA** — η² = {a['eta_squared']:.3f} · Levene p = {a['levene_p']:.3g}")
            st.dataframe(a["anova_table"], width="stretch")
            st.markdown("**Tukey HSD post-hoc**")
            st.dataframe(a["tukey_hsd"], width="stretch", hide_index=True)
    st.markdown("**Table 1** — cohort characteristics by group")
    st.dataframe(st_an.table_one(df, group, [c for c in ["age", "bmi", "systolic_bp", "hba1c", "ldl", "egfr", "sex", "smoking"] if c != group]),
                 width="stretch", hide_index=True)

with tabs[3]:
    kind = st.radio("Model", ["Logistic (binary outcome)", "Linear (OLS, HC3)"], horizontal=True)
    outcomes = [c for c in num if c.startswith("has_")] if kind.startswith("Logistic") else cont
    c1, c2 = st.columns([1, 2])
    outcome = c1.selectbox("Outcome", outcomes)
    preds = c2.multiselect("Predictors", [c for c in df.columns if c != outcome and not c.startswith(("has_", "patient", "cvd_", "followup"))],
                           default=["age", "sex", "bmi", "smoking", "systolic_bp"])
    if preds:
        if kind.startswith("Logistic"):
            out = st_an.logistic_regression(df, outcome, preds)
            m = st.columns(3)
            m[0].metric("AUC (apparent)", f"{out['auc']:.3f}")
            m[1].metric("McFadden pseudo-R²", f"{out['pseudo_r2']:.3f}")
            m[2].metric("n", f"{out['n']:,}")
            t = out["table"].sort_values("odds_ratio")
            p = ui.pal()
            fig = go.Figure(go.Scatter(
                x=t.odds_ratio, y=t.index, mode="markers", marker={"size": 10, "color": p["series"][0], "line": {"width": 2, "color": p["surface"]}},
                error_x={"type": "data", "symmetric": False, "array": t.ci_high - t.odds_ratio, "arrayminus": t.odds_ratio - t.ci_low, "color": p["muted"]},
                hovertemplate="%{y}<br>OR %{x:.2f}<extra></extra>"))
            fig.add_vline(x=1, line_dash="dot", line_color=p["muted"])
            fig.update_xaxes(type="log", title="Odds ratio (95% CI, log scale)")
            ui.chart(ui.style(fig, 60 + 32 * len(t), "Forest plot", legend=False))
        else:
            out = st_an.linear_regression(df, outcome, preds)
            m = st.columns(3)
            m[0].metric("R²", f"{out['r2']:.3f}")
            m[1].metric("Adjusted R²", f"{out['adj_r2']:.3f}")
            m[2].metric("n", f"{out['n']:,}")
        st.dataframe(out["table"], width="stretch")

with tabs[4]:
    st.caption("Time-to-event: incident cardiovascular events over follow-up (months).")
    c1, c2 = st.columns([1, 2])
    strat = c1.selectbox("Stratify by", ["smoking", "sex", "physical_activity", "family_history_cvd"])
    km = st_an.kaplan_meier(df, "followup_months", "cvd_event", strat)
    p = ui.pal()
    fig = go.Figure()
    for i, (name, curve) in enumerate(km["curves"].items()):
        color = p["series"][i]
        fig.add_scatter(x=curve.time, y=curve.ci_high, mode="lines", line={"width": 0, "shape": "hv"}, showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=curve.time, y=curve.ci_low, mode="lines", line={"width": 0, "shape": "hv"}, fill="tonexty",
                        fillcolor=ui.rgba(color, 0.12),
                        showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=curve.time, y=curve.survival, mode="lines", name=str(name), line={"color": color, "width": 2, "shape": "hv"},
                        hovertemplate="%{x:.0f} mo: %{y:.1%}<extra>" + str(name) + "</extra>")
    fig.update_yaxes(tickformat=".0%", title="Event-free survival")
    fig.update_xaxes(title="Months")
    with c2:
        if "logrank" in km:
            st.metric("Log-rank test", f"p = {km['logrank']['p_value']:.2e}", help=f"χ² = {km['logrank']['statistic']:.1f}")
    ui.chart(ui.style(fig, 400, f"Kaplan–Meier: CVD-free survival by {strat}", hovermode="x unified"))

    st.markdown("**Cox proportional-hazards regression**")
    covs = st.multiselect("Covariates", ["age", "sex", "smoking", "ldl", "hdl", "systolic_bp", "hba1c", "bmi", "crp", "family_history_cvd"],
                          default=["age", "sex", "smoking", "ldl", "hdl", "systolic_bp"])
    if covs:
        cox = st_an.cox_regression(df, "followup_months", "cvd_event", covs)
        m = st.columns(3)
        m[0].metric("Concordance (C-index)", f"{cox['concordance']:.3f}")
        m[1].metric("Events / n", f"{cox['events']:,} / {cox['n']:,}")
        m[2].metric("Likelihood-ratio p", f"{cox['log_likelihood_ratio_p']:.1e}")
        c1, c2 = st.columns(2)
        c1.dataframe(cox["table"], width="stretch")
        c2.markdown("Schoenfeld residual test (proportional hazards)")
        c2.dataframe(cox["ph_assumption"], width="stretch")
