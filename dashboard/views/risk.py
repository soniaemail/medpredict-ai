import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import ui
from medpredict.data.synthetic import ckd_epi_2021
from medpredict.genai.reports import generate_report

ui.page_header("Risk prediction", "Individual 10-year risk for five chronic conditions with SHAP drivers and guideline-based recommendations.", ":material/vital_signs:")

engine = ui.risk_engine()

PRESETS = {
    "Healthy adult (35 y)": dict(age=35, sex="female", bmi=22.4, systolic_bp=114, diastolic_bp=72, heart_rate=64, glucose=86, hba1c=5.1,
                                 cholesterol=178, hdl=64, ldl=96, triglycerides=88, creatinine=0.72, crp=0.8, smoking="never",
                                 physical_activity="high", alcohol_units_week=3, fh_d=0, fh_c=0, fh_k=0),
    "Metabolic syndrome (58 y)": dict(age=58, sex="male", bmi=33.1, systolic_bp=152, diastolic_bp=94, heart_rate=81, glucose=122, hba1c=6.3,
                                      cholesterol=238, hdl=36, ldl=162, triglycerides=245, creatinine=1.15, crp=5.4, smoking="current",
                                      physical_activity="low", alcohol_units_week=16, fh_d=1, fh_c=1, fh_k=0),
    "Elderly, CKD risk (74 y)": dict(age=74, sex="female", bmi=28.0, systolic_bp=164, diastolic_bp=86, heart_rate=72, glucose=131, hba1c=6.8,
                                     cholesterol=205, hdl=48, ldl=121, triglycerides=170, creatinine=1.55, crp=3.1, smoking="former",
                                     physical_activity="low", alcohol_units_week=2, fh_d=1, fh_c=0, fh_k=1),
}

preset = st.segmented_control("Example profiles", list(PRESETS), default="Metabolic syndrome (58 y)")
v = PRESETS[preset or "Metabolic syndrome (58 y)"]

with st.form("patient"):
    st.markdown("**Demographics & lifestyle**")
    c = st.columns(6)
    age = c[0].number_input("Age", 18, 100, v["age"])
    sex = c[1].selectbox("Sex", ["female", "male"], index=["female", "male"].index(v["sex"]))
    smoking = c[2].selectbox("Smoking", ["never", "former", "current"], index=["never", "former", "current"].index(v["smoking"]))
    activity = c[3].selectbox("Physical activity", ["low", "moderate", "high"], index=["low", "moderate", "high"].index(v["physical_activity"]))
    alcohol = c[4].number_input("Alcohol (units/wk)", 0.0, 100.0, float(v["alcohol_units_week"]))
    bmi = c[5].number_input("BMI (kg/m²)", 14.0, 60.0, v["bmi"])
    st.markdown("**Vitals & laboratory**")
    c = st.columns(6)
    sbp = c[0].number_input("Systolic BP", 80, 240, v["systolic_bp"])
    dbp = c[1].number_input("Diastolic BP", 40, 140, v["diastolic_bp"])
    hr = c[2].number_input("Heart rate", 35, 180, v["heart_rate"])
    glucose = c[3].number_input("Fasting glucose (mg/dL)", 50, 500, v["glucose"])
    hba1c = c[4].number_input("HbA1c (%)", 4.0, 15.0, v["hba1c"], step=0.1)
    crp = c[5].number_input("CRP (mg/L)", 0.0, 200.0, v["crp"])
    c = st.columns(6)
    chol = c[0].number_input("Total cholesterol", 100, 400, v["cholesterol"])
    hdl = c[1].number_input("HDL", 15, 120, v["hdl"])
    ldl = c[2].number_input("LDL", 30, 300, v["ldl"])
    tg = c[3].number_input("Triglycerides", 30, 1000, v["triglycerides"])
    creat = c[4].number_input("Creatinine (mg/dL)", 0.3, 10.0, v["creatinine"], step=0.05)
    egfr = float(ckd_epi_2021(pd.Series([creat]).to_numpy(), pd.Series([age]).to_numpy(), pd.Series([sex == "female"]).to_numpy())[0])
    c[5].metric("eGFR (CKD-EPI 2021)", f"{egfr:.0f}")
    c = st.columns(3)
    fh_d = c[0].toggle("Family history — diabetes", bool(v["fh_d"]))
    fh_c = c[1].toggle("Family history — CVD", bool(v["fh_c"]))
    fh_k = c[2].toggle("Family history — cancer", bool(v["fh_k"]))
    submitted = st.form_submit_button("Assess risk", type="primary", icon=":material/vital_signs:")

patient = dict(age=age, sex=sex, bmi=bmi, systolic_bp=sbp, diastolic_bp=dbp, heart_rate=hr, glucose=glucose, hba1c=hba1c,
               cholesterol=chol, hdl=hdl, ldl=ldl, triglycerides=tg, creatinine=creat, egfr=round(egfr, 1), crp=crp,
               smoking=smoking, physical_activity=activity, alcohol_units_week=alcohol,
               family_history_diabetes=int(fh_d), family_history_cvd=int(fh_c), family_history_cancer=int(fh_k))

if submitted or "risk_report" not in st.session_state:
    with st.spinner("Scoring and explaining…"):
        st.session_state.risk_report = engine.predict(patient)
        st.session_state.risk_patient = patient
report = st.session_state.risk_report
patient = st.session_state.risk_patient
p = ui.pal()

for a in report.alerts:
    st.error(a, icon=":material/emergency:")

st.markdown("#### Estimated 10-year risk")
cols = st.columns(len(report.risks))
for col, r in zip(cols, report.risks, strict=True):
    with col.container(border=True):
        st.metric(r.label, f"{r.probability:.0%}")
        ui.band_badge(r.band)
        st.caption(f"{r.model} v{r.model_version} · threshold {r.threshold:.0%}")

left, right = st.columns([3, 2])
with left.container(border=True):
    choice = st.selectbox("Explain", [r.label for r in report.risks])
    r = next(x for x in report.risks if x.label == choice)
    f = pd.DataFrame(r.factors)
    if not f.empty and r.base_rate is not None:
        f = f.iloc[::-1]
        up, down = ui.diverging()[-1][1], ui.diverging()[0][1]
        fig = go.Figure(go.Waterfall(
            orientation="h", base=r.base_rate, measure=["relative"] * len(f),
            y=[f"{lab} = {val}" for lab, val in zip(f.label, f.value, strict=True)], x=f.contribution,
            increasing={"marker": {"color": up}}, decreasing={"marker": {"color": down}},
            connector={"line": {"color": p["axis"], "width": 1}},
            hovertemplate="%{y}<br>%{x:+.1%}<extra></extra>"))
        fig.update_xaxes(tickformat=".0%", title="Model output (probability)")
        ui.chart(ui.style(fig, 90 + 34 * len(f), f"Why {r.probability:.0%}? SHAP contributions from a {r.base_rate:.0%} population baseline", legend=False))
        st.caption("Red pushes risk up, blue pulls it down. SHAP explains the uncalibrated model; calibration preserves ranking.")
with right.container(border=True):
    st.markdown("**Guideline-based recommendations**")
    order = {"urgent": 0, "high": 1, "routine": 2}
    for rec in sorted(report.recommendations, key=lambda x: order[x.priority]):
        icon = ":material/priority_high:" if rec.priority != "routine" else ":material/check:"
        st.markdown(f"{icon} **{rec.category}** — {rec.text}  \n<small>{rec.source} · {rec.priority}</small>", unsafe_allow_html=True)
    if not report.recommendations:
        st.success("No modifiable risk factor flagged — continue routine prevention.")

st.markdown("#### Clinical report")
c1, c2, c3 = st.columns([1, 1, 2])
lang = c1.selectbox("Language", ["English", "French", "German"])
use_llm = c2.toggle("LLM interpretation", value=True, help="Claude writes the narrative from de-identified values; falls back to a template offline.")
if c3.button("Generate report", icon=":material/description:"):
    with st.spinner("Writing report…"):
        st.session_state.report_md = generate_report(patient, report, use_llm=use_llm, language=lang)
if "report_md" in st.session_state:
    rep = st.session_state.report_md
    with st.container(border=True):
        # Demote headings so the embedded report sits below the page hierarchy (download keeps the original).
        st.markdown(rep["markdown"].replace("\n## ", "\n##### ").replace("# ", "#### ", 1))
    st.download_button("Download (Markdown)", rep["markdown"].encode(), "medpredict_report.md", icon=":material/download:")
ui.disclaimer()
