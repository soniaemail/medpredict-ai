from datetime import timedelta

import numpy as np
import pandas as pd
import streamlit as st
from plotly.subplots import make_subplots

from dashboard import ui
from medpredict.data.synthetic import simulate_vitals

ui.page_header("Patient monitoring", "Remote-monitoring streams with rule-based early-warning alerts (NEWS2-inspired), refreshed live.", ":material/monitor_heart:")

WARD = {"PSN-7F3A21": False, "PSN-1C9B07": True, "PSN-88D2E4": False, "PSN-04AA5B": True, "PSN-5E61C0": False}
RULES = [  # (variable, comparator, threshold, severity, message)
    ("heart_rate", ">", 110, "critical", "Tachycardia"),
    ("systolic_bp", ">", 160, "warning", "Hypertensive reading"),
    ("spo2", "<", 94, "critical", "Desaturation"),
    ("temperature", ">", 38.0, "warning", "Fever"),
    ("glucose", ">", 180, "warning", "Hyperglycaemia"),
]
VITALS = [("heart_rate", "Heart rate", "bpm"), ("systolic_bp", "Systolic BP", "mmHg"), ("spo2", "SpO₂", "%"),
          ("temperature", "Temperature", "°C"), ("glucose", "Glucose", "mg/dL")]

live = st.toggle("Live stream (refresh every 5 s)", value=False)
patient = st.selectbox("Patient (pseudonymised)", list(WARD))


def stream(pid: str) -> pd.DataFrame:
    key = f"vitals_{pid}"
    if key not in st.session_state:
        st.session_state[key] = simulate_vitals(pid, hours=72, seed=abs(hash(pid)) % 10_000, deteriorating=WARD[pid])
    return st.session_state[key]


def tick(pid: str) -> None:
    """Append one new simulated reading (stand-in for a device / Kafka / IoT Hub feed)."""
    df = stream(pid)
    last = df.iloc[-1]
    rng = np.random.default_rng()
    drift = 1.0 if WARD[pid] else 0.0
    new = {"timestamp": last.timestamp + timedelta(hours=1), "patient_id": pid,
           "heart_rate": last.heart_rate + rng.normal(0.4 * drift, 2.5), "systolic_bp": last.systolic_bp + rng.normal(0.4 * drift, 3),
           "spo2": float(np.clip(last.spo2 + rng.normal(-0.08 * drift, 0.4), 82, 100)), "glucose": 110 + rng.normal(0, 18),
           "temperature": last.temperature + rng.normal(0.02 * drift, 0.08)}
    st.session_state[f"vitals_{pid}"] = pd.concat([df.iloc[1:], pd.DataFrame([new])], ignore_index=True).round(1)


def alerts_for(df: pd.DataFrame, window: int = 6) -> list[dict]:
    recent = df.tail(window)
    out = []
    for var, op, thr, sev, msg in RULES:
        hits = recent[recent[var] > thr] if op == ">" else recent[recent[var] < thr]
        if len(hits):
            v = hits[var].iloc[-1]
            out.append({"severity": sev, "message": f"{msg}: {v:.1f}", "time": hits.timestamp.iloc[-1]})
    return out


@st.fragment(run_every=5 if live else None)
def board():
    if live:
        for pid in WARD:
            tick(pid)
    df = stream(patient)
    last, prev = df.iloc[-1], df.iloc[-2]
    cols = st.columns(5)
    for col, (var, label, unit) in zip(cols, VITALS, strict=True):
        with col.container(border=True):
            st.metric(f"{label} ({unit})", f"{last[var]:.1f}", f"{last[var] - prev[var]:+.1f}", delta_color="off")

    p = ui.pal()
    fig = make_subplots(rows=len(VITALS), cols=1, shared_xaxes=True, vertical_spacing=0.035,
                        subplot_titles=[f"{label} ({unit})" for _, label, unit in VITALS])
    for i, (var, label, _unit) in enumerate(VITALS, start=1):
        fig.add_scatter(x=df.timestamp, y=df[var], mode="lines", name=label, line={"color": p["series"][0], "width": 2},
                        hovertemplate="%{x|%d %b %H:%M}<br>" + label + " %{y:.1f}<extra></extra>", row=i, col=1)
        for v2, _op, thr, sev, _ in RULES:
            if v2 == var:
                fig.add_hline(y=thr, line_dash="dot", line_width=1, line_color=ui.STATUS["very_high" if sev == "critical" else "moderate"], row=i, col=1)
    fig.update_annotations(font={"size": 12, "color": p["muted"]}, x=0, xanchor="left")
    with st.container(border=True):
        ui.chart(ui.style(fig, 720, None, legend=False, hovermode="x unified"), key="vitals")
        st.caption("Dotted lines: alert thresholds. One chart per vital sign — never a shared dual axis.")

    st.markdown("#### Ward alerts (last 6 h)")
    rows = []
    for pid in WARD:
        for a in alerts_for(stream(pid)):
            rows.append({"Patient": pid, **a})
    if not rows:
        st.success("No active alerts.", icon=":material/check_circle:")
    for a in sorted(rows, key=lambda r: (r["severity"] != "critical", r["Patient"])):
        icon = ":material/emergency:" if a["severity"] == "critical" else ":material/warning:"
        (st.error if a["severity"] == "critical" else st.warning)(
            f"**{a['Patient']}** — {a['message']} · {a['time']:%d %b %H:%M}", icon=icon)


board()
