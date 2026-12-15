"""Shared UI layer: theme-aware Plotly styling, palettes, KPI/badge components, cached resources.

Palette: validated categorical order (CVD-safe on adjacent pairs), fixed status colours for risk
bands (always paired with an icon + label), one-hue sequential blue, blue↔red diverging with a
neutral grey midpoint. Light and dark steps are selected separately, not auto-inverted.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from medpredict import DISEASE_LABELS, DISEASES  # noqa: E402
from medpredict.data.synthetic import generate_cohort  # noqa: E402

PALETTE = {
    "light": {
        "surface": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#ececec", "axis": "#d0d0d0",
        "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
        "neutral": "#efefef",
    },
    "dark": {
        "surface": "#191919", "text": "#efefef", "muted": "#9c9c9c", "grid": "#2c2d30", "axis": "#45474c",
        "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
        "neutral": "#383838",
    },
}
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING_LIGHT = [[0, "#1757ac"], [0.25, "#6aabf1"], [0.5, "#efefef"], [0.75, "#f08b8b"], [1, "#b42324"]]
DIVERGING_DARK = [[0, "#6aabf1"], [0.25, "#2370cd"], [0.5, "#383838"], [0.75, "#c43b3c"], [1, "#f08b8b"]]
STATUS = {"low": "#0aac23", "moderate": "#fbb315", "high": "#f18a59", "very_high": "#dc3c3d"}
BAND_LABEL = {"low": "Low", "moderate": "Moderate", "high": "High", "very_high": "Very high"}
BAND_ICON = {"low": ":material/check_circle:", "moderate": ":material/info:", "high": ":material/warning:",
             "very_high": ":material/emergency:"}
DISEASE_COLOR_SLOT = {d: i for i, d in enumerate(DISEASES)}  # colour follows the entity, never its rank


def mode() -> str:
    try:
        return st.context.theme.type or "light"
    except Exception:
        return "light"


def pal() -> dict:
    return PALETTE[mode()]


def disease_color(disease: str) -> str:
    return pal()["series"][DISEASE_COLOR_SLOT[disease]]


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def diverging() -> list:
    return DIVERGING_DARK if mode() == "dark" else DIVERGING_LIGHT


def style(fig: go.Figure, height: int = 360, title: str | None = None, legend: bool = True, hovermode: str | None = None) -> go.Figure:
    p = pal()
    fig.update_layout(
        # Title pinned to the top of the container; the horizontal legend lives in the band below it
        # (room for two legend rows), so the two never overlap.
        height=height, margin={"l": 8, "r": 8, "t": (30 if title else 0) + (56 if legend else 12), "b": 8},
        title={"text": title, "font": {"size": 14, "color": p["text"]}, "x": 0, "xanchor": "left",
               "y": 1, "yref": "container", "yanchor": "top", "pad": {"t": 6}} if title else None,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, Source Sans Pro, sans-serif", "size": 12, "color": p["muted"]},
        colorway=p["series"], showlegend=legend,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "xanchor": "left", "x": 0, "title": None,
                "font": {"color": p["text"]}},
        hoverlabel={"bgcolor": p["surface"], "bordercolor": p["axis"], "font": {"color": p["text"], "size": 12}},
        bargap=0.25, bargroupgap=0.08,
    )
    if hovermode:
        fig.update_layout(hovermode=hovermode)
    fig.update_xaxes(gridcolor=p["grid"], zeroline=False, linecolor=p["axis"], tickfont={"color": p["muted"]},
                     title_font={"color": p["muted"]}, showspikes=hovermode == "x unified", spikecolor=p["axis"], spikethickness=1)
    fig.update_yaxes(gridcolor=p["grid"], zeroline=False, linecolor=p["axis"], tickfont={"color": p["muted"]},
                     title_font={"color": p["muted"]})
    fig.update_traces(selector={"type": "bar"}, marker_line_width=2, marker_line_color=p["surface"])
    fig.update_traces(selector={"type": "scatter", "mode": "lines"}, line_width=2)
    return fig


def chart(fig: go.Figure, key: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}, key=key)


def band_badge(band: str) -> None:
    color = {"low": "green", "moderate": "orange", "high": "orange", "very_high": "red"}[band]
    st.badge(BAND_LABEL[band], icon=BAND_ICON[band], color=color)


def page_header(title: str, subtitle: str, icon: str) -> None:
    st.markdown(f"## {icon} {title}")
    st.caption(subtitle)


def disclaimer() -> None:
    st.caption(":material/health_and_safety: Clinical decision support for research and demonstration. "
               "Not a certified medical device — outputs must be reviewed by a qualified clinician. Data shown is synthetic.")


# --- Cached data & resources -----------------------------------------------------------------

@st.cache_data(show_spinner="Generating synthetic cohort…")
def cohort(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    return generate_cohort(n, seed)


def dataset() -> pd.DataFrame:
    """Active dataset of the session (defaults to the synthetic cohort)."""
    if "dataset" not in st.session_state:
        st.session_state.dataset = cohort()
        st.session_state.dataset_name = "Synthetic cohort (n=5,000)"
    return st.session_state.dataset


def clean_dataset() -> pd.DataFrame:
    if "dataset_clean" not in st.session_state:
        from medpredict.data.cleaning import CleaningPipeline

        st.session_state.dataset_clean, st.session_state.clean_report = CleaningPipeline().run(dataset())
    return st.session_state.dataset_clean


@st.cache_resource(show_spinner="Loading risk models (first run trains them on synthetic data — about a minute)…")
def risk_engine():
    from medpredict.ml.risk import RiskEngine, ensure_models

    ensure_models()
    return RiskEngine()


@st.cache_resource
def registry():
    from medpredict.mlops.tracking import ModelRegistry

    return ModelRegistry()


def disease_options() -> dict[str, str]:
    return {DISEASE_LABELS[d]: d for d in DISEASES}
