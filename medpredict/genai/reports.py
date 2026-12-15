"""Automatic medical report generation (Markdown → PDF/HTML downstream).

The structured part (risk table, drivers, guideline recommendations, alerts) is always
generated deterministically from model outputs, so the report is reproducible and auditable.
The LLM only writes the narrative "Clinical interpretation" from a de-identified JSON payload;
offline, a template narrative is used instead.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from medpredict.data.schema import SPEC_BY_NAME
from medpredict.genai.llm import LLMClient, LLMUnavailable
from medpredict.ml.risk import PatientRiskReport

BAND_ICON = {"low": "🟢 Low", "moderate": "🟡 Moderate", "high": "🟠 High", "very_high": "🔴 Very high"}

REPORT_SYSTEM = """You are a clinical decision-support writer. From the JSON (de-identified model outputs and
measurements) write a concise "Clinical interpretation" for a physician (max 220 words):
1) overall risk profile, 2) the main modifiable drivers and how they connect physiologically,
3) suggested next diagnostic steps consistent with the given recommendations.
Never invent values that are not in the JSON. Use cautious language ("suggests", "consider").
Do not give a diagnosis or prescribe medication doses. Write in {language}."""

SAFE_KEYS = [f for f in SPEC_BY_NAME]  # only canonical clinical fields leave the platform


def _payload(patient: dict[str, Any], report: PatientRiskReport) -> dict[str, Any]:
    return {
        "measurements": {k: patient.get(k) for k in SAFE_KEYS if patient.get(k) is not None},
        "risks": [{"disease": r.label, "probability": round(r.probability, 3), "band": r.band,
                   "top_drivers": [{"feature": f["label"], "value": f["value"], "effect": round(f["contribution"], 3)}
                                   for f in r.factors[:4]]} for r in report.risks],
        "recommendations": [r.text for r in report.recommendations],
        "alerts": report.alerts,
    }


def template_interpretation(report: PatientRiskReport) -> str:
    if not report.risks:
        return "No trained risk models are available."
    top = report.risks[0]
    elevated = [r for r in report.risks if r.band in ("high", "very_high")]
    drivers = {f["label"] for r in elevated or report.risks[:1] for f in r.factors[:3] if f["contribution"] > 0}
    txt = (f"The highest estimated risk is **{top.label.lower()}** ({top.probability:.0%}, {top.band.replace('_', ' ')} band). ")
    if elevated:
        txt += f"{len(elevated)} condition(s) fall in the high-risk band: {', '.join(r.label.lower() for r in elevated)}. "
    else:
        txt += "No condition reaches the high-risk band. "
    if drivers:
        txt += f"The main contributors in this profile are {', '.join(sorted(drivers))}. "
    txt += "Consider confirming abnormal values with repeat measurements and prioritising the modifiable factors listed below."
    return txt


def generate_report(
    patient: dict[str, Any], report: PatientRiskReport, use_llm: bool = True, language: str = "English",
    author: str = "MedPredict AI",
) -> dict[str, Any]:
    llm = LLMClient()
    narrative, generated_by = None, "template"
    if use_llm and llm.available:
        try:
            msg = [{"role": "user", "content": json.dumps(_payload(patient, report), ensure_ascii=False, default=str)}]
            narrative = llm.generate(REPORT_SYSTEM.format(language=language), msg, max_tokens=2000).text
            generated_by = llm.settings.llm_model
        except LLMUnavailable:
            narrative = None
    narrative = narrative or template_interpretation(report)

    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# MedPredict AI — Early Risk Assessment Report",
        f"*Generated {now} · {author} · interpretation: {generated_by}*",
        "",
    ]
    if report.alerts:
        lines += ["> ⚠️ **Critical alerts**", *[f"> - {a}" for a in report.alerts], ""]
    lines += ["## Risk summary", "", "| Condition | Estimated risk | Band | Model |", "|---|---:|---|---|"]
    for r in report.risks:
        lines.append(f"| {r.label} | {r.probability:.1%} | {BAND_ICON[r.band]} | {r.model} v{r.model_version} |")
    lines += ["", "## Clinical interpretation", "", narrative, "", "## Key drivers (SHAP)", ""]
    for r in report.risks[:3]:
        drivers = ", ".join(f"{f['label']} ({'↑' if f['contribution'] > 0 else '↓'}{abs(f['contribution']):.1%})" for f in r.factors[:4])
        lines.append(f"- **{r.label}:** {drivers or 'n/a'}")
    lines += ["", "## Recommendations", ""]
    for rec in sorted(report.recommendations, key=lambda x: {"urgent": 0, "high": 1, "routine": 2}[x.priority]):
        lines.append(f"- **[{rec.priority.upper()}] {rec.category}** — {rec.text} *({rec.source})*")
    if not report.recommendations:
        lines.append("- Continue routine prevention and periodic screening.")
    lines += ["", "## Measurements", "", "| Parameter | Value | Unit |", "|---|---:|---|"]
    for k, spec in SPEC_BY_NAME.items():
        if patient.get(k) is not None:
            lines.append(f"| {spec.label} | {patient[k]} | {spec.unit} |")
    lines += ["", "---", f"*{report.disclaimer}*"]
    return {"markdown": "\n".join(lines), "generated_by": generated_by, "generated_at": now}
