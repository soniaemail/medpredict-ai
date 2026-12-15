"""Module 1 — Data ingestion: CSV, Excel, JSON, PostgreSQL, HL7 FHIR R4 and EHR exports.

Every loader returns a ``pandas.DataFrame`` normalised to the canonical schema in
:mod:`medpredict.data.schema` (snake_case columns, known aliases mapped), together
with an :class:`IngestionReport` used for lineage/audit.
"""

from __future__ import annotations

import io
import json
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from medpredict.data.schema import FEATURES, LOINC_TO_FEATURE

log = logging.getLogger(__name__)

# Common column aliases found in hospital exports -> canonical names
COLUMN_ALIASES: dict[str, str] = {
    "gender": "sex", "bp_systolic": "systolic_bp", "sbp": "systolic_bp", "sys_bp": "systolic_bp",
    "bp_diastolic": "diastolic_bp", "dbp": "diastolic_bp", "hr": "heart_rate", "pulse": "heart_rate",
    "fasting_glucose": "glucose", "blood_glucose": "glucose", "glycated_hemoglobin": "hba1c", "a1c": "hba1c",
    "total_cholesterol": "cholesterol", "chol": "cholesterol", "trig": "triglycerides", "tg": "triglycerides",
    "serum_creatinine": "creatinine", "scr": "creatinine", "c_reactive_protein": "crp",
    "body_mass_index": "bmi", "smoker": "smoking", "smoking_status": "smoking",
}

MAX_UPLOAD_BYTES = 200 * 1024 * 1024


@dataclass
class IngestionReport:
    source: str
    rows: int
    columns: int
    recognised_features: list[str]
    unknown_columns: list[str]
    loaded_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    warnings: list[str] = field(default_factory=list)

    @property
    def coverage(self) -> float:
        return len(self.recognised_features) / len(FEATURES)


def _snake(name: str) -> str:
    name = re.sub(r"[^0-9a-zA-Z]+", "_", str(name)).strip("_")
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return name.lower()


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=lambda c: _snake(c))
    return df.rename(columns={k: v for k, v in COLUMN_ALIASES.items() if k in df.columns and v not in df.columns})


def _report(df: pd.DataFrame, source: str) -> IngestionReport:
    known = [c for c in df.columns if c in FEATURES]
    unknown = [c for c in df.columns if c not in FEATURES and not c.startswith(("has_", "patient_"))]
    rep = IngestionReport(source, len(df), df.shape[1], known, unknown)
    if rep.coverage < 0.3:
        rep.warnings.append("Less than 30% of canonical features recognised — check column mapping.")
    return rep


# --- File loaders -------------------------------------------------------------

def load_file(source: str | Path | bytes, filename: str | None = None) -> tuple[pd.DataFrame, IngestionReport]:
    """Load CSV / TSV / Excel / JSON / Parquet from a path or raw bytes (uploads)."""
    name = (filename or ("" if isinstance(source, bytes) else str(source))).lower()
    if isinstance(source, bytes):
        if len(source) > MAX_UPLOAD_BYTES:
            raise ValueError("File exceeds the 200 MB upload limit")
        buf: Any = io.BytesIO(source)
    else:
        buf = Path(source)

    if name.endswith((".csv", ".txt")):
        df = pd.read_csv(buf, sep=None, engine="python")
    elif name.endswith(".tsv"):
        df = pd.read_csv(buf, sep="\t")
    elif name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(buf)
    elif name.endswith((".json", ".ndjson", ".jsonl")):
        df = _load_json(buf, lines=name.endswith((".ndjson", ".jsonl")))
    elif name.endswith(".parquet"):
        df = pd.read_parquet(buf)
    else:
        raise ValueError(f"Unsupported file type: {filename or source}")
    df = normalise_columns(df)
    return df, _report(df, filename or str(source))


def _load_json(buf: Any, lines: bool) -> pd.DataFrame:
    raw = buf.read() if hasattr(buf, "read") else Path(buf).read_bytes()
    if lines:
        return pd.read_json(io.BytesIO(raw), lines=True)
    payload = json.loads(raw)
    if isinstance(payload, dict) and payload.get("resourceType") == "Bundle":
        return fhir_bundle_to_frame(payload)
    if isinstance(payload, dict):
        for key in ("data", "records", "patients", "items"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
    return pd.json_normalize(payload)


# --- PostgreSQL ----------------------------------------------------------------

def load_sql(query: str, database_url: str, params: dict[str, Any] | None = None) -> tuple[pd.DataFrame, IngestionReport]:
    """Read from PostgreSQL (or any SQLAlchemy URL). Only read-only SELECT statements are allowed."""
    from sqlalchemy import create_engine, text

    if not re.match(r"^\s*(select|with)\b", query, flags=re.IGNORECASE) or ";" in query.strip().rstrip(";"):
        raise ValueError("Only single read-only SELECT queries are permitted")
    engine = create_engine(database_url, pool_pre_ping=True)
    with engine.connect() as conn:
        if engine.dialect.name == "postgresql":
            conn.execute(text("SET TRANSACTION READ ONLY"))
        df = pd.read_sql(text(query), conn, params=params or {})
    df = normalise_columns(df)
    return df, _report(df, f"sql:{engine.url.render_as_string(hide_password=True)}")


# --- HL7 FHIR R4 ---------------------------------------------------------------

def _age_from_birthdate(birth: str | None) -> int | None:
    if not birth:
        return None
    b = date.fromisoformat(birth[:10])
    today = date.today()
    return today.year - b.year - ((today.month, today.day) < (b.month, b.day))


def fhir_bundle_to_frame(bundle: dict[str, Any]) -> pd.DataFrame:
    """Flatten a FHIR R4 Bundle (Patient + Observation resources) into one row per patient.

    Observations are matched on LOINC codes; the most recent value per code wins.
    """
    patients: dict[str, dict[str, Any]] = {}
    latest: dict[tuple[str, str], str] = {}
    for entry in bundle.get("entry", []):
        res = entry.get("resource", {})
        rtype = res.get("resourceType")
        if rtype == "Patient":
            pid = res.get("id")
            patients.setdefault(pid, {"patient_id": pid})
            patients[pid].update({"sex": res.get("gender"), "age": _age_from_birthdate(res.get("birthDate"))})
        elif rtype == "Observation":
            ref = (res.get("subject") or {}).get("reference", "")
            pid = ref.split("/")[-1]
            when = res.get("effectiveDateTime") or res.get("issued") or ""
            values = _observation_values(res)
            for loinc, value in values:
                feat = LOINC_TO_FEATURE.get(loinc)
                if feat is None:
                    continue
                if when >= latest.get((pid, feat), ""):
                    latest[(pid, feat)] = when
                    patients.setdefault(pid, {"patient_id": pid})[feat] = value
    return pd.DataFrame(list(patients.values()))


def _observation_values(res: dict[str, Any]) -> Iterable[tuple[str, float]]:
    def codes(cc: dict[str, Any]) -> list[str]:
        return [c.get("code") for c in cc.get("coding", []) if c.get("system", "").endswith("loinc.org")]

    if "valueQuantity" in res:
        for code in codes(res.get("code", {})):
            yield code, float(res["valueQuantity"]["value"])
    for comp in res.get("component", []):  # e.g. blood-pressure panel 85354-9
        if "valueQuantity" in comp:
            for code in codes(comp.get("code", {})):
                yield code, float(comp["valueQuantity"]["value"])


class FHIRClient:
    """Minimal async-free FHIR R4 REST client (SMART-on-FHIR bearer token supported)."""

    def __init__(self, base_url: str, token: str | None = None, timeout: float = 30.0):
        headers = {"Accept": "application/fhir+json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        from medpredict.genai.rag import ssl_context

        self.client = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout, verify=ssl_context())

    def _paged(self, path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        url: str | None = path
        while url and len(entries) < 10_000:
            resp = self.client.get(url, params=params if url == path else None)
            resp.raise_for_status()
            bundle = resp.json()
            entries.extend(bundle.get("entry", []))
            url = next((lnk["url"] for lnk in bundle.get("link", []) if lnk.get("relation") == "next"), None)
        return entries

    def fetch_cohort(self, max_patients: int = 200) -> tuple[pd.DataFrame, IngestionReport]:
        patients = self._paged("/Patient", {"_count": min(max_patients, 100)})[:max_patients]
        entries = list(patients)
        loincs = ",".join(f"http://loinc.org|{c}" for c in LOINC_TO_FEATURE)
        for p in patients:
            pid = p["resource"]["id"]
            entries += self._paged("/Observation", {"subject": f"Patient/{pid}", "code": loincs, "_count": 200})
        df = fhir_bundle_to_frame({"resourceType": "Bundle", "entry": entries})
        return df, _report(df, f"fhir:{self.client.base_url}")


# --- Generic EHR export (long / EAV format) ------------------------------------

def ehr_long_to_wide(
    df: pd.DataFrame,
    patient_col: str = "patient_id",
    code_col: str = "code",
    value_col: str = "value",
    time_col: str | None = "timestamp",
    code_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Pivot an Entity-Attribute-Value EHR extract (Epic Clarity, OMOP measurement…) to one row per patient."""
    mapping = {**LOINC_TO_FEATURE, **(code_map or {})}
    d = df.copy()
    d["feature"] = d[code_col].astype(str).map(lambda c: mapping.get(c, _snake(c)))
    if time_col and time_col in d:
        d = d.sort_values(time_col)
    wide = d.groupby([patient_col, "feature"])[value_col].last().unstack()
    wide.columns.name = None
    return wide.reset_index()
