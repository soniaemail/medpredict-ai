"""MLOps: experiment tracking (MLflow) and a versioned model registry.

* :class:`ExperimentTracker` logs params/metrics/artifacts to MLflow when it is installed
  (remote server via ``MEDPREDICT_MLFLOW_TRACKING_URI`` or a local ``./artifacts/mlruns``),
  and always mirrors runs to JSON so the dashboard works without an MLflow server.
* :class:`ModelRegistry` stores joblib artefacts + a model card per version and keeps a
  ``production`` alias per disease (promotion / rollback), mirrored to the MLflow registry.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import uuid
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

from medpredict.config import get_settings

log = logging.getLogger(__name__)


def _mlflow():
    try:
        import mlflow

        return mlflow
    except ImportError:  # pragma: no cover - optional
        return None


@dataclass
class RunRecord:
    run_id: str
    experiment: str
    name: str
    started_at: str
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    status: str = "RUNNING"


class ExperimentTracker:
    def __init__(self, experiment: str | None = None):
        s = get_settings()
        self.experiment = experiment or s.mlflow_experiment
        self.runs_dir = s.artifacts_dir / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.mlflow = _mlflow()
        if self.mlflow:
            uri = s.mlflow_tracking_uri or f"sqlite:///{(s.artifacts_dir / 'mlflow.db').resolve().as_posix()}"
            try:
                self.mlflow.set_tracking_uri(uri)
                self.mlflow.set_experiment(self.experiment)
            except Exception as exc:  # server unreachable -> JSON only
                log.warning("MLflow unavailable (%s); falling back to JSON tracking", exc)
                self.mlflow = None

    @contextlib.contextmanager
    def run(self, name: str, tags: dict[str, str] | None = None) -> Iterator[RunRecord]:
        rec = RunRecord(uuid.uuid4().hex[:12], self.experiment, name, datetime.now(UTC).isoformat(), tags=tags or {})
        ctx = self.mlflow.start_run(run_name=name, tags=tags) if self.mlflow else contextlib.nullcontext()
        with ctx as active:
            if active is not None:
                rec.run_id = active.info.run_id
            try:
                yield rec
                rec.status = "FINISHED"
            except Exception:
                rec.status = "FAILED"
                raise
            finally:
                if self.mlflow:
                    self.mlflow.log_params({k: str(v)[:250] for k, v in rec.params.items()})
                    self.mlflow.log_metrics({k: float(v) for k, v in rec.metrics.items()})
                    for a in rec.artifacts:
                        with contextlib.suppress(Exception):
                            self.mlflow.log_artifact(a)
                (self.runs_dir / f"{rec.run_id}.json").write_text(json.dumps(asdict(rec), indent=2, default=str))

    def list_runs(self) -> list[dict[str, Any]]:
        runs = [json.loads(p.read_text()) for p in self.runs_dir.glob("*.json")]
        return sorted(runs, key=lambda r: r["started_at"], reverse=True)


class ModelRegistry:
    """File-based registry: ``models/<name>/v<N>/{model.joblib, card.json}`` + ``aliases.json``."""

    def __init__(self, root: Path | None = None):
        self.root = root or get_settings().models_dir
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, name: str) -> Path:
        return self.root / name

    def versions(self, name: str) -> list[int]:
        d = self._dir(name)
        return sorted(int(p.name[1:]) for p in d.glob("v*") if p.name[1:].isdigit()) if d.exists() else []

    def register(self, name: str, model: Any, card: dict[str, Any], promote: bool = True) -> int:
        version = (self.versions(name) or [0])[-1] + 1
        vdir = self._dir(name) / f"v{version}"
        vdir.mkdir(parents=True, exist_ok=True)
        path = vdir / "model.joblib"
        joblib.dump(model, path, compress=3)
        card = {**card, "name": name, "version": version, "created_at": datetime.now(UTC).isoformat(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        (vdir / "card.json").write_text(json.dumps(card, indent=2, default=str))
        if promote:
            self.set_alias(name, "production", version)
        mlflow = _mlflow()
        if mlflow and card.get("mlflow_run_id"):
            with contextlib.suppress(Exception):
                mlflow.register_model(f"runs:/{card['mlflow_run_id']}/model", f"medpredict-{name}")
        return version

    def _aliases(self, name: str) -> dict[str, int]:
        f = self._dir(name) / "aliases.json"
        return json.loads(f.read_text()) if f.exists() else {}

    def set_alias(self, name: str, alias: str, version: int) -> None:
        if version not in self.versions(name):
            raise ValueError(f"{name} v{version} does not exist")
        aliases = self._aliases(name) | {alias: version}
        (self._dir(name) / "aliases.json").write_text(json.dumps(aliases))

    def resolve(self, name: str, ref: str | int = "production") -> int | None:
        if isinstance(ref, int):
            return ref
        v = self._aliases(name).get(ref)
        return v if v is not None else (self.versions(name) or [None])[-1]

    def load(self, name: str, ref: str | int = "production") -> tuple[Any, dict[str, Any]]:
        version = self.resolve(name, ref)
        if version is None:
            raise FileNotFoundError(f"No registered model named '{name}'")
        vdir = self._dir(name) / f"v{version}"
        path = vdir / "model.joblib"
        card = json.loads((vdir / "card.json").read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != card["sha256"]:
            raise RuntimeError(f"Integrity check failed for {name} v{version}")  # tampered artefact
        return joblib.load(path), card

    def card(self, name: str, ref: str | int = "production") -> dict[str, Any] | None:
        version = self.resolve(name, ref)
        f = self._dir(name) / f"v{version}" / "card.json"
        return json.loads(f.read_text()) if version and f.exists() else None

    def list_models(self) -> list[dict[str, Any]]:
        out = []
        for d in sorted(p for p in self.root.iterdir() if p.is_dir()):
            aliases = self._aliases(d.name)
            for v in self.versions(d.name):
                card = json.loads((d / f"v{v}" / "card.json").read_text())
                out.append({"name": d.name, "version": v, "aliases": [a for a, x in aliases.items() if x == v],
                            "algorithm": card.get("algorithm"), "metrics": card.get("test_metrics", {}),
                            "created_at": card.get("created_at")})
        return out
