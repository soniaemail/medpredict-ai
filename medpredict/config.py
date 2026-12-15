"""Centralised, environment-driven configuration (12-factor)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="MEDPREDICT_", extra="ignore")

    env: str = Field("development", description="development | staging | production")
    debug: bool = False

    # --- Storage -------------------------------------------------------------
    database_url: str = f"sqlite:///{(ROOT_DIR / 'artifacts' / 'medpredict.db').as_posix()}"
    redis_url: str | None = None
    artifacts_dir: Path = ROOT_DIR / "artifacts"

    # --- Security ------------------------------------------------------------
    jwt_secret: str = "change-me-in-production-use-a-64-char-random-secret-0123456789"  # noqa: S105 - dev default, refused in production
    jwt_algorithm: str = "HS256"
    access_token_minutes: int = 30
    refresh_token_days: int = 7
    # base64-encoded 32-byte keys, "kid:key" comma separated; first one encrypts.
    encryption_keys: str = "k1:MDEyMzQ1Njc4OTAxMjM0NTY3ODkwMTIzNDU2Nzg5MDE="
    cors_origins: list[str] = ["http://localhost:8501", "http://localhost:3000"]
    # External identity provider (OIDC: Microsoft Entra ID, Keycloak, Okta, AWS Cognito)
    oidc_issuer: str | None = None
    oidc_audience: str | None = None
    oidc_jwks_url: str | None = None
    oidc_role_claim: str = "roles"
    # Bootstrap admin (first start only; change immediately)
    bootstrap_admin_email: str = "admin@medpredict.local"
    bootstrap_admin_password: str | None = None

    # --- MLOps ---------------------------------------------------------------
    mlflow_tracking_uri: str | None = None  # e.g. http://mlflow:5000 ; None -> local ./artifacts/mlruns
    mlflow_experiment: str = "medpredict"

    # --- Generative AI -------------------------------------------------------
    anthropic_api_key: str | None = Field(None, validation_alias="ANTHROPIC_API_KEY")
    llm_model: str = "claude-opus-5-5"
    llm_effort: str = "medium"
    llm_enabled: bool = True
    ncbi_api_key: str | None = None
    ncbi_email: str | None = None

    # --- Clinical thresholds (probability) ----------------------------------
    risk_moderate: float = 0.10
    risk_high: float = 0.20

    # --- Dashboard ------------------------------------------------------------
    api_url: str | None = None  # when set, the dashboard calls the API instead of the library

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def rag_dir(self) -> Path:
        return self.artifacts_dir / "rag"

    @property
    def is_production(self) -> bool:
        return self.env == "production"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    for d in (s.artifacts_dir, s.models_dir, s.rag_dir):
        d.mkdir(parents=True, exist_ok=True)
    return s
