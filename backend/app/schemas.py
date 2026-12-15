"""Pydantic v2 request/response models (OpenAPI contract)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

Disease = Literal["diabetes", "cardiovascular", "kidney", "hypertension", "cancer"]
RoleName = Literal["admin", "clinician", "researcher", "patient"]


class Token(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"  # noqa: S105 - OAuth2 token type, not a secret
    expires_in: int
    role: str


class RefreshRequest(BaseModel):
    refresh_token: str


class UserCreate(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=2, max_length=200)
    password: str = Field(min_length=12, max_length=128)
    role: RoleName
    org_id: str | None = None
    patient_id: str | None = None


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    email: str
    full_name: str
    role: str
    org_id: str | None
    is_active: bool


class ClinicalFeatures(BaseModel):
    """De-identified feature vector. Ranges = physiologically plausible bounds (422 outside)."""

    age: float = Field(..., ge=18, le=110)
    sex: Literal["female", "male"]
    bmi: float | None = Field(None, ge=12, le=70)
    systolic_bp: float | None = Field(None, ge=70, le=260)
    diastolic_bp: float | None = Field(None, ge=40, le=160)
    heart_rate: float | None = Field(None, ge=30, le=220)
    glucose: float | None = Field(None, ge=40, le=600, description="Fasting glucose, mg/dL")
    hba1c: float | None = Field(None, ge=3.5, le=18, description="%")
    cholesterol: float | None = Field(None, ge=80, le=500)
    hdl: float | None = Field(None, ge=10, le=150)
    ldl: float | None = Field(None, ge=20, le=400)
    triglycerides: float | None = Field(None, ge=20, le=2000)
    creatinine: float | None = Field(None, ge=0.2, le=15, description="mg/dL")
    egfr: float | None = Field(None, ge=2, le=160)
    crp: float | None = Field(None, ge=0, le=300)
    smoking: Literal["never", "former", "current"] | None = None
    physical_activity: Literal["low", "moderate", "high"] | None = None
    alcohol_units_week: float | None = Field(None, ge=0, le=150)
    family_history_diabetes: int | None = Field(None, ge=0, le=1)
    family_history_cvd: int | None = Field(None, ge=0, le=1)
    family_history_cancer: int | None = Field(None, ge=0, le=1)

    model_config = ConfigDict(json_schema_extra={"example": {
        "age": 58, "sex": "male", "bmi": 31.2, "systolic_bp": 148, "diastolic_bp": 92, "glucose": 118, "hba1c": 6.2,
        "cholesterol": 232, "hdl": 38, "ldl": 158, "triglycerides": 210, "creatinine": 1.1, "egfr": 74, "crp": 4.2,
        "smoking": "current", "physical_activity": "low", "alcohol_units_week": 10,
        "family_history_diabetes": 1, "family_history_cvd": 0, "family_history_cancer": 0}})


class RiskRequest(BaseModel):
    features: ClinicalFeatures
    diseases: list[Disease] | None = None
    explain: bool = True


class PatientCreate(BaseModel):
    mrn: str = Field(min_length=3, max_length=40)
    first_name: str = Field(min_length=1, max_length=100)
    last_name: str = Field(min_length=1, max_length=100)
    birth_date: date
    sex: Literal["female", "male"]
    smoking: Literal["never", "former", "current"] | None = None
    physical_activity: Literal["low", "moderate", "high"] | None = None
    family_history: dict[str, int] = Field(default_factory=dict)
    consent_ai_processing: bool = Field(..., description="Explicit consent (GDPR art. 9(2)(a)) for AI risk scoring")

    @field_validator("birth_date")
    @classmethod
    def _adult(cls, v: date) -> date:
        if v > date.today():
            raise ValueError("birth_date is in the future")
        return v


class PatientOut(BaseModel):
    id: str
    pseudonym: str
    mrn: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    birth_date: str | None = None
    sex: str
    age: int | None = None
    created_at: datetime


class ObservationIn(BaseModel):
    code: str = Field(description="Canonical feature name, e.g. 'hba1c'")
    value: float
    effective_at: datetime | None = None
    source: str = "manual"


class ObservationOut(ObservationIn):
    model_config = ConfigDict(from_attributes=True)
    id: str
    loinc: str | None
    unit: str | None


class ConsentIn(BaseModel):
    purpose: Literal["care", "ai_risk_scoring", "research", "llm_processing"]
    granted: bool
    legal_basis: str = "explicit_consent"


class DatasetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    name: str
    rows: int
    columns: int
    status: str
    source: str
    parent_id: str | None
    created_at: datetime
    report: dict[str, Any] = {}


class CleanRequest(BaseModel):
    outlier_method: Literal["iqr", "zscore", "modified_zscore", "isolation_forest"] = "iqr"
    outlier_action: Literal["flag", "nan", "clip"] = "nan"
    imputation: Literal["median", "mean", "knn", "iterative", "drop"] = "median"


class TrainRequest(BaseModel):
    dataset_id: str
    disease: Disease
    models: list[str] | None = None
    cv_folds: int = Field(5, ge=2, le=10)


class GroupTestRequest(BaseModel):
    variable: str
    group: str


class RegressionRequest(BaseModel):
    outcome: str
    predictors: list[str] = Field(min_length=1)


class SurvivalRequest(BaseModel):
    duration: str = "followup_months"
    event: str = "cvd_event"
    group: str | None = None
    covariates: list[str] = []


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[dict[str, str]] = Field(default_factory=list, max_length=40)
    patient_id: str | None = None
    use_rag: bool = True


class RAGRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(6, ge=1, le=20)


class RAGBuildRequest(BaseModel):
    queries: list[str] | None = None
    per_query: int = Field(25, ge=1, le=200)


class ReportRequest(BaseModel):
    language: Literal["English", "French", "German"] = "English"
    use_llm: bool = True
