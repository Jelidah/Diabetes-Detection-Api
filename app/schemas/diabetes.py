from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum


class SmokingHistoryEnum(str, Enum):
    never = "never"
    no_info = "No Info"
    current = "current"
    former = "former"
    ever = "ever"
    not_current = "not current"


# Random Forest had the best ROC-AUC (0.964) — used for all predictions
BEST_MODEL = "random_forest"


# ── Consultation / Prediction ─────────────────────────────────────────────────

class ConsultationInput(BaseModel):
    """Vitals entered by clinician during consultation. Model is chosen automatically."""
    client_id: int
    age: float = Field(..., ge=0, le=120)
    hypertension: bool
    heart_disease: bool
    smoking_history: SmokingHistoryEnum
    bmi: float = Field(..., ge=10.0, le=70.0)
    hba1c_level: float = Field(..., ge=3.5, le=15.0, description="HbA1c (%)")
    blood_glucose_level: float = Field(..., ge=50, le=500, description="mg/dL")
    notes: Optional[str] = None

    model_config = {"use_enum_values": True}


class RiskFactor(BaseModel):
    feature: str
    display_name: str
    value: float
    shap_value: float
    impact: str


class ConsultationResponse(BaseModel):
    record_id: int
    client_id: int
    client_name: str
    diabetes_risk: bool
    risk_probability: float
    risk_percentage: float
    risk_category: str
    verdict: str
    model_used: str
    top_factors: List[RiskFactor]
    recommendations: List[str]
    created_at: datetime


# ── Model Comparison ──────────────────────────────────────────────────────────

class ModelMetrics(BaseModel):
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float


class ModelComparisonResponse(BaseModel):
    models: List[ModelMetrics]
    best_model: str
    feature_importances: Dict[str, float]
    dataset_info: Dict[str, Any]


# ── Explain ───────────────────────────────────────────────────────────────────

class ExplainRequest(BaseModel):
    client_id: int
    age: float = Field(..., ge=0, le=120)
    hypertension: bool
    heart_disease: bool
    smoking_history: SmokingHistoryEnum
    bmi: float = Field(..., ge=10.0, le=70.0)
    hba1c_level: float = Field(..., ge=3.5, le=15.0)
    blood_glucose_level: float = Field(..., ge=50, le=500)

    model_config = {"use_enum_values": True}


class ExplainResponse(BaseModel):
    prediction: bool
    probability: float
    base_value: float
    shap_values: Dict[str, float]
    feature_values: Dict[str, float]
    summary: str


# ── History ───────────────────────────────────────────────────────────────────

class PredictionHistoryItem(BaseModel):
    id: int
    client_id: int
    age: float
    bmi: float
    hba1c_level: float
    blood_glucose_level: float
    diabetes_risk: bool
    risk_probability: float
    risk_category: str
    model_used: str
    notes: Optional[str]
    recommendations: Optional[List[str]]
    created_at: datetime

    model_config = {"from_attributes": True}