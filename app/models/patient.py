"""
PATIENT PREDICTION MODEL
------------------------
Each row here is one consultation/assessment.
A client can have many of these over multiple visits.

The ML model takes the vitals → returns risk → this table stores the result.
"""

from sqlalchemy import Column, Integer, Float, String, Boolean, DateTime, JSON, ForeignKey
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.database import Base


class PatientPrediction(Base):
    __tablename__ = "patient_predictions"

    id                  = Column(Integer, primary_key=True, index=True)

    # Link to client and attending clinician
    client_id           = Column(Integer, ForeignKey("clients.id"), nullable=False)
    clinician_id        = Column(Integer, ForeignKey("clinicians.id"), nullable=False)
    client              = relationship("Client", back_populates="predictions")

    # Vitals entered during consultation
    age                 = Column(Float)
    hypertension        = Column(Boolean)
    heart_disease       = Column(Boolean)
    smoking_history     = Column(String)
    bmi                 = Column(Float)
    hba1c_level         = Column(Float)
    blood_glucose_level = Column(Float)

    # Prediction results
    model_used          = Column(String)
    diabetes_risk       = Column(Boolean)
    risk_probability    = Column(Float)
    risk_category       = Column(String)         # "Low" | "Moderate" | "High"

    # SHAP explainability snapshot
    shap_values         = Column(JSON, nullable=True)
    top_factors         = Column(JSON, nullable=True)
    recommendations     = Column(JSON, nullable=True)

    notes               = Column(String, nullable=True)
    created_at          = Column(DateTime(timezone=True), server_default=func.now())
