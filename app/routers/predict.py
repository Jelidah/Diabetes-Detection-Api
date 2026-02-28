import traceback
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.patient import PatientPrediction
from app.models.client import Client
from app.models.clinician import Clinician
from app.schemas.diabetes import ConsultationInput, ConsultationResponse, PredictionHistoryItem, BEST_MODEL
from app.services.ml_service import predict
from app.dependencies import get_current_clinician
from typing import List

router = APIRouter()


def _verdict(risk_category: str, diabetes_risk: bool) -> str:
    if diabetes_risk and risk_category == "High":
        return "Likely has Diabetes"
    elif risk_category in ("High", "Moderate"):
        return "At Risk"
    else:
        return "Unlikely to have Diabetes"


@router.post("/", response_model=ConsultationResponse, status_code=201)
def run_consultation(
    payload: ConsultationInput,
    db: Session = Depends(get_db),
    current_user: Clinician = Depends(get_current_clinician),
):
    # 1. Verify client exists
    client = db.query(Client).filter(Client.id == payload.client_id).first()
    if not client:
        raise HTTPException(status_code=404, detail="Client not found.")

    # 2. Run ML prediction — catch ALL exceptions and return the real message
    try:
        result = predict(
            data={
                "gender": client.gender,
                "age": payload.age,
                "hypertension": payload.hypertension,
                "heart_disease": payload.heart_disease,
                "smoking_history": payload.smoking_history,
                "bmi": payload.bmi,
                "hba1c_level": payload.hba1c_level,
                "blood_glucose_level": payload.blood_glucose_level,
            },
            model_name=BEST_MODEL,
        )
    except Exception as e:
        traceback.print_exc()   # prints full traceback to your terminal
        raise HTTPException(status_code=500, detail=f"ML prediction error: {str(e)}")

    # 3. Save to database
    try:
        record = PatientPrediction(
            client_id=payload.client_id,
            clinician_id=current_user.id,
            age=payload.age,
            hypertension=payload.hypertension,
            heart_disease=payload.heart_disease,
            smoking_history=payload.smoking_history,
            bmi=payload.bmi,
            hba1c_level=payload.hba1c_level,
            blood_glucose_level=payload.blood_glucose_level,
            model_used=BEST_MODEL,
            diabetes_risk=result["diabetes_risk"],
            risk_probability=result["risk_probability"],
            risk_category=result["risk_category"],
            shap_values=result["shap_values"],
            top_factors=result["top_factors"],
            recommendations=result["recommendations"],
            notes=payload.notes,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
    except Exception as e:
        db.rollback()
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")

    return ConsultationResponse(
        record_id=record.id,
        client_id=client.id,
        client_name=client.full_name,
        diabetes_risk=result["diabetes_risk"],
        risk_probability=result["risk_probability"],
        risk_percentage=result["risk_percentage"],
        risk_category=result["risk_category"],
        verdict=_verdict(result["risk_category"], result["diabetes_risk"]),
        model_used=result["model_used"],
        top_factors=result["top_factors"],
        recommendations=result["recommendations"],
        created_at=record.created_at,
    )


@router.get("/client/{client_id}", response_model=List[PredictionHistoryItem])
def get_client_predictions(
    client_id: int,
    db: Session = Depends(get_db),
    _user: Clinician = Depends(get_current_clinician),
):
    client = db.query(Client).filter(Client.id == client_id).first()
    if not client:
        raise HTTPException(status_code=404, detail="Client not found.")

    return (
        db.query(PatientPrediction)
        .filter(PatientPrediction.client_id == client_id)
        .order_by(PatientPrediction.created_at.desc())
        .all()
    )
