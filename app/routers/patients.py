from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from typing import Optional
from app.schemas.diabetes import PatientHistoryItem, PatientListResponse
from app.models.patient import PatientPrediction
from app.database import get_db

router = APIRouter()


@router.get("/", response_model=PatientListResponse, summary="List all patient prediction records")
def list_patients(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    patient_ref: Optional[str] = None,
    risk_category: Optional[str] = None,
    db: Session = Depends(get_db),
):
    """
    Retrieve saved patient prediction records with optional filters:
    - **patient_ref**: filter by patient reference ID
    - **risk_category**: filter by `Low`, `Moderate`, or `High`
    - Supports pagination via `skip` and `limit`
    """
    query = db.query(PatientPrediction)
    if patient_ref:
        query = query.filter(PatientPrediction.patient_ref == patient_ref)
    if risk_category:
        query = query.filter(PatientPrediction.risk_category == risk_category)

    total = query.count()
    records = query.order_by(PatientPrediction.created_at.desc()).offset(skip).limit(limit).all()
    return PatientListResponse(total=total, records=records)


@router.get("/{record_id}", response_model=PatientHistoryItem, summary="Get a single prediction record")
def get_patient(record_id: int, db: Session = Depends(get_db)):
    record = db.query(PatientPrediction).filter(PatientPrediction.id == record_id).first()
    if not record:
        raise HTTPException(status_code=404, detail=f"Record {record_id} not found.")
    return record


@router.delete("/{record_id}", summary="Delete a patient prediction record")
def delete_patient(record_id: int, db: Session = Depends(get_db)):
    record = db.query(PatientPrediction).filter(PatientPrediction.id == record_id).first()
    if not record:
        raise HTTPException(status_code=404, detail=f"Record {record_id} not found.")
    db.delete(record)
    db.commit()
    return {"message": f"Record {record_id} deleted successfully."}


@router.get("/stats/summary", summary="Get aggregate statistics on stored predictions")
def prediction_stats(db: Session = Depends(get_db)):
    """Returns breakdown of stored predictions by risk category and model used."""
    from sqlalchemy import func

    total = db.query(PatientPrediction).count()
    by_risk = (
        db.query(PatientPrediction.risk_category, func.count())
        .group_by(PatientPrediction.risk_category)
        .all()
    )
    by_model = (
        db.query(PatientPrediction.model_used, func.count())
        .group_by(PatientPrediction.model_used)
        .all()
    )
    diabetic = db.query(PatientPrediction).filter(PatientPrediction.diabetes_risk == True).count()
    return {
        "total_predictions": total,
        "diabetic_predictions": diabetic,
        "non_diabetic_predictions": total - diabetic,
        "by_risk_category": {k: v for k, v in by_risk},
        "by_model": {k: v for k, v in by_model},
    }
