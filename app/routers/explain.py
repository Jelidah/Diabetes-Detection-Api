from fastapi import APIRouter, Depends, HTTPException
from app.schemas.diabetes import ExplainRequest, ExplainResponse
from app.services.ml_service import get_exact_shap
from app.dependencies import get_current_clinician

router = APIRouter()

@router.post("/", response_model=ExplainResponse,
             summary="Get SHAP explanation for a prediction")
def explain_prediction(payload: ExplainRequest, _user=Depends(get_current_clinician)):
    try:
        result = get_exact_shap(
            data={
                "gender": "Male",  # gender comes from client record
                "age": payload.age,
                "hypertension": payload.hypertension,
                "heart_disease": payload.heart_disease,
                "smoking_history": payload.smoking_history,
                "bmi": payload.bmi,
                "hba1c_level": payload.hba1c_level,
                "blood_glucose_level": payload.blood_glucose_level,
            },
            model_name=payload.model,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return ExplainResponse(**result)
