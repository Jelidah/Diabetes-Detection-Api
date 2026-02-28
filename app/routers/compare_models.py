from fastapi import APIRouter, Depends
from app.schemas.diabetes import ModelComparisonResponse
from app.services.ml_service import get_model_comparison
from app.dependencies import get_current_clinician

router = APIRouter()

@router.get("/", response_model=ModelComparisonResponse,
            summary="Compare all trained ML model performances")
def compare_models(_user=Depends(get_current_clinician)):
    return get_model_comparison()
