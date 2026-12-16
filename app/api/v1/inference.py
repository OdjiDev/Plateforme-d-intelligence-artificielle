from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.core.config import Settings
from app.schemas.inference import InferenceRequest, InferenceResponse
from app.services.inference_service import InferenceService

router = APIRouter(prefix="/inference", tags=["Inférence"])


def get_inference_service(request: Request, db: Session = Depends(get_db)) -> InferenceService:
    settings: Settings = request.app.state.settings
    return InferenceService(db, request.app.state.model_runtime, settings)


@router.post(
    "/predict",
    response_model=InferenceResponse,
    summary="Exécuter une prédiction (batch)",
)
def predict(
    payload: InferenceRequest,
    service: InferenceService = Depends(get_inference_service),
) -> InferenceResponse:
    return service.predict(payload)
