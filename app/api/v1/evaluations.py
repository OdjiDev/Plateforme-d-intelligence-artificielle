from fastapi import APIRouter, Depends, Query, Request, Response, status
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.core.config import Settings
from app.schemas.evaluation import EvaluationListResponse, EvaluationRead, EvaluationRequest
from app.services.evaluation_service import EvaluationService

router = APIRouter(prefix="/evaluations", tags=["Évaluations"])


def get_evaluation_service(
    request: Request,
    db: Session = Depends(get_db),
) -> EvaluationService:
    settings: Settings = request.app.state.settings
    return EvaluationService(db, request.app.state.model_runtime, settings)


@router.post(
    "",
    response_model=EvaluationRead,
    status_code=status.HTTP_201_CREATED,
    summary="Évaluer un modèle sur un jeu de données",
)
def create_evaluation(
    payload: EvaluationRequest,
    service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluationRead:
    return service.run_evaluation(payload)


@router.get("", response_model=EvaluationListResponse, summary="Lister les évaluations")
def list_evaluations(
    model_id: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluationListResponse:
    return service.list_evaluations(model_id=model_id, limit=limit, offset=offset)


@router.get("/{evaluation_id}", response_model=EvaluationRead, summary="Détail d'une évaluation")
def get_evaluation(
    evaluation_id: str,
    service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluationRead:
    return service.get_evaluation(evaluation_id)


@router.delete(
    "/{evaluation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Supprimer une évaluation",
)
def delete_evaluation(
    evaluation_id: str,
    service: EvaluationService = Depends(get_evaluation_service),
) -> Response:
    service.delete_evaluation(evaluation_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
