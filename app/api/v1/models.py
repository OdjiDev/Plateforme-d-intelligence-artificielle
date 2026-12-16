from fastapi import APIRouter, Depends, Query, Request, Response, status
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.models.enums import ModelStatus, ModelTask
from app.schemas.model import ModelCreate, ModelListResponse, ModelRead, ModelUpdate
from app.services.model_service import ModelService

router = APIRouter(prefix="/models", tags=["Modèles"])


def get_model_service(request: Request, db: Session = Depends(get_db)) -> ModelService:
    runtime = getattr(request.app.state, "model_runtime", None)
    return ModelService(db, runtime)


@router.post(
    "",
    response_model=ModelRead,
    status_code=status.HTTP_201_CREATED,
    summary="Enregistrer un modèle",
)
def register_model(
    payload: ModelCreate,
    service: ModelService = Depends(get_model_service),
) -> ModelRead:
    return service.register_model(payload)


@router.get("", response_model=ModelListResponse, summary="Lister les modèles")
def list_models(
    task: ModelTask | None = Query(default=None),
    model_status: ModelStatus | None = Query(default=None, alias="status"),
    name: str | None = Query(default=None, min_length=2, max_length=100),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    service: ModelService = Depends(get_model_service),
) -> ModelListResponse:
    return service.list_models(
        task=task,
        status=model_status,
        name=name,
        limit=limit,
        offset=offset,
    )


@router.get("/{model_id}", response_model=ModelRead, summary="Détail d'un modèle")
def get_model(
    model_id: str,
    service: ModelService = Depends(get_model_service),
) -> ModelRead:
    return service.get_model_read(model_id)


@router.patch("/{model_id}", response_model=ModelRead, summary="Mettre à jour les métadonnées")
def update_model(
    model_id: str,
    payload: ModelUpdate,
    service: ModelService = Depends(get_model_service),
) -> ModelRead:
    return service.update_model(model_id, payload)


@router.delete(
    "/{model_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Supprimer un modèle inactif",
)
def delete_model(
    model_id: str,
    service: ModelService = Depends(get_model_service),
) -> Response:
    service.delete_model(model_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{model_id}/activate",
    response_model=ModelRead,
    summary="Activer une version en production",
)
def activate_model(
    model_id: str,
    service: ModelService = Depends(get_model_service),
) -> ModelRead:
    return service.activate_model(model_id)


@router.post(
    "/{model_id}/unload",
    response_model=ModelRead,
    summary="Décharger un modèle de la mémoire",
)
def unload_model(
    model_id: str,
    service: ModelService = Depends(get_model_service),
) -> ModelRead:
    return service.unload_model(model_id)
