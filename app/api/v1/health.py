from fastapi import APIRouter, Request

from app.schemas.health import HealthResponse

router = APIRouter(tags=["Santé"])


@router.get("/health", response_model=HealthResponse, summary="État de l'API")
def health(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    return HealthResponse(
        app=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
    )
