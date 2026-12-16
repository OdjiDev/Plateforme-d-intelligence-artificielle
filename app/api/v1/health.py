from fastapi import APIRouter, Request, Response, status
from sqlalchemy import text

from app.schemas.health import HealthResponse, ReadinessResponse

router = APIRouter(tags=["Santé"])


@router.get("/health", response_model=HealthResponse, summary="État de l'API")
def health(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    return HealthResponse(
        app=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
    )


@router.get(
    "/health/ready",
    response_model=ReadinessResponse,
    summary="Vérifie la disponibilité de la base de données",
)
def readiness(request: Request, response: Response) -> ReadinessResponse:
    try:
        with request.app.state.engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return ReadinessResponse(status="degraded", database="unavailable")
    return ReadinessResponse(status="ready", database="ok")
