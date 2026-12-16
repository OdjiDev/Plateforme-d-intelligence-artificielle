from fastapi import APIRouter

from app.api.v1 import documents, evaluations, health, inference, models

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(models.router)
api_router.include_router(inference.router)
api_router.include_router(evaluations.router)
api_router.include_router(documents.router)
