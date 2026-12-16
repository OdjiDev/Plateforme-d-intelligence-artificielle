from fastapi import APIRouter, Depends

from app.api.deps import require_api_key
from app.api.v1 import (
    chat,
    conversations,
    documents,
    evaluations,
    health,
    inference,
    models,
    rag,
)

api_router = APIRouter()

# Les sondes de santé restent publiques pour les orchestrateurs (Docker, K8s).
api_router.include_router(health.router)

# Toutes les routes métier sont protégées si API_KEY est configurée.
protected = [Depends(require_api_key)]
api_router.include_router(models.router, dependencies=protected)
api_router.include_router(inference.router, dependencies=protected)
api_router.include_router(evaluations.router, dependencies=protected)
api_router.include_router(documents.router, dependencies=protected)
api_router.include_router(rag.router, dependencies=protected)
api_router.include_router(conversations.router, dependencies=protected)
api_router.include_router(chat.router, dependencies=protected)
