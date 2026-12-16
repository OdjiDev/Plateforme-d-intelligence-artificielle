from fastapi import APIRouter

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
api_router.include_router(health.router)
api_router.include_router(models.router)
api_router.include_router(inference.router)
api_router.include_router(evaluations.router)
api_router.include_router(documents.router)
api_router.include_router(rag.router)
api_router.include_router(conversations.router)
api_router.include_router(chat.router)
