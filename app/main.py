"""Point d'entrée FastAPI de la plateforme d'intelligence artificielle."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.router import api_router
from app.core.config import Settings, get_settings
from app.core.database import create_engine_and_session_factory, init_db
from app.core.exceptions import register_exception_handlers
from app.ml.registry import ModelRuntime
from app.services.bootstrap import ensure_builtin_models
from app.services.retrieval import RagIndex

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    settings.ensure_directories()

    engine, session_factory = create_engine_and_session_factory(settings.database_url)
    app.state.engine = engine
    app.state.session_factory = session_factory
    init_db(engine)

    runtime = ModelRuntime(settings.artifacts_dir)
    app.state.model_runtime = runtime
    app.state.rag_index = RagIndex(session_factory)
    if settings.auto_bootstrap:
        with session_factory() as db:
            ensure_builtin_models(db, runtime)

    yield

    engine.dispose()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Fabrique l'application, injectable dans les tests."""
    settings = settings or get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "API de la plateforme : inférence, gestion de modèles, évaluation, "
            "recherche documentaire RAG et historique de conversations."
        ),
        debug=settings.debug,
        lifespan=lifespan,
    )
    app.state.settings = settings
    register_exception_handlers(app)

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.get("/", tags=["Accueil"], summary="Point d'entrée de la plateforme")
    def root() -> dict[str, str]:
        return {
            "name": settings.app_name,
            "version": settings.app_version,
            "docs": "/docs",
            "ui": "/ui/",
            "health": f"{settings.api_v1_prefix}/health",
            "api": settings.api_v1_prefix,
        }

    app.include_router(api_router, prefix=settings.api_v1_prefix)
    app.mount("/ui", StaticFiles(directory=STATIC_DIR, html=True), name="ui")
    return app


app = create_app()
