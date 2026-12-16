"""Configuration centralisée de l'application.

Toutes les valeurs peuvent être surchargées par variables d'environnement
ou par un fichier `.env` (voir `.env.example`).
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Paramètres de la plateforme, validés au démarrage."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "Plateforme d'Intelligence Artificielle"
    app_version: str = "0.1.0"
    app_env: Literal["development", "test", "production"] = "development"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"

    # Persistance
    database_url: str = "sqlite:///./data/platform.db"
    artifacts_dir: Path = Path("./artifacts")
    upload_dir: Path = Path("./data/uploads")

    # Modèles & inférence
    max_batch_size: int = Field(default=32, ge=1, le=256)
    max_upload_size_mb: int = Field(default=10, ge=1, le=100)
    max_document_chars: int = Field(default=2_000_000, ge=1_000, le=20_000_000)
    default_top_k: int = Field(default=4, ge=1, le=20)
    min_retrieval_score: float = Field(default=0.05, ge=0.0, le=1.0)
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)
    auto_bootstrap: bool = True

    # Sécurité (optionnelle)
    api_key: str | None = None

    # CORS
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://localhost:5173"]
    )

    @field_validator("api_v1_prefix")
    @classmethod
    def normalize_prefix(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value.startswith("/"):
            value = f"/{value}"
        if value == "/":
            raise ValueError("api_v1_prefix ne peut pas être la racine '/'")
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def empty_api_key_is_none(cls, value: str | None) -> str | None:
        if isinstance(value, str):
            value = value.strip()
            return value or None
        return value

    @model_validator(mode="after")
    def validate_chunking(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap doit être strictement inférieur à chunk_size")
        return self

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        """Crée les dossiers de travail si nécessaire."""
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite:///"):
            db_path = Path(self.database_url.removeprefix("sqlite:///"))
            if db_path.parent:
                db_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Retourne l'instance unique de configuration (mise en cache)."""
    return Settings()
