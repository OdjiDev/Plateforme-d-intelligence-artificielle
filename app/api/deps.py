import hmac
from collections.abc import Iterator

from fastapi import Request, Security
from fastapi.security import APIKeyHeader
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import UnauthorizedError

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_settings_from_app(request: Request) -> Settings:
    return request.app.state.settings


def get_db(request: Request) -> Iterator[Session]:
    session_factory = request.app.state.session_factory
    with session_factory() as session:
        yield session


def require_api_key(
    request: Request,
    provided_key: str | None = Security(API_KEY_HEADER),
) -> None:
    """Protège l'API si ``API_KEY`` est configurée.

    Sans clé configurée, l'API reste ouverte : pratique pour la démonstration
    locale. En production, renseignez ``API_KEY`` et envoyez l'en-tête
    ``X-API-Key`` à chaque requête.
    """
    expected_key = request.app.state.settings.api_key
    if not expected_key:
        return
    if provided_key is None or not hmac.compare_digest(provided_key, expected_key):
        raise UnauthorizedError("Clé d'API manquante ou invalide.")
