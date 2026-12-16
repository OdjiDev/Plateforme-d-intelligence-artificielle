"""Exceptions métier et traduction uniforme en réponses HTTP."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


class AppError(Exception):
    """Erreur applicative connue, porteuse d'un statut HTTP."""

    status_code = 400

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


class NotFoundError(AppError):
    status_code = 404

    def __init__(self, resource: str, identifier: object | None = None) -> None:
        message = f"{resource} introuvable"
        if identifier is not None:
            message = f"{message} : {identifier}"
        super().__init__(message)


class ConflictError(AppError):
    status_code = 409


class UnprocessableEntityError(AppError):
    status_code = 422


class PayloadTooLargeError(AppError):
    status_code = 413


class UnauthorizedError(AppError):
    status_code = 401


class ServiceUnavailableError(AppError):
    status_code = 503


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        headers = {"WWW-Authenticate": "ApiKey"} if isinstance(exc, UnauthorizedError) else None
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers=headers,
        )
