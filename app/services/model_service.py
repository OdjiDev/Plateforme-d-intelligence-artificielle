"""Gestion du registre de modèles : enregistrement, lecture, cycle de vie."""

from typing import Protocol
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import ConflictError, NotFoundError
from app.models.ai_model import AIModel
from app.models.enums import ModelStatus, ModelTask
from app.schemas.model import ModelCreate, ModelListResponse, ModelRead, ModelUpdate


class RuntimeView(Protocol):
    def is_loaded(self, model_id: str) -> bool: ...

    def load(self, model: AIModel) -> object: ...

    def unload(self, model_id: str) -> bool: ...


class ModelService:
    def __init__(self, db: Session, runtime: RuntimeView | None = None) -> None:
        self.db = db
        self.runtime = runtime

    def _require_runtime(self) -> RuntimeView:
        if self.runtime is None:
            from app.core.exceptions import ServiceUnavailableError

            raise ServiceUnavailableError("Le runtime de modèles n'est pas disponible.")
        return self.runtime

    def _to_read(self, model: AIModel) -> ModelRead:
        loaded = self.runtime.is_loaded(model.id) if self.runtime else False
        return ModelRead.model_validate(model).model_copy(update={"is_loaded": loaded})

    def get_model(self, model_id: str) -> AIModel:
        model = self.db.get(AIModel, model_id)
        if model is None:
            raise NotFoundError("Modèle", model_id)
        return model

    def get_model_read(self, model_id: str) -> ModelRead:
        return self._to_read(self.get_model(model_id))

    def list_models(
        self,
        *,
        task: ModelTask | None = None,
        status: ModelStatus | None = None,
        name: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> ModelListResponse:
        filters = []
        if task is not None:
            filters.append(AIModel.task == task.value)
        if status is not None:
            filters.append(AIModel.status == status.value)
        if name is not None:
            filters.append(AIModel.name == name)

        total = self.db.scalar(select(func.count()).select_from(AIModel).where(*filters)) or 0
        models = self.db.scalars(
            select(AIModel)
            .where(*filters)
            .order_by(AIModel.name, AIModel.created_at.desc())
            .limit(limit)
            .offset(offset)
        ).all()
        return ModelListResponse(
            items=[self._to_read(model) for model in models],
            total=total,
            limit=limit,
            offset=offset,
        )

    def register_model(self, payload: ModelCreate) -> ModelRead:
        existing = self.db.scalar(
            select(AIModel).where(
                AIModel.name == payload.name,
                AIModel.version == payload.version,
            )
        )
        if existing is not None:
            raise ConflictError(
                f"Le modèle '{payload.name}' version '{payload.version}' existe déjà."
            )

        model = AIModel(
            name=payload.name,
            version=payload.version,
            task=payload.task.value,
            provider=payload.provider,
            description=payload.description,
            artifact_path=payload.artifact_path,
            config=payload.config,
            status=ModelStatus.REGISTERED.value,
        )
        self.db.add(model)
        try:
            self.db.commit()
        except IntegrityError as exc:
            self.db.rollback()
            raise ConflictError(
                f"Le modèle '{payload.name}' version '{payload.version}' existe déjà."
            ) from exc
        self.db.refresh(model)
        return self._to_read(model)

    def update_model(self, model_id: str, payload: ModelUpdate) -> ModelRead:
        model = self.get_model(model_id)
        data = payload.model_dump(exclude_unset=True)
        for field, value in data.items():
            if value is not None:
                setattr(model, field, value)
        self.db.commit()
        self.db.refresh(model)
        return self._to_read(model)

    def delete_model(self, model_id: str) -> None:
        model = self.get_model(model_id)
        if model.status == ModelStatus.ACTIVE.value:
            raise ConflictError(
                "Un modèle actif ne peut pas être supprimé. Activez une autre version au préalable."
            )
        if self.runtime is not None:
            self.runtime.unload(model.id)
        self.db.delete(model)
        self.db.commit()

    def activate_model(self, model_id: str) -> ModelRead:
        """Charge l'artefact, archive les versions concurrentes et promeut le modèle."""
        model = self.get_model(model_id)
        runtime = self._require_runtime()
        runtime.load(model)

        previous_ids = self._archive_previous_versions(model)
        model.status = ModelStatus.ACTIVE.value
        self.db.commit()
        self.db.refresh(model)

        for previous_id in previous_ids:
            runtime.unload(previous_id)
        return self._to_read(model)

    def unload_model(self, model_id: str) -> ModelRead:
        model = self.get_model(model_id)
        runtime = self._require_runtime()
        runtime.unload(model.id)
        return self._to_read(model)

    def resolve_model(self, identifier: str, version: str | None = None) -> AIModel:
        """Résout un UUID ou un nom de modèle vers une version exploitable."""
        try:
            UUID(identifier)
            is_uuid = True
        except ValueError:
            is_uuid = False

        if is_uuid:
            model = self.db.get(AIModel, identifier)
            if model is None or (version is not None and model.version != version):
                raise NotFoundError("Modèle", identifier)
            return model

        if version is not None:
            model = self.db.scalar(
                select(AIModel).where(AIModel.name == identifier, AIModel.version == version)
            )
            if model is None:
                raise NotFoundError("Modèle", f"{identifier}:{version}")
            return model

        model = self.db.scalar(
            select(AIModel)
            .where(AIModel.name == identifier, AIModel.status == ModelStatus.ACTIVE.value)
            .order_by(AIModel.created_at.desc())
        )
        if model is None:
            raise NotFoundError("Modèle actif", identifier)
        return model

    def ensure_usable(self, model: AIModel) -> None:
        if model.status == ModelStatus.ARCHIVED.value:
            raise ConflictError(
                f"Le modèle '{model.name}' version '{model.version}' est archivé."
            )

    def _archive_previous_versions(self, model: AIModel) -> list[str]:
        previous = self.db.scalars(
            select(AIModel).where(
                AIModel.name == model.name,
                AIModel.status == ModelStatus.ACTIVE.value,
                AIModel.id != model.id,
            )
        ).all()
        ids = []
        for old_model in previous:
            old_model.status = ModelStatus.ARCHIVED.value
            ids.append(old_model.id)
        return ids
