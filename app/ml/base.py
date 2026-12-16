"""Contrat commun aux modèles intégrés à la plateforme."""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Prediction:
    label: str
    score: float
    scores: dict[str, float] = field(default_factory=dict)


class BaseAIModel(ABC):
    """Adaptateur minimal : la plateforme ne dépend pas du framework du modèle."""

    task: str

    @abstractmethod
    def predict(
        self,
        inputs: Sequence[str],
        parameters: Mapping[str, Any] | None = None,
    ) -> list[Prediction]:
        """Produit une prédiction par entrée, dans le même ordre."""
