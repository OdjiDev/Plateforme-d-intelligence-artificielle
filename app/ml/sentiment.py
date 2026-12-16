"""Pipeline d'entraînement et adaptateur du classifieur de sentiment français."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import FeatureUnion, Pipeline

from app.ml.base import BaseAIModel, Prediction

BUILTIN_MODEL_NAME = "sentiment-fr"
BUILTIN_MODEL_VERSION = "1.0.0"
DEFAULT_ARTIFACT_PATH = f"{BUILTIN_MODEL_NAME}/{BUILTIN_MODEL_VERSION}/model.joblib"
DATA_DIR = Path(__file__).parent / "data"
TRAIN_DATASET_PATH = DATA_DIR / "sentiment_train.csv"
EVAL_DATASET_PATH = DATA_DIR / "sentiment_eval.csv"
SUPPORTED_LABELS = {"positive", "negative"}


@dataclass(frozen=True, slots=True)
class TrainingResult:
    metrics: dict[str, float | int]
    samples: int
    cv_folds: int


class SklearnTextClassifier(BaseAIModel):
    """Adaptateur scikit-learn pour un pipeline de classification de texte."""

    task = "text-classification"

    def __init__(self, pipeline: Pipeline, *, name: str, version: str) -> None:
        if not hasattr(pipeline, "predict_proba"):
            raise ValueError("Le pipeline doit exposer predict_proba().")
        self.pipeline = pipeline
        self.name = name
        self.version = version

    def predict(
        self,
        inputs: Sequence[str],
        parameters: Mapping[str, Any] | None = None,
    ) -> list[Prediction]:
        if not inputs:
            return []
        probabilities = self.pipeline.predict_proba(list(inputs))
        classes = [str(label) for label in self.pipeline.classes_]
        predictions: list[Prediction] = []
        for row in probabilities:
            best_index = int(row.argmax())
            predictions.append(
                Prediction(
                    label=classes[best_index],
                    score=float(row[best_index]),
                    scores={label: float(value) for label, value in zip(classes, row, strict=True)},
                )
            )
        return predictions


def load_labeled_dataset(path: Path) -> tuple[list[str], list[str]]:
    """Charge un CSV `text,label` et valide son contenu."""
    if not path.exists():
        raise FileNotFoundError(f"Jeu de données introuvable : {path}")

    texts: list[str] = []
    labels: list[str] = []
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not {"text", "label"}.issubset(reader.fieldnames):
            raise ValueError("Le CSV doit contenir les colonnes 'text' et 'label'.")
        for line_number, row in enumerate(reader, start=2):
            text = (row.get("text") or "").strip()
            label = (row.get("label") or "").strip().lower()
            if not text or not label:
                raise ValueError(f"Ligne {line_number} incomplète.")
            if label not in SUPPORTED_LABELS:
                raise ValueError(
                    f"Label inconnu '{label}' ligne {line_number}. "
                    f"Attendu : {sorted(SUPPORTED_LABELS)}."
                )
            texts.append(text)
            labels.append(label)

    if len(texts) < 20:
        raise ValueError("Au moins 20 exemples sont nécessaires pour entraîner le modèle.")
    if len(set(labels)) < 2:
        raise ValueError("Le jeu d'entraînement doit contenir au moins deux classes.")
    return texts, labels


def train_sentiment_classifier(
    output_path: Path,
    *,
    train_csv: Path = TRAIN_DATASET_PATH,
    cv_folds: int = 5,
    random_state: int = 42,
) -> TrainingResult:
    """Entraîne un classifieur TF-IDF (mots + caractères) + régression logistique.

    Les métriques sont calculées en validation croisée stratifiée, puis le
    pipeline final est ré-entraîné sur l'intégralité du jeu de données.
    """
    texts, labels = load_labeled_dataset(train_csv)
    pipeline = Pipeline(
        steps=[
            (
                "features",
                FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                lowercase=True,
                                strip_accents="unicode",
                                ngram_range=(1, 2),
                                sublinear_tf=True,
                                min_df=1,
                            ),
                        ),
                        (
                            "char",
                            TfidfVectorizer(
                                lowercase=True,
                                strip_accents="unicode",
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                sublinear_tf=True,
                                min_df=1,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    alpha=0.25,
                    random_state=random_state,
                ),
            ),
        ]
    )

    cross_validation = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=random_state,
    )
    cv_results = cross_validate(
        pipeline,
        texts,
        labels,
        cv=cross_validation,
        scoring=("accuracy", "f1_macro", "precision_macro", "recall_macro"),
    )
    metrics: dict[str, float | int] = {
        name: float(cv_results[f"test_{name}"].mean())
        for name in ("accuracy", "f1_macro", "precision_macro", "recall_macro")
    }
    metrics["cv_folds"] = cv_folds
    metrics["samples"] = len(texts)

    pipeline.fit(texts, labels)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(f"{output_path.suffix}.tmp")
    joblib.dump(
        {
            "pipeline": pipeline,
            "model_name": BUILTIN_MODEL_NAME,
            "version": BUILTIN_MODEL_VERSION,
            "task": "text-classification",
            "metrics": metrics,
            "labels": sorted(set(labels)),
        },
        temporary_path,
    )
    temporary_path.replace(output_path)
    return TrainingResult(metrics=metrics, samples=len(texts), cv_folds=cv_folds)


def load_sentiment_model(artifact_path: Path) -> SklearnTextClassifier:
    """Charge un artefact sérialisé et vérifie son contrat."""
    if not artifact_path.exists():
        raise FileNotFoundError(f"Artefact introuvable : {artifact_path}")
    try:
        payload = joblib.load(artifact_path)
    except Exception as exc:
        raise ValueError(f"Artefact illisible : {artifact_path}") from exc
    if not isinstance(payload, dict) or "pipeline" not in payload:
        raise ValueError("Artefact invalide : pipeline manquant.")
    pipeline = payload["pipeline"]
    return SklearnTextClassifier(
        pipeline=pipeline,
        name=str(payload.get("model_name", BUILTIN_MODEL_NAME)),
        version=str(payload.get("version", BUILTIN_MODEL_VERSION)),
    )
