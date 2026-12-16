import pytest

from app.ml.sentiment import (
    EVAL_DATASET_PATH,
    TRAIN_DATASET_PATH,
    SklearnTextClassifier,
    load_labeled_dataset,
    load_sentiment_model,
    train_sentiment_classifier,
)


def test_datasets_are_valid_and_balanced():
    train_texts, train_labels = load_labeled_dataset(TRAIN_DATASET_PATH)
    eval_texts, eval_labels = load_labeled_dataset(EVAL_DATASET_PATH)
    assert len(train_texts) == 260
    assert len(eval_texts) == 40
    assert train_labels.count("positive") == train_labels.count("negative")
    assert eval_labels.count("positive") == eval_labels.count("negative")


def test_training_creates_a_reliable_artifact(tmp_path):
    artifact = tmp_path / "sentiment" / "model.joblib"
    result = train_sentiment_classifier(artifact)

    assert artifact.is_file()
    assert result.metrics["accuracy"] >= 0.90
    assert result.metrics["f1_macro"] >= 0.90
    assert result.samples == 260
    assert result.cv_folds == 5

    model = load_sentiment_model(artifact)
    predictions = model.predict(
        [
            "J'adore ce service, il est vraiment excellent.",
            "Je déteste ce produit, c'est une catastrophe.",
            "Produit fiable, rapide et parfait.",
            "Service lent, désagréable et inutile.",
        ]
    )
    assert [prediction.label for prediction in predictions] == [
        "positive",
        "negative",
        "positive",
        "negative",
    ]
    assert all(0.5 <= prediction.score <= 1.0 for prediction in predictions)
    assert set(predictions[0].scores) == {"negative", "positive"}


def test_benchmark_accuracy(tmp_path):
    artifact = tmp_path / "model.joblib"
    train_sentiment_classifier(artifact)
    model = load_sentiment_model(artifact)
    texts, labels = load_labeled_dataset(EVAL_DATASET_PATH)
    predictions = model.predict(texts)
    accuracy = sum(
        prediction.label == expected
        for prediction, expected in zip(predictions, labels, strict=True)
    ) / len(labels)
    assert accuracy >= 0.90


def test_training_is_deterministic(tmp_path):
    first = train_sentiment_classifier(tmp_path / "first.joblib")
    second = train_sentiment_classifier(tmp_path / "second.joblib")
    assert first.metrics == second.metrics


def test_invalid_artifact_is_rejected(tmp_path):
    artifact = tmp_path / "invalid.joblib"
    artifact.write_bytes(b"not a joblib file")
    with pytest.raises(ValueError, match="illisible"):
        load_sentiment_model(artifact)


def test_missing_artifact_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_sentiment_model(tmp_path / "missing.joblib")


def test_empty_batch_returns_no_prediction(tmp_path):
    artifact = tmp_path / "model.joblib"
    train_sentiment_classifier(artifact)
    model: SklearnTextClassifier = load_sentiment_model(artifact)
    assert model.predict([]) == []
