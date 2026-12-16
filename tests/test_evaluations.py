from fastapi.testclient import TestClient


def _run_benchmark(client: TestClient) -> dict:
    response = client.post(
        "/api/v1/evaluations",
        json={"model": "sentiment-fr", "dataset": "sentiment-benchmark"},
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_run_builtin_benchmark(bootstrapped_client: TestClient):
    evaluation = _run_benchmark(bootstrapped_client)
    assert evaluation["dataset_name"] == "sentiment-benchmark"
    assert evaluation["samples_count"] == 40
    assert evaluation["model"]["name"] == "sentiment-fr"
    assert evaluation["metrics"]["accuracy"] >= 0.90
    assert evaluation["metrics"]["f1_macro"] >= 0.90
    assert set(evaluation["metrics"]["per_class"]) == {"negative", "positive"}
    assert evaluation["metrics"]["confusion_matrix"]["labels"] == ["negative", "positive"]
    assert evaluation["metrics"]["latency_avg_ms"] >= 0
    assert evaluation["duration_ms"] >= 0


def test_custom_labeled_samples(bootstrapped_client: TestClient):
    response = bootstrapped_client.post(
        "/api/v1/evaluations",
        json={
            "model": "sentiment-fr",
            "dataset": "mon-jeu-metier",
            "samples": [
                {"text": "Service excellent et rapide.", "label": "positive"},
                {"text": "Produit formidable et fiable.", "label": "positive"},
                {"text": "Expérience horrible et décevante.", "label": "negative"},
                {"text": "Support inutile et lent.", "label": "negative"},
            ],
        },
    )
    assert response.status_code == 201
    payload = response.json()
    assert payload["dataset_name"] == "mon-jeu-metier"
    assert payload["samples_count"] == 4
    assert payload["metrics"]["accuracy"] == 1.0
    assert payload["metrics"]["confusion_matrix"]["matrix"] == [[2, 0], [0, 2]]


def test_list_get_and_delete_evaluations(bootstrapped_client: TestClient):
    first = _run_benchmark(bootstrapped_client)
    second = _run_benchmark(bootstrapped_client)

    listing = bootstrapped_client.get("/api/v1/evaluations", params={"limit": 1})
    assert listing.status_code == 200
    assert listing.json()["total"] == 2
    assert len(listing.json()["items"]) == 1

    detail = bootstrapped_client.get(f"/api/v1/evaluations/{first['id']}")
    assert detail.status_code == 200

    deleted = bootstrapped_client.delete(f"/api/v1/evaluations/{second['id']}")
    assert deleted.status_code == 204
    assert bootstrapped_client.get(f"/api/v1/evaluations/{second['id']}").status_code == 404


def test_filter_evaluations_by_model(bootstrapped_client: TestClient):
    evaluation = _run_benchmark(bootstrapped_client)
    model_id = evaluation["model"]["id"]
    response = bootstrapped_client.get("/api/v1/evaluations", params={"model_id": model_id})
    assert response.status_code == 200
    assert response.json()["total"] == 1


def test_unknown_dataset_and_model(bootstrapped_client: TestClient):
    unknown_dataset = bootstrapped_client.post(
        "/api/v1/evaluations",
        json={"model": "sentiment-fr", "dataset": "inconnu"},
    )
    assert unknown_dataset.status_code == 404

    unknown_model = bootstrapped_client.post(
        "/api/v1/evaluations",
        json={"model": "inconnu", "dataset": "sentiment-benchmark"},
    )
    assert unknown_model.status_code == 404


def test_model_without_artifact_cannot_be_evaluated(bootstrapped_client: TestClient):
    registered = bootstrapped_client.post(
        "/api/v1/models",
        json={"name": "sans-artefact", "version": "1.0.0"},
    ).json()
    response = bootstrapped_client.post(
        "/api/v1/evaluations",
        json={"model": registered["id"], "dataset": "sentiment-benchmark"},
    )
    assert response.status_code == 503


def test_invalid_evaluation_payload(bootstrapped_client: TestClient):
    response = bootstrapped_client.post(
        "/api/v1/evaluations",
        json={"model": "sentiment-fr", "samples": []},
    )
    assert response.status_code == 422
