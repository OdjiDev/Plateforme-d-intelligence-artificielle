from fastapi.testclient import TestClient

RAG_TEXT = """Le RAG (Retrieval-Augmented Generation) combine la recherche documentaire
et la génération de texte. Il permet de fonder les réponses sur des sources vérifiables.
Le pipeline comprend l'ingestion, le découpage, l'indexation et la récupération."""

MLOPS_TEXT = """Le MLOps industrialise le cycle de vie des modèles : entraînement, validation,
déploiement, supervision et réentraînement. Les métriques et la traçabilité sont essentielles."""

SECURITY_TEXT = """La sécurité d'une API repose sur l'authentification, la validation des entrées,
la limitation de débit et la protection des secrets. Une clé API ne doit jamais être versionnée."""


def _seed_documents(client: TestClient):
    for title, content in [
        ("Fondamentaux du RAG", RAG_TEXT),
        ("Guide MLOps", MLOPS_TEXT),
        ("Sécurité API", SECURITY_TEXT),
    ]:
        response = client.post(
            "/api/v1/documents/text",
            json={"title": title, "content": content},
        )
        assert response.status_code == 201


def test_search_returns_most_relevant_chunks(client: TestClient):
    _seed_documents(client)
    response = client.post(
        "/api/v1/rag/search",
        json={"query": "Comment fonctionne le RAG et la recherche documentaire ?", "top_k": 3},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["total"] >= 1
    assert payload["results"][0]["document_title"] == "Fondamentaux du RAG"
    assert payload["results"][0]["score"] > 0
    assert payload["latency_ms"] >= 0
    assert payload["query"].startswith("Comment")


def test_search_respects_top_k_and_min_score(client: TestClient):
    _seed_documents(client)
    response = client.post(
        "/api/v1/rag/search",
        json={"query": "modèle métrique déploiement", "top_k": 1, "min_score": 0.01},
    )
    assert response.status_code == 200
    assert len(response.json()["results"]) == 1

    too_strict = client.post(
        "/api/v1/rag/search",
        json={"query": "modèle métrique déploiement", "min_score": 0.99},
    )
    assert too_strict.status_code == 200
    assert too_strict.json()["results"] == []


def test_search_empty_index(client: TestClient):
    response = client.post("/api/v1/rag/search", json={"query": "RAG"})
    assert response.status_code == 200
    assert response.json()["results"] == []
    assert response.json()["total"] == 0

    stats = client.get("/api/v1/rag/stats")
    assert stats.status_code == 200
    assert stats.json() == {"documents_indexed": 0, "chunks_indexed": 0}


def test_index_is_refreshed_after_document_changes(client: TestClient):
    _seed_documents(client)
    client.post("/api/v1/rag/search", json={"query": "RAG"})

    new_document = client.post(
        "/api/v1/documents/text",
        json={
            "title": "Cuisine",
            "content": "La recette du gâteau au chocolat utilise du beurre et de la farine.",
        },
    ).json()
    response = client.post("/api/v1/rag/search", json={"query": "gâteau chocolat"})
    assert response.status_code == 200
    assert response.json()["results"][0]["document_title"] == "Cuisine"

    assert client.delete(f"/api/v1/documents/{new_document['id']}").status_code == 204
    after_delete = client.post("/api/v1/rag/search", json={"query": "gâteau chocolat"})
    assert after_delete.status_code == 200
    assert all(
        result["document_title"] != "Cuisine" for result in after_delete.json()["results"]
    )

    stats = client.get("/api/v1/rag/stats").json()
    assert stats["documents_indexed"] == 3
    assert stats["chunks_indexed"] >= 3


def test_invalid_search_payload(client: TestClient):
    assert client.post("/api/v1/rag/search", json={"query": "   "}).status_code == 422
    assert client.post("/api/v1/rag/search", json={"query": "RAG", "top_k": 0}).status_code == 422
    assert (
        client.post("/api/v1/rag/search", json={"query": "RAG", "min_score": 2}).status_code
        == 422
    )
