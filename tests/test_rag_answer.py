from fastapi.testclient import TestClient

DOCUMENTS = [
    (
        "Fondamentaux du RAG",
        "Le RAG combine la recherche documentaire et la génération de texte. "
        "Il permet de fonder les réponses sur des sources vérifiables. "
        "Le pipeline comprend l'ingestion, le découpage, l'indexation et la récupération.",
    ),
    (
        "Guide MLOps",
        "Le MLOps industrialise le cycle de vie des modèles. "
        "L'entraînement, la validation, le déploiement et la supervision sont automatisés. "
        "Les métriques et la traçabilité sont essentielles.",
    ),
]


def _seed(client: TestClient) -> None:
    for title, content in DOCUMENTS:
        response = client.post(
            "/api/v1/documents/text",
            json={"title": title, "content": content},
        )
        assert response.status_code == 201


def test_rag_query_returns_answer_with_citations(client: TestClient):
    _seed(client)
    response = client.post(
        "/api/v1/rag/query",
        json={"question": "Qu'est-ce que le RAG et à quoi sert-il ?", "max_citations": 2},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["generator"] == "local-extractive"
    assert payload["citations"]
    assert payload["citations"][0]["document_title"] == "Fondamentaux du RAG"
    assert payload["citations"][0]["index"] == 1
    assert "[1]" in payload["answer"]
    assert payload["citations"][0]["excerpt"] in payload["answer"]
    assert payload["sources_found"] >= 1
    assert payload["latency_ms"] >= 0


def test_rag_query_without_documents_returns_fallback(client: TestClient):
    response = client.post("/api/v1/rag/query", json={"question": "Qu'est-ce que le RAG ?"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"] == "Je ne trouve pas cette information dans les documents indexés."
    assert payload["citations"] == []
    assert payload["sources_found"] == 0


def test_rag_query_respects_max_citations(client: TestClient):
    _seed(client)
    response = client.post(
        "/api/v1/rag/query",
        json={"question": "documentation", "top_k": 10, "max_citations": 1},
    )
    assert response.status_code == 200
    assert len(response.json()["citations"]) <= 1


def test_rag_query_with_high_threshold_returns_fallback(client: TestClient):
    _seed(client)
    response = client.post(
        "/api/v1/rag/query",
        json={"question": "Qu'est-ce que le RAG ?", "min_score": 0.99},
    )
    assert response.status_code == 200
    assert response.json()["citations"] == []


def test_rag_query_validation(client: TestClient):
    assert client.post("/api/v1/rag/query", json={"question": "  "}).status_code == 422
    assert (
        client.post(
            "/api/v1/rag/query",
            json={"question": "RAG", "max_citations": 0},
        ).status_code
        == 422
    )
