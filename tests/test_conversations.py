from fastapi.testclient import TestClient

RAG_CONTENT = (
    "Le RAG combine la recherche documentaire et la génération de texte. "
    "Il permet de citer les sources utilisées dans la réponse. "
    "L'indexation TF-IDF retrouve les passages pertinents."
)


def _seed_document(client: TestClient) -> dict:
    response = client.post(
        "/api/v1/documents/text",
        json={"title": "Guide RAG", "content": RAG_CONTENT},
    )
    assert response.status_code == 201
    return response.json()


def test_conversation_crud(client: TestClient):
    created = client.post("/api/v1/conversations", json={"title": "  Ma discussion  "})
    assert created.status_code == 201
    conversation = created.json()
    assert conversation["title"] == "Ma discussion"
    assert conversation["message_count"] == 0

    listing = client.get("/api/v1/conversations")
    assert listing.status_code == 200
    assert listing.json()["total"] == 1

    renamed = client.patch(
        f"/api/v1/conversations/{conversation['id']}",
        json={"title": "Nouveau titre"},
    )
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Nouveau titre"

    detail = client.get(f"/api/v1/conversations/{conversation['id']}")
    assert detail.status_code == 200
    assert detail.json()["messages"] == []

    assert client.delete(f"/api/v1/conversations/{conversation['id']}").status_code == 204
    assert client.get(f"/api/v1/conversations/{conversation['id']}").status_code == 404


def test_chat_creates_conversation_and_stores_citations(client: TestClient):
    _seed_document(client)
    response = client.post(
        "/api/v1/chat",
        json={"message": "Qu'est-ce que le RAG ?", "max_citations": 2},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["conversation_title"].startswith("Qu'est-ce que le RAG")
    assert payload["user_message"]["role"] == "user"
    assert payload["assistant_message"]["role"] == "assistant"
    assert payload["citations"]
    assert payload["assistant_message"]["citations"] == payload["citations"]
    assert payload["assistant_message"]["content"].startswith("D'après les documents")

    conversation = client.get(f"/api/v1/conversations/{payload['conversation_id']}").json()
    assert conversation["message_count"] == 2
    assert [message["role"] for message in conversation["messages"]] == ["user", "assistant"]
    assert conversation["messages"][1]["citations"][0]["document_title"] == "Guide RAG"


def test_chat_continues_existing_conversation(client: TestClient):
    _seed_document(client)
    first = client.post(
        "/api/v1/chat",
        json={"message": "Comment fonctionne la recherche documentaire ?"},
    ).json()
    conversation_id = first["conversation_id"]
    second = client.post(
        "/api/v1/chat",
        json={"message": "Quelles sources sont utilisées ?", "conversation_id": conversation_id},
    )
    assert second.status_code == 200, second.text
    assert second.json()["conversation_id"] == conversation_id
    assert second.json()["conversation_title"] == first["conversation_title"]

    detail = client.get(f"/api/v1/conversations/{conversation_id}").json()
    assert detail["message_count"] == 4
    assert [message["role"] for message in detail["messages"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


def test_chat_without_documents_stores_fallback(client: TestClient):
    response = client.post("/api/v1/chat", json={"message": "Parle-moi du RAG."})
    assert response.status_code == 200
    payload = response.json()
    assert payload["citations"] == []
    assert "documents indexés" in payload["assistant_message"]["content"]


def test_custom_title_is_not_overwritten_by_first_message(client: TestClient):
    conversation = client.post(
        "/api/v1/conversations",
        json={"title": "Projet Atlas"},
    ).json()
    response = client.post(
        "/api/v1/chat",
        json={"message": "Bonjour, peux-tu m'aider ?", "conversation_id": conversation["id"]},
    )
    assert response.status_code == 200
    assert response.json()["conversation_title"] == "Projet Atlas"


def test_chat_errors(client: TestClient):
    missing = client.post(
        "/api/v1/chat",
        json={"message": "Bonjour", "conversation_id": "inconnue"},
    )
    assert missing.status_code == 404
    assert client.post("/api/v1/chat", json={"message": "   "}).status_code == 422


def test_delete_conversation_cascades_messages(client: TestClient, app):
    _seed_document(client)
    conversation_id = client.post(
        "/api/v1/chat",
        json={"message": "Qu'est-ce que le RAG ?"},
    ).json()["conversation_id"]
    assert client.delete(f"/api/v1/conversations/{conversation_id}").status_code == 204

    from app.models import Message

    with app.state.session_factory() as db:
        assert db.query(Message).count() == 0
