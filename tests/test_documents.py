from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app

GUIDE = """# Guide RAG

Le RAG combine la recherche documentaire et la génération de texte.
Il permet de fonder les réponses sur des documents vérifiables.

## Ingestion

Les documents sont découpés en chunks qui chevauchent légèrement le contexte précédent.
Chaque chunk est ensuite indexé pour la recherche.
"""


def test_ingest_text_document_and_get_chunks(client: TestClient):
    response = client.post(
        "/api/v1/documents/text",
        json={"title": "Guide RAG", "content": GUIDE},
    )
    assert response.status_code == 201, response.text
    document = response.json()
    assert document["title"] == "Guide RAG"
    assert document["source_type"] == "text"
    assert document["status"] == "indexed"
    assert document["chunk_count"] >= 1
    assert document["char_count"] > 100

    detail = client.get(f"/api/v1/documents/{document['id']}")
    assert detail.status_code == 200
    payload = detail.json()
    assert len(payload["chunks"]) == document["chunk_count"]
    assert payload["chunks"][0]["chunk_index"] == 0
    assert "RAG" in payload["chunks"][0]["content"]


def test_upload_markdown_file(client: TestClient):
    response = client.post(
        "/api/v1/documents",
        files={"file": ("guide.md", GUIDE.encode("utf-8"), "text/markdown")},
        data={"title": "Guide importé"},
    )
    assert response.status_code == 201, response.text
    payload = response.json()
    assert payload["filename"] == "guide.md"
    assert payload["title"] == "Guide importé"
    assert payload["source_type"] == "upload"
    assert payload["content_type"] == "text/markdown"


def test_list_and_paginate_documents(client: TestClient):
    for index in range(3):
        response = client.post(
            "/api/v1/documents/text",
            json={"title": f"Document {index}", "content": f"Contenu numéro {index}."},
        )
        assert response.status_code == 201

    response = client.get("/api/v1/documents", params={"limit": 2})
    assert response.status_code == 200
    assert response.json()["total"] == 3
    assert len(response.json()["items"]) == 2


def test_delete_document_removes_chunks(client: TestClient, app):
    document = client.post(
        "/api/v1/documents/text",
        json={"title": "À supprimer", "content": "Un contenu à supprimer."},
    ).json()
    assert client.delete(f"/api/v1/documents/{document['id']}").status_code == 204
    assert client.get(f"/api/v1/documents/{document['id']}").status_code == 404

    with app.state.session_factory() as db:
        from app.models import DocumentChunk

        count = db.query(DocumentChunk).count()
        assert count == 0


def test_reject_unsupported_or_invalid_upload(client: TestClient):
    unsupported = client.post(
        "/api/v1/documents",
        files={"file": ("script.exe", b"data", "application/octet-stream")},
    )
    assert unsupported.status_code == 422

    invalid_pdf = client.post(
        "/api/v1/documents",
        files={"file": ("broken.pdf", b"not a pdf", "application/pdf")},
    )
    assert invalid_pdf.status_code == 422


def test_reject_too_large_upload(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        app_env="test",
        database_url=f"sqlite:///{tmp_path / 'upload.db'}",
        artifacts_dir=tmp_path / "artifacts",
        upload_dir=tmp_path / "uploads",
        auto_bootstrap=False,
        max_upload_size_mb=1,
    )
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/v1/documents",
            files={"file": ("large.txt", b"x" * (1024 * 1024 + 1), "text/plain")},
        )
    assert response.status_code == 413


def test_text_too_large_and_empty_content(client: TestClient):
    assert (
        client.post(
            "/api/v1/documents/text",
            json={"title": "Vide", "content": "   "},
        ).status_code
        == 422
    )

    assert (
        client.post(
            "/api/v1/documents/text",
            json={"title": "x" * 256, "content": "Contenu"},
        ).status_code
        == 422
    )
