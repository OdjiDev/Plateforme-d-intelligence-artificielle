from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.cli import main
from app.core.config import Settings, get_settings
from app.core.database import create_engine_and_session_factory, init_db
from app.models.document import Document
from app.services.demo import DEMO_DOCUMENTS, seed_demo_knowledge_base
from app.services.document_service import DocumentService


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_seed_is_idempotent(settings: Settings):
    engine, session_factory = create_engine_and_session_factory(settings.database_url)
    try:
        init_db(engine)
        with session_factory() as db:
            first = seed_demo_knowledge_base(db, settings)
            assert len(first.created) == len(DEMO_DOCUMENTS)
            assert first.skipped == ()

            second = seed_demo_knowledge_base(db, settings)
            assert second.created == ()
            assert len(second.skipped) == len(DEMO_DOCUMENTS)
            assert db.scalar(select(Document).where(Document.title == DEMO_DOCUMENTS[0].title))
            assert len(db.scalars(select(Document)).all()) == len(DEMO_DOCUMENTS)
    finally:
        engine.dispose()


def test_seed_reset_replaces_existing_documents(settings: Settings):
    engine, session_factory = create_engine_and_session_factory(settings.database_url)
    try:
        init_db(engine)
        with session_factory() as db:
            DocumentService(db, settings).ingest_text(
                "Document personnel", "Un texte libre sur la cuisine et les gâteaux."
            )
            report = seed_demo_knowledge_base(db, settings, reset=True)
            assert report.deleted == 1
            assert len(report.created) == len(DEMO_DOCUMENTS)

            titles = set(db.scalars(select(Document.title)))
            assert titles == {document.title for document in DEMO_DOCUMENTS}
    finally:
        engine.dispose()


def test_cli_seed_from_empty_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'cli.db'}")
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))

    assert main(["seed"]) == 0
    output = capsys.readouterr().out
    assert f"{len(DEMO_DOCUMENTS)} document(s) ajouté(s), 0 déjà présent(s)" in output
    assert f"{len(DEMO_DOCUMENTS)} document(s) indexé(s)" in output
    assert "Questions d'exemple" in output

    assert main(["seed"]) == 0
    output = capsys.readouterr().out
    assert f"0 document(s) ajouté(s), {len(DEMO_DOCUMENTS)} déjà présent(s)" in output


def test_seeded_documents_feed_the_rag_chat(client: TestClient, app: FastAPI, settings: Settings):
    with app.state.session_factory() as db:
        seed_demo_knowledge_base(db, settings)

    response = client.post(
        "/api/v1/chat",
        json={"message": "Qu'est-ce que le RAG et quels sont ses avantages ?", "max_citations": 2},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["citations"]
    assert payload["citations"][0]["document_title"].startswith("Guide du RAG")
    assert "RAG" in payload["assistant_message"]["content"]
