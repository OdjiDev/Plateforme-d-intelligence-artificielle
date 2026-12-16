from sqlalchemy import inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.models import AIModel, Conversation, Document, DocumentChunk, EvaluationRun, Message


def test_tables_are_created(client, app):
    inspector = inspect(app.state.engine)
    assert set(inspector.get_table_names()) == {
        "conversations",
        "document_chunks",
        "documents",
        "evaluation_runs",
        "messages",
        "models",
    }


def test_model_entities_and_cascades(client, app):
    session_factory: sessionmaker[Session] = app.state.session_factory
    with session_factory() as db:
        model = AIModel(
            name="demo-model",
            version="1.0.0",
            task="text-classification",
            artifact_path="demo/model.joblib",
        )
        db.add(model)
        db.commit()

        evaluation = EvaluationRun(
            model_id=model.id,
            dataset_name="demo",
            samples_count=2,
            metrics={"accuracy": 1.0},
            duration_ms=12.5,
        )
        document = Document(title="Guide", char_count=10, chunk_count=1)
        document.chunks.append(DocumentChunk(chunk_index=0, content="Bonjour", char_count=7))
        conversation = Conversation(title="Test")
        conversation.messages.append(Message(role="user", content="Bonjour"))
        db.add_all([evaluation, document, conversation])
        db.commit()

        assert db.scalar(select(AIModel)).name == "demo-model"
        assert document.chunks[0].document.title == "Guide"
        assert conversation.messages[0].conversation.title == "Test"

        db.delete(model)
        db.delete(document)
        db.delete(conversation)
        db.commit()

        assert db.scalar(select(EvaluationRun)) is None
        assert db.scalar(select(DocumentChunk)) is None
        assert db.scalar(select(Message)) is None


def test_model_name_and_version_are_unique(client, app):
    session_factory: sessionmaker[Session] = app.state.session_factory
    with session_factory() as db:
        db.add(AIModel(name="duplicate", version="1.0.0"))
        db.commit()

        db.add(AIModel(name="duplicate", version="1.0.0"))
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
        else:
            raise AssertionError("La contrainte d'unicité n'a pas été appliquée")
