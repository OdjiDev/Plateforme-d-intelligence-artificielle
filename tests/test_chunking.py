import pytest

from app.services.chunking import normalize_text, split_text


def test_normalize_text_cleans_whitespace_and_control_characters():
    raw = "  Bonjour   le\r\nmonde.\x00  \r\n\r\n\r\nSuite\tdu texte.  "
    assert normalize_text(raw) == "Bonjour le\nmonde.\n\nSuite du texte."


def test_empty_text_returns_no_chunk():
    assert split_text("   \n\n ") == []


def test_short_text_is_a_single_chunk():
    assert split_text("Un texte court.", chunk_size=100, chunk_overlap=20) == ["Un texte court."]


def test_long_text_is_split_within_limits():
    text = "\n\n".join(
        [
            "Le RAG combine la recherche documentaire et la génération de texte. "
            "Il permet de fonder les réponses sur des sources vérifiables.",
            "Un pipeline RAG comprend l'ingestion, le découpage, l'indexation, "
            "la récupération et la génération. La qualité des chunks est essentielle.",
            "L'évaluation mesure la pertinence des documents récupérés et la fidélité "
            "de la réponse générée par rapport au contexte fourni.",
        ]
    )
    chunks = split_text(text, chunk_size=150, chunk_overlap=40)
    assert len(chunks) > 2
    assert all(len(chunk) <= 150 for chunk in chunks)
    assert "ingestion" in " ".join(chunks)
    assert "fidélité" in " ".join(chunks)


def test_overlap_reuses_the_end_of_the_previous_chunk():
    text = "Phrase un. Phrase deux. Phrase trois. Phrase quatre. Phrase cinq."
    chunks = split_text(text, chunk_size=40, chunk_overlap=20)
    assert len(chunks) >= 2
    assert all(len(chunk) <= 40 for chunk in chunks)
    assert any("Phrase trois." in chunk for chunk in chunks)
    assert any(chunks[index].startswith("Phrase trois.") for index in range(1, len(chunks)))


def test_very_long_word_is_hard_split():
    chunks = split_text("x" * 300, chunk_size=100, chunk_overlap=10)
    assert len(chunks) == 3
    assert all(len(chunk) <= 100 for chunk in chunks)


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(0, 0), (100, -1), (100, 100), (100, 120)],
)
def test_invalid_chunk_configuration(chunk_size, chunk_overlap):
    with pytest.raises(ValueError):
        split_text("Texte", chunk_size=chunk_size, chunk_overlap=chunk_overlap)
