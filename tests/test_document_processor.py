import pytest

from app.core.exceptions import PayloadTooLargeError, UnprocessableEntityError
from app.services.document_processor import extract_document


def test_extract_markdown_document():
    document = extract_document(
        filename="guide.md",
        data=b"# Guide\n\nBonjour   le monde.",
        max_size_bytes=1024,
    )
    assert document.title == "guide"
    assert document.filename == "guide.md"
    assert document.content_type == "text/markdown"
    assert document.text == "# Guide\n\nBonjour le monde."


def test_extract_uses_custom_title_and_sanitizes_filename():
    document = extract_document(
        filename="..\\secret\\notes.txt",
        data=b"Contenu",
        max_size_bytes=1024,
        title="  Mes notes  ",
    )
    assert document.filename == "notes.txt"
    assert document.title == "Mes notes"


def test_extract_falls_back_to_cp1252():
    document = extract_document(
        filename="latin.txt",
        data="Déjà vu".encode("cp1252"),
        max_size_bytes=1024,
    )
    assert document.text == "Déjà vu"


@pytest.mark.parametrize("filename", ["script.exe", "image.png", "archive.zip", "noext"])
def test_unsupported_format_is_rejected(filename):
    with pytest.raises(UnprocessableEntityError, match="Format non supporté"):
        extract_document(filename=filename, data=b"data", max_size_bytes=1024)


def test_empty_file_is_rejected():
    with pytest.raises(UnprocessableEntityError, match="vide"):
        extract_document(filename="empty.txt", data=b"", max_size_bytes=1024)


def test_too_large_file_is_rejected():
    with pytest.raises(PayloadTooLargeError):
        extract_document(filename="large.txt", data=b"x" * 11, max_size_bytes=10)


def test_invalid_pdf_is_rejected():
    with pytest.raises(UnprocessableEntityError, match="PDF"):
        extract_document(filename="broken.pdf", data=b"not a pdf", max_size_bytes=1024)
