"""Extraction du texte depuis les formats supportés."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.core.exceptions import PayloadTooLargeError, UnprocessableEntityError
from app.services.chunking import normalize_text

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf"}
TEXT_CONTENT_TYPES = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".pdf": "application/pdf",
}


@dataclass(frozen=True, slots=True)
class ExtractedDocument:
    title: str
    filename: str
    content_type: str
    text: str
    extension: str


def _decode_plain_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _extract_pdf(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:
                raise UnprocessableEntityError("Le PDF est protégé par mot de passe.") from exc
        pages = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(page_text.strip())
    except UnprocessableEntityError:
        raise
    except (PdfReadError, ValueError, TypeError) as exc:
        raise UnprocessableEntityError("Le fichier PDF est illisible ou corrompu.") from exc

    text = "\n\n".join(pages)
    if not text.strip():
        raise UnprocessableEntityError(
            "Aucun texte extractible : un PDF scanné nécessiterait un OCR."
        )
    return text


def extract_document(
    *,
    filename: str,
    data: bytes,
    max_size_bytes: int,
    content_type: str | None = None,
    title: str | None = None,
) -> ExtractedDocument:
    """Valide, décode et nettoie un document entrant."""
    # Normalise les deux séparateurs : un nom Windows ne doit pas traverser
    # les répertoires sur un serveur Linux.
    raw_name = (filename or "document.txt").replace("\\", "/")
    safe_name = Path(raw_name).name or "document.txt"
    extension = Path(safe_name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise UnprocessableEntityError(
            f"Format non supporté. Formats acceptés : {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )
    if len(data) > max_size_bytes:
        raise PayloadTooLargeError(
            f"Le fichier dépasse la taille maximale de {max_size_bytes // (1024 * 1024)} Mo."
        )
    if not data:
        raise UnprocessableEntityError("Le fichier est vide.")

    if extension == ".pdf":
        text = _extract_pdf(data)
    else:
        text = _decode_plain_text(data)

    text = normalize_text(text)
    if not text:
        raise UnprocessableEntityError("Le document ne contient aucun texte exploitable.")

    resolved_title = (title or Path(safe_name).stem).strip() or "Document sans titre"
    return ExtractedDocument(
        title=resolved_title[:255],
        filename=safe_name[:255],
        content_type=content_type or TEXT_CONTENT_TYPES[extension],
        text=text,
        extension=extension,
    )
