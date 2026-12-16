"""Nettoyage du texte et découpage en chunks avec chevauchement."""

from __future__ import annotations

import re

WHITESPACE_RE = re.compile(r"[ \t]+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
PARAGRAPH_RE = re.compile(r"\n{2,}")


def normalize_text(text: str) -> str:
    """Supprime les caractères de contrôle et normalise les espaces."""
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    lines = [WHITESPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _split_long_unit(unit: str, max_length: int) -> list[str]:
    parts: list[str] = []
    start = 0
    while start < len(unit):
        end = min(start + max_length, len(unit))
        if end < len(unit):
            break_at = unit.rfind(" ", start + max_length // 2, end)
            if break_at > start:
                end = break_at
        part = unit[start:end].strip()
        if part:
            parts.append(part)
        start = end
        while start < len(unit) and unit[start].isspace():
            start += 1
    return parts


def _atomic_units(text: str, chunk_size: int) -> list[str]:
    units: list[str] = []
    paragraphs = [paragraph.strip() for paragraph in PARAGRAPH_RE.split(text) if paragraph.strip()]
    for paragraph in paragraphs:
        if len(paragraph) <= chunk_size:
            units.append(paragraph)
            continue
        sentences = [
            sentence.strip()
            for sentence in SENTENCE_RE.split(paragraph)
            if sentence.strip()
        ]
        for sentence in sentences:
            if len(sentence) <= chunk_size:
                units.append(sentence)
            else:
                units.extend(_split_long_unit(sentence, chunk_size))
    return units


def _overlap_tail(units: list[str], overlap: int) -> list[str]:
    if overlap <= 0:
        return []
    tail: list[str] = []
    length = 0
    for unit in reversed(units):
        projected = length + len(unit) + (1 if tail else 0)
        if projected > overlap:
            break
        tail.insert(0, unit)
        length = projected
    return tail


def split_text(
    text: str,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[str]:
    """Découpe un texte en chunks bornés, avec chevauchement optionnel."""
    if chunk_size <= 0:
        raise ValueError("chunk_size doit être positif.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap ne peut pas être négatif.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap doit être inférieur à chunk_size.")

    normalized = normalize_text(text)
    if not normalized:
        return []

    units = _atomic_units(normalized, chunk_size)
    chunks: list[str] = []
    current: list[str] = []
    current_length = 0

    for unit in units:
        projected = current_length + len(unit) + (1 if current else 0)
        if current and projected > chunk_size:
            chunks.append(" ".join(current))
            current = _overlap_tail(current, chunk_overlap)
            current_length = len(" ".join(current))
            if current and current_length + len(unit) + 1 > chunk_size:
                current = []
                current_length = 0

        current.append(unit)
        current_length += len(unit) + (1 if len(current) > 1 else 0)

    if current:
        chunks.append(" ".join(current))
    return chunks
