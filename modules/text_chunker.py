"""Configurable text chunking module with strict page metadata preservation.

Chunks are created *within* each page so every single passage maps to an exact,
verifiable PDF page number (never fabricated or blurred across unrelated pages).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import re
from typing import Any

import config
from modules.pdf_processor import ProcessedDocument


@dataclass
class TextChunk:
    """A single indexed text passage with full provenance metadata."""

    chunk_id: str
    document_name: str
    page_number: int
    text: str
    char_start: int
    char_end: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TextChunk":
        return cls(**data)


def _find_split_point(text: str, start: int, target_end: int) -> int:
    """Find a clean boundary (paragraph, sentence, or whitespace) near target_end."""
    if target_end >= len(text):
        return len(text)

    window_start = start + max(1, int((target_end - start) * 0.6))
    window = text[window_start:target_end]

    # Prefer paragraph break, then sentence end, then newline, then space
    for pattern in ("\n\n", ". ", "? ", "! ", "\n", " "):
        idx = window.rfind(pattern)
        if idx != -1:
            return window_start + idx + len(pattern)

    return target_end


def _extend_through_table_row(text: str, start: int, end: int) -> int:
    """Keep a serialized table row intact when a chunk boundary falls inside it."""
    if end >= len(text) or text[end] == "\n":
        return end

    line_start = text.rfind("\n", 0, end) + 1
    if line_start < start or not text.startswith("Table row:", line_start):
        return end

    line_end = text.find("\n", end)
    return len(text) if line_end == -1 else line_end + 1


def chunk_text_with_overlap(
    text: str,
    chunk_size: int = config.DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = config.DEFAULT_CHUNK_OVERLAP,
) -> list[tuple[str, int, int]]:
    """Split a single page's text into overlapping (chunk_text, start, end) tuples."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []

    chunks: list[tuple[str, int, int]] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        raw_end = min(start + chunk_size, text_len)
        end = _find_split_point(cleaned, start, raw_end)

        # Safety guard to guarantee forward progress
        if end <= start:
            end = raw_end

        end = _extend_through_table_row(cleaned, start, end)
        piece = cleaned[start:end].strip()
        if piece:
            # Skip tiny leftover fragments if they are purely trailing whitespace/punctuation
            if re.search(r"[A-Za-z0-9]", piece):
                chunks.append((piece, start, end))

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        row_start = cleaned.rfind("\n", 0, next_start) + 1
        if next_start > row_start and cleaned.startswith("Table row:", row_start):
            row_end = cleaned.find("\n", next_start)
            if row_end == -1:
                break
            next_start = row_end + 1

        # Avoid starting mid-word when sliding backward for overlap
        if next_start > 0 and next_start < text_len and cleaned[next_start - 1].isalnum():
            space_idx = cleaned.find(" ", next_start, end)
            if space_idx != -1:
                next_start = space_idx + 1

        start = next_start

    return chunks


def chunk_document(
    document: ProcessedDocument,
    chunk_size: int = config.DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = config.DEFAULT_CHUNK_OVERLAP,
) -> list[TextChunk]:
    """Convert a ProcessedDocument into TextChunk objects with exact page metadata.

    Empty/low-text pages produce no chunks (they are already surfaced in
    `document.empty_page_numbers` and `document.warnings`).
    """
    all_chunks: list[TextChunk] = []
    chunk_counter = 1

    for page in document.pages:
        if page.is_empty or not page.cleaned_text:
            continue

        page_pieces = chunk_text_with_overlap(
            page.cleaned_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for piece, char_start, char_end in page_pieces:
            chunk_id = f"{document.file_hash}_p{page.page_number:03d}_c{chunk_counter:04d}"
            all_chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    document_name=document.document_name,
                    page_number=page.page_number,
                    text=piece,
                    char_start=char_start,
                    char_end=char_end,
                )
            )
            chunk_counter += 1

    return all_chunks
