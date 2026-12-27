"""PDF extraction and cleaning module built on PyMuPDF (fitz).

Extracts text page-by-page while strictly preserving 1-indexed page numbers,
reporting empty/low-text pages instead of silently dropping them, and detecting
likely scanned PDFs that require OCR.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import re
from typing import BinaryIO, Union

import pymupdf as fitz  # PyMuPDF

import config


@dataclass
class PageContent:
    """Represents extracted text and status for a single PDF page."""

    page_number: int  # 1-indexed page number matching the PDF viewer
    raw_text: str
    cleaned_text: str
    char_count: int
    is_empty: bool
    has_images: bool


@dataclass
class ProcessedDocument:
    """Represents an extracted PDF document with page-level diagnostics."""

    document_name: str
    file_size_bytes: int
    file_hash: str
    page_count: int
    pages: list[PageContent] = field(default_factory=list)
    empty_page_numbers: list[int] = field(default_factory=list)
    likely_scanned: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def file_size_mb(self) -> float:
        return round(self.file_size_bytes / (1024 * 1024), 2)

    @property
    def non_empty_page_count(self) -> int:
        return self.page_count - len(self.empty_page_numbers)

    @property
    def total_characters(self) -> int:
        return sum(p.char_count for p in self.pages)


def clean_extracted_text(text: str) -> str:
    """Clean extracted PDF text while preserving paragraph structure.

    - Normalizes line endings and unicode non-breaking spaces.
    - Joins hyphenated line breaks caused by narrow PDF columns (e.g., 'algo-\\nrithm').
    - Collapses repeated horizontal spaces and excessive blank lines.
    - Strips stray control characters that can confuse embeddings or prompts.
    """
    if not text:
        return ""

    # Normalize line breaks and non-breaking spaces
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")

    # Remove non-printable control characters except newline and tab
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)

    # Fix words broken across lines with a hyphen (only lowercase letters on both sides)
    cleaned = re.sub(r"([a-z])-\n([a-z])", r"\1\2", cleaned)

    # Collapse multiple spaces/tabs on the same line
    cleaned = re.sub(r"[ \t]+", " ", cleaned)

    # Trim whitespace around each line and limit consecutive blank lines to one
    lines = [line.strip() for line in cleaned.split("\n")]
    normalized_lines: list[str] = []
    blank_streak = 0
    for line in lines:
        if not line:
            blank_streak += 1
            if blank_streak <= 1:
                normalized_lines.append("")
        else:
            blank_streak = 0
            normalized_lines.append(line)

    return "\n".join(normalized_lines).strip()


def _count_alphanumeric(text: str) -> int:
    """Count letters and digits to avoid treating stray punctuation as real content."""
    return sum(1 for ch in text if ch.isalnum())


def _extract_table_rows(page: fitz.Page) -> list[str]:
    """Serialize detected PDF table rows with their column headers."""
    serialized_rows: list[str] = []

    for table in page.find_tables().tables:
        rows = table.extract()
        headers = [str(value or "").strip() for value in table.header.names]
        if (
            any(headers)
            and not table.header.external
            and rows
            and [str(value or "").strip() for value in rows[0]] == headers
        ):
            rows = rows[1:]
        if not any(headers):
            headers = [""] * max((len(row) for row in rows), default=0)

        for row in rows:
            cells = [re.sub(r"\s+", " ", str(value or "")).strip() for value in row]
            if not any(cells):
                continue

            fields = []
            for index, value in enumerate(cells):
                if not value:
                    continue
                label = headers[index] if index < len(headers) else ""
                fields.append(f"{label or f'Column {index + 1}'}: {value}")
            if fields:
                serialized_rows.append("Table row: " + " | ".join(fields))

    return serialized_rows


def extract_pdf(
    source: Union[str, Path, bytes, BinaryIO],
    document_name: str | None = None,
    empty_threshold: int = config.EMPTY_PAGE_CHAR_THRESHOLD,
    scanned_ratio: float = config.SCANNED_PDF_EMPTY_RATIO,
) -> ProcessedDocument:
    """Extract text page-by-page from a PDF file path, bytes, or file-like object.

    Raises:
        ValueError: If the PDF is invalid, corrupted, password-protected, or has 0 pages.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise ValueError(f"PDF file not found: {path}")
        pdf_bytes = path.read_bytes()
        doc_name = document_name or path.name
    elif isinstance(source, bytes):
        pdf_bytes = source
        doc_name = document_name or "uploaded_document.pdf"
    else:
        pdf_bytes = source.read()
        doc_name = document_name or getattr(source, "name", "uploaded_document.pdf")

    if not pdf_bytes:
        raise ValueError("The uploaded PDF file is empty (0 bytes).")

    file_hash = hashlib.sha256(pdf_bytes).hexdigest()[:16]

    try:
        pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Could not open PDF '{doc_name}'. The file may be corrupted or invalid: {exc}") from exc

    try:
        if pdf.needs_pass:
            raise ValueError(
                f"PDF '{doc_name}' is password-protected. Please unlock it before uploading."
            )

        page_count = len(pdf)
        if page_count == 0:
            raise ValueError(f"PDF '{doc_name}' contains 0 pages.")

        pages: list[PageContent] = []
        empty_page_numbers: list[int] = []
        image_heavy_empty_pages = 0

        for idx in range(page_count):
            page = pdf[idx]
            page_num = idx + 1  # Preserve exact 1-indexed PDF page number
            raw_text = page.get_text("text") or ""
            table_rows = _extract_table_rows(page)
            if table_rows:
                raw_text = f"{raw_text.rstrip()}\n\n" + "\n".join(table_rows)
            cleaned_text = clean_extracted_text(raw_text)
            char_count = _count_alphanumeric(cleaned_text)
            has_images = len(page.get_images(full=False)) > 0
            is_empty = char_count < empty_threshold

            if is_empty:
                empty_page_numbers.append(page_num)
                if has_images:
                    image_heavy_empty_pages += 1

            pages.append(
                PageContent(
                    page_number=page_num,
                    raw_text=raw_text,
                    cleaned_text=cleaned_text,
                    char_count=char_count,
                    is_empty=is_empty,
                    has_images=has_images,
                )
            )
    finally:
        pdf.close()

    warnings: list[str] = []
    empty_fraction = len(empty_page_numbers) / page_count
    likely_scanned = empty_fraction >= scanned_ratio

    if len(empty_page_numbers) == page_count:
        warnings.append(
            "No selectable text was found on ANY page of this PDF. "
            "It appears to be a scanned/image-only document and requires OCR "
            "(for example, using Tesseract / `ocrmypdf`) before indexing."
        )
    elif likely_scanned:
        warnings.append(
            f"{len(empty_page_numbers)} of {page_count} pages ({empty_fraction:.0%}) "
            f"contain little or no extractable text ({image_heavy_empty_pages} have embedded images). "
            "This PDF looks partially or mostly scanned and may require OCR for complete answers."
        )
    elif empty_page_numbers:
        preview = ", ".join(str(p) for p in empty_page_numbers[:15])
        suffix = "..." if len(empty_page_numbers) > 15 else ""
        warnings.append(
            f"{len(empty_page_numbers)} page(s) had little or no extractable text and were tracked "
            f"(not silently ignored): Page(s) {preview}{suffix}. "
            "If those pages contain diagrams or scanned tables, OCR is required to index them."
        )

    return ProcessedDocument(
        document_name=doc_name,
        file_size_bytes=len(pdf_bytes),
        file_hash=file_hash,
        page_count=page_count,
        pages=pages,
        empty_page_numbers=empty_page_numbers,
        likely_scanned=likely_scanned,
        warnings=warnings,
    )
