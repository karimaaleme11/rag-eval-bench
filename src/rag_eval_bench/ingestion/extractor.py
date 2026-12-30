"""Deterministic text extraction and normalization for PDF, Markdown, and plain text."""

from __future__ import annotations

import io
import re
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".md", ".txt"})

_HORIZONTAL_WS_RE = re.compile(r"[^\S\n]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


class IngestionError(Exception):
    """Base domain error raised during document extraction or validation."""


class UnsupportedFileTypeError(IngestionError):
    """Raised when an uploaded file has an unsupported extension."""


class EmptyDocumentError(IngestionError):
    """Raised when a file is empty or yields no extractable text."""


class CorruptedDocumentError(IngestionError):
    """Raised when a file cannot be parsed or contains invalid binary data."""


def _normalize_text(raw_text: str) -> str:
    """Normalize line endings and whitespace while preserving paragraph breaks."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_HORIZONTAL_WS_RE.sub(" ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(lines)
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized)
    return normalized.strip()


def _extract_pdf(file_bytes: bytes) -> str:
    """Extract text from a PDF byte payload."""
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:
        raise CorruptedDocumentError(f"Failed to parse PDF document: {exc}") from exc
    return "\n\n".join(pages)


def _extract_text_bytes(file_bytes: bytes) -> str:
    """Decode UTF-8 text/markdown bytes, handling encoding errors and binary payloads."""
    if b"\x00" in file_bytes:
        raise CorruptedDocumentError("Text file contains null bytes and appears corrupted")

    try:
        return file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        return file_bytes.decode("utf-8", errors="replace")


def extract_and_clean_text(file_bytes: bytes, filename: str) -> str:
    """Extract and normalize text from PDF, Markdown, or plain text bytes.

    Args:
        file_bytes: Raw uploaded file bytes.
        filename: Original filename used to determine the file format.

    Returns:
        Cleaned, whitespace-normalized text.

    Raises:
        EmptyDocumentError: If the payload is empty or yields no text.
        UnsupportedFileTypeError: If the file extension is not supported.
        CorruptedDocumentError: If the file is malformed or unreadable.
    """
    if not file_bytes:
        raise EmptyDocumentError("Uploaded file is empty")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFileTypeError(
            f"Unsupported file extension {ext!r}; supported extensions: {supported}"
        )

    raw_text = _extract_pdf(file_bytes) if ext == ".pdf" else _extract_text_bytes(file_bytes)
    cleaned = _normalize_text(raw_text)
    if not cleaned:
        raise EmptyDocumentError(f"Document {filename!r} contains no extractable text")

    return cleaned
