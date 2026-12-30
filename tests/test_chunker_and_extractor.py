"""Unit and parametrized edge-case tests for document extraction and chunking."""

from __future__ import annotations

import io
from unittest.mock import MagicMock, patch

import pytest
from pypdf import PdfWriter

from rag_eval_bench.ingestion import (
    CorruptedDocumentError,
    EmptyDocumentError,
    UnsupportedFileTypeError,
    chunk_text,
    compute_content_hash,
    extract_and_clean_text,
)


def test_compute_content_hash_deterministic() -> None:
    text = "Hybrid retrieval combines vector search and BM25."
    h1 = compute_content_hash(text)
    h2 = compute_content_hash(text)
    assert h1 == h2
    assert len(h1) == 64
    assert h1 != compute_content_hash(text + " ")


def test_chunk_text_preserves_offsets_and_overlaps() -> None:
    text = (
        "Sentence one introduces RAG systems. "
        "Sentence two explains dense embeddings. "
        "Sentence three covers BM25 lexical matching. "
        "Sentence four describes Reciprocal Rank Fusion."
    )
    chunks = chunk_text(text, chunk_size=80, overlap=35)
    assert len(chunks) >= 2

    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert text[chunk.start_char : chunk.end_char] == chunk.text
        assert chunk.token_count == len(chunk.text.split())
        assert len(chunk.text) <= 80

    # Verify consecutive chunks overlap when sentences fit
    assert chunks[1].start_char < chunks[0].end_char


def test_chunk_text_long_single_sentence_fallback() -> None:
    long_sentence = " ".join(f"token{i}" for i in range(60))
    chunks = chunk_text(long_sentence, chunk_size=50, overlap=10)
    assert len(chunks) > 1
    for chunk in chunks:
        assert long_sentence[chunk.start_char : chunk.end_char] == chunk.text
        assert len(chunk.text) <= 50


@pytest.mark.parametrize(
    ("text", "chunk_size", "overlap"),
    [
        ("hello world", 0, 0),
        ("hello world", -5, 0),
        ("hello world", 10, -1),
        ("hello world", 10, 10),
        ("hello world", 10, 15),
    ],
)
def test_chunk_text_invalid_params_raise(text: str, chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text(text, chunk_size=chunk_size, overlap=overlap)


@pytest.mark.parametrize("empty_text", ["", "   \n\t\n  "])
def test_chunk_text_empty_returns_empty_list(empty_text: str) -> None:
    assert chunk_text(empty_text) == []


@pytest.mark.parametrize(
    ("payload", "filename", "expected_exc"),
    [
        (b"", "doc.txt", EmptyDocumentError),
        (b"   \r\n\t  ", "doc.md", EmptyDocumentError),
        (b"not a real pdf", "broken.pdf", CorruptedDocumentError),
        (b"\x00\x01\x02binary", "fake.txt", CorruptedDocumentError),
        (b"hello", "archive.zip", UnsupportedFileTypeError),
        (b"hello", "noext", UnsupportedFileTypeError),
    ],
)
def test_extract_and_clean_text_error_cases(
    payload: bytes,
    filename: str,
    expected_exc: type[Exception],
) -> None:
    with pytest.raises(expected_exc):
        extract_and_clean_text(payload, filename)


@pytest.mark.parametrize(
    ("payload", "filename", "expected_substr"),
    [
        (b"Hello   world!\r\n\r\n\r\nNext\t\tline.", "notes.txt", "Hello world!\n\nNext line."),
        (b"\xef\xbb\xbf# Heading\n\nBody text.", "readme.md", "# Heading\n\nBody text."),
        ("שלום עולם. مرحبا بالعالم.".encode(), "multilingual.txt", "שלום עולם. مرحبا بالعالم."),
        (b"Valid prefix \xff\xfe suffix", "bad_utf8.txt", "Valid prefix"),
    ],
)
def test_extract_and_clean_text_unicode_and_normalization(
    payload: bytes,
    filename: str,
    expected_substr: str,
) -> None:
    cleaned = extract_and_clean_text(payload, filename)
    assert expected_substr in cleaned


def test_extract_pdf_blank_page_raises_empty() -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    buf = io.BytesIO()
    writer.write(buf)

    with pytest.raises(EmptyDocumentError):
        extract_and_clean_text(buf.getvalue(), "blank.pdf")


def test_extract_pdf_with_text() -> None:
    fake_page = MagicMock()
    fake_page.extract_text.return_value = "PDF   page   one.\n\n\nLine two."
    fake_reader = MagicMock()
    fake_reader.pages = [fake_page]

    with patch("rag_eval_bench.ingestion.extractor.PdfReader", return_value=fake_reader):
        result = extract_and_clean_text(b"%PDF-1.4 fake", "sample.pdf")

    assert result == "PDF page one.\n\nLine two."
