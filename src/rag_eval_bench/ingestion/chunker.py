"""Deterministic content hashing and sentence-aware sliding-window chunking."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    """A single text chunk with deterministic character offsets and token count."""

    text: str
    chunk_index: int
    start_char: int
    end_char: int
    token_count: int


def compute_content_hash(text: str) -> str:
    """Return the deterministic SHA-256 hex digest of normalized document text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _count_tokens(text: str) -> int:
    """Count whitespace-delimited tokens deterministically."""
    return len(text.split())


def _split_sentence_spans(text: str) -> list[tuple[int, int]]:
    """Split text into trimmed (start_char, end_char) sentence spans."""
    spans: list[tuple[int, int]] = []
    cursor = 0

    for match in _SENTENCE_END_RE.finditer(text):
        raw_end = match.start()
        _append_trimmed_span(text, cursor, raw_end, spans)
        cursor = match.end()

    _append_trimmed_span(text, cursor, len(text), spans)
    return spans


def _append_trimmed_span(
    text: str,
    start: int,
    end: int,
    spans: list[tuple[int, int]],
) -> None:
    """Trim leading/trailing whitespace from a span and append if non-empty."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start < end:
        spans.append((start, end))


def _split_long_span(
    text: str,
    start: int,
    end: int,
    chunk_size: int,
    overlap: int,
) -> list[tuple[int, int]]:
    """Split a single span exceeding chunk_size into overlapping sub-spans."""
    sub_spans: list[tuple[int, int]] = []
    pos = start

    while pos < end:
        window_end = min(pos + chunk_size, end)
        if window_end < end:
            space_idx = text.rfind(" ", pos, window_end)
            if space_idx > pos:
                window_end = space_idx

        _append_trimmed_span(text, pos, window_end, sub_spans)
        if window_end >= end:
            break

        next_pos = max(pos + 1, window_end - overlap)
        if next_pos < end and not text[next_pos].isspace():
            prev_space = text.rfind(" ", pos, next_pos)
            if prev_space > pos:
                next_pos = prev_space + 1
        while next_pos < end and text[next_pos].isspace():
            next_pos += 1
        pos = next_pos

    return sub_spans


def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[ChunkRecord]:
    """Split text into sentence-aware overlapping chunks preserving character offsets.

    Args:
        text: Input document text.
        chunk_size: Maximum character length per chunk (must be > 0).
        overlap: Target character overlap between consecutive chunks (0 <= overlap < chunk_size).

    Returns:
        Ordered list of ChunkRecord instances.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    if not text or not text.strip():
        return []

    raw_spans = _split_sentence_spans(text)
    spans: list[tuple[int, int]] = []
    for s_start, s_end in raw_spans:
        if s_end - s_start > chunk_size:
            spans.extend(_split_long_span(text, s_start, s_end, chunk_size, overlap))
        else:
            spans.append((s_start, s_end))

    chunks: list[ChunkRecord] = []
    idx = 0
    total = len(spans)

    while idx < total:
        chunk_start = spans[idx][0]
        chunk_end = spans[idx][1]
        last_idx = idx

        while last_idx + 1 < total and spans[last_idx + 1][1] - chunk_start <= chunk_size:
            last_idx += 1
            chunk_end = spans[last_idx][1]

        chunk_str = text[chunk_start:chunk_end]
        chunks.append(
            ChunkRecord(
                text=chunk_str,
                chunk_index=len(chunks),
                start_char=chunk_start,
                end_char=chunk_end,
                token_count=_count_tokens(chunk_str),
            )
        )

        if last_idx + 1 >= total:
            break

        if overlap == 0:
            idx = last_idx + 1
            continue

        overlap_target = chunk_end - overlap
        next_idx = last_idx
        while next_idx > idx and spans[next_idx - 1][0] >= overlap_target:
            next_idx -= 1

        if next_idx == idx:
            next_idx = last_idx + 1

        idx = next_idx

    return chunks
