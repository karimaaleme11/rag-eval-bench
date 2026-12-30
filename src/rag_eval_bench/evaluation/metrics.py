"""Quantitative retrieval, citation faithfulness, and latency metrics."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

_CITATION_RE = re.compile(r"\[([A-Za-z0-9_.:-]+)\]")
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "with",
    }
)


def compute_recall_at_k(
    retrieved_ids: list[str],
    ground_truth_ids: set[str],
    k: int,
) -> float:
    """Compute Recall@k over deduplicated top-k retrieved chunk IDs."""
    if k <= 0 or not retrieved_ids or not ground_truth_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return round(len(top_k & ground_truth_ids) / len(ground_truth_ids), 6)


def compute_mrr(
    retrieved_ids: list[str],
    ground_truth_ids: set[str],
) -> float:
    """Compute Mean Reciprocal Rank (1 / rank of first relevant retrieved ID)."""
    if not retrieved_ids or not ground_truth_ids:
        return 0.0
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in ground_truth_ids:
            return round(1.0 / rank, 6)
    return 0.0


def compute_ndcg_at_k(
    retrieved_ids: list[str],
    ground_truth_ids: set[str],
    k: int,
) -> float:
    """Compute binary-relevance NDCG@k over top-k retrieved chunk IDs."""
    if k <= 0 or not retrieved_ids or not ground_truth_ids:
        return 0.0

    seen: set[str] = set()
    dcg = 0.0
    for rank, chunk_id in enumerate(retrieved_ids[:k], start=1):
        if chunk_id in ground_truth_ids and chunk_id not in seen:
            seen.add(chunk_id)
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(ground_truth_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0
    return round(dcg / idcg, 6)


def _content_tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1}


def verify_citation_faithfulness(
    answer: str,
    cited_chunks: list[str],
    *,
    valid_chunk_ids: set[str] | None = None,
) -> float:
    """Verify inline citations exist in retrieved context and measure lexical overlap.

    Returns 1.0 for explicit ``INSUFFICIENT_CONTEXT`` abstention, 0.0 if any cited
    ``[chunk_id]`` is missing from ``valid_chunk_ids`` (when provided) or if no cited
    chunk text is supplied, and otherwise returns the fraction of answer content tokens
    grounded in ``cited_chunks``.
    """
    stripped = answer.strip()
    if not stripped:
        return 0.0
    if stripped == "INSUFFICIENT_CONTEXT":
        return 1.0

    if valid_chunk_ids is not None:
        referenced_ids = _CITATION_RE.findall(stripped)
        if not referenced_ids or any(cid not in valid_chunk_ids for cid in referenced_ids):
            return 0.0

    if not cited_chunks:
        return 0.0

    answer_body = _CITATION_RE.sub(" ", stripped)
    answer_tokens = _content_tokens(answer_body)
    if not answer_tokens:
        return 0.0

    context_tokens: set[str] = set()
    for chunk_text in cited_chunks:
        context_tokens.update(_content_tokens(chunk_text))

    if not context_tokens:
        return 0.0

    overlap = len(answer_tokens & context_tokens)
    return round(overlap / len(answer_tokens), 6)


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile on a non-empty sorted sequence."""
    if len(sorted_values) == 1:
        return round(float(sorted_values[0]), 2)
    pos = (pct / 100.0) * (len(sorted_values) - 1)
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return round(float(sorted_values[lower]), 2)
    weight = pos - lower
    interpolated = sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight
    return round(float(interpolated), 2)


def compute_latency_percentiles(latencies_ms: list[float]) -> dict[str, float]:
    """Compute p50, p95, and p99 latency percentiles in milliseconds."""
    if not latencies_ms:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
    ordered = sorted(latencies_ms)
    return {
        "p50": _percentile(ordered, 50.0),
        "p95": _percentile(ordered, 95.0),
        "p99": _percentile(ordered, 99.0),
    }
