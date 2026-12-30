"""Hybrid dense-vector + PostgreSQL full-text search with Reciprocal Rank Fusion."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from psycopg_pool import AsyncConnectionPool

from rag_eval_bench.db.repository import RetrievedChunkRow, keyword_search, vector_search
from rag_eval_bench.retrieval.cache import RedisCache, RetrievedChunk
from rag_eval_bench.retrieval.embeddings import EmbeddingProvider, embed_texts


def compute_rrf_scores(
    vector_results: Sequence[RetrievedChunkRow],
    keyword_results: Sequence[RetrievedChunkRow],
    *,
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Fuse dense vector and keyword rankings via Reciprocal Rank Fusion (1 / (k + rank))."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be > 0")
    if top_k <= 0:
        return []

    fused: dict[str, dict[str, Any]] = {}

    for rank, row in enumerate(vector_results, start=1):
        entry = fused.setdefault(
            row.chunk_id,
            {
                "row": row,
                "score": 0.0,
                "vector_score": None,
                "keyword_score": None,
            },
        )
        entry["score"] += 1.0 / (rrf_k + rank)
        entry["vector_score"] = row.score

    for rank, row in enumerate(keyword_results, start=1):
        entry = fused.setdefault(
            row.chunk_id,
            {
                "row": row,
                "score": 0.0,
                "vector_score": None,
                "keyword_score": None,
            },
        )
        entry["score"] += 1.0 / (rrf_k + rank)
        entry["keyword_score"] = row.score

    ranked = sorted(
        fused.values(),
        key=lambda item: (-float(item["score"]), str(item["row"].chunk_id)),
    )[:top_k]

    return [
        RetrievedChunk(
            chunk_id=item["row"].chunk_id,
            document_id=item["row"].document_id,
            text=item["row"].text,
            chunk_index=item["row"].chunk_index,
            score=round(float(item["score"]), 8),
            vector_score=item["vector_score"],
            keyword_score=item["keyword_score"],
            metadata=item["row"].metadata,
        )
        for item in ranked
    ]


async def hybrid_search_with_cache(
    query: str,
    top_k: int = 5,
    rrf_k: int = 60,
    *,
    db_pool: AsyncConnectionPool[Any],
    cache: RedisCache | None = None,
    embedding_provider: EmbeddingProvider | None = None,
) -> tuple[list[RetrievedChunk], bool]:
    """Execute hybrid retrieval with optional Redis caching and return (chunks, cache_hit)."""
    if not query.strip() or top_k <= 0:
        return [], False

    if cache is not None:
        cached = await cache.get_retrieval(query, top_k, rrf_k)
        if cached is not None:
            return cached, True

    candidate_k = max(top_k * 3, 20)
    query_vectors = await embed_texts([query], provider=embedding_provider)
    query_embedding = query_vectors[0]

    vec_rows, kw_rows = await asyncio.gather(
        vector_search(db_pool, query_embedding, top_k=candidate_k),
        keyword_search(db_pool, query, top_k=candidate_k),
    )
    results = compute_rrf_scores(vec_rows, kw_rows, rrf_k=rrf_k, top_k=top_k)

    if cache is not None:
        await cache.set_retrieval(query, top_k, rrf_k, results)

    return results, False


async def hybrid_search(
    query: str,
    top_k: int = 5,
    rrf_k: int = 60,
    *,
    db_pool: AsyncConnectionPool[Any],
    cache: RedisCache | None = None,
    embedding_provider: EmbeddingProvider | None = None,
) -> list[RetrievedChunk]:
    """Execute hybrid retrieval and return fused RetrievedChunk results."""
    results, _ = await hybrid_search_with_cache(
        query,
        top_k=top_k,
        rrf_k=rrf_k,
        db_pool=db_pool,
        cache=cache,
        embedding_provider=embedding_provider,
    )
    return results
