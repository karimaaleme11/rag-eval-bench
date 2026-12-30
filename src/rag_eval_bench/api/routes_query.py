"""Grounded Q&A endpoint with strict inline citation enforcement."""

from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from psycopg import OperationalError
from psycopg_pool import AsyncConnectionPool, PoolTimeout
from pydantic import BaseModel, Field

from rag_eval_bench.core.config import Settings, get_settings
from rag_eval_bench.retrieval.cache import RedisCache
from rag_eval_bench.retrieval.embeddings import get_embedding_provider
from rag_eval_bench.retrieval.generator import QueryResponse, generate_grounded_answer
from rag_eval_bench.retrieval.hybrid import hybrid_search_with_cache

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["query"])


class QueryRequest(BaseModel):
    """Input payload for grounded Q&A queries."""

    question: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1, le=200)


@router.post("/query", response_model=QueryResponse)
async def query_documents(request: Request, body: QueryRequest) -> QueryResponse:
    """Retrieve relevant chunks via hybrid search and return a grounded, cited answer."""
    db_pool: AsyncConnectionPool[Any] | None = getattr(request.app.state, "db_pool", None)
    if db_pool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connection pool is not initialized",
        )

    app_settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    cache: RedisCache | None = getattr(request.app.state, "cache", None)
    provider = get_embedding_provider(app_settings)

    retrieval_start = time.perf_counter()
    try:
        chunks, cache_hit = await hybrid_search_with_cache(
            body.question,
            top_k=body.top_k,
            rrf_k=body.rrf_k,
            db_pool=db_pool,
            cache=cache,
            embedding_provider=provider,
        )
    except (OperationalError, PoolTimeout) as exc:
        logger.error(
            "Database unavailable during hybrid search",
            extra={"error": str(exc) or type(exc).__name__},
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PostgreSQL database is unavailable",
        ) from exc

    retrieval_ms = round((time.perf_counter() - retrieval_start) * 1000.0, 2)
    return await generate_grounded_answer(
        body.question,
        chunks,
        cache_hit=cache_hit,
        retrieval_ms=retrieval_ms,
        settings=app_settings,
    )
