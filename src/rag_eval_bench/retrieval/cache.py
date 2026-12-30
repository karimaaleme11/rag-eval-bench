"""Redis-backed retrieval cache with TTL and document-ingest invalidation."""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from pydantic import BaseModel, Field
from redis.asyncio import Redis

logger = logging.getLogger(__name__)


class RetrievedChunk(BaseModel):
    """Ranked chunk returned from hybrid or single-mode retrieval."""

    chunk_id: str
    document_id: str
    text: str
    chunk_index: int
    score: float
    vector_score: float | None = None
    keyword_score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RedisCache:
    """Async Redis cache for retrieval results with graceful degradation."""

    def __init__(
        self,
        client: Redis,
        *,
        ttl_seconds: int = 300,
        key_prefix: str = "rag_eval_bench:retrieval",
    ) -> None:
        self._client = client
        self.ttl_seconds = ttl_seconds
        self.key_prefix = key_prefix

    def _build_key(self, query: str, top_k: int, rrf_k: int) -> str:
        raw = f"{query.strip()}|{top_k}|{rrf_k}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"{self.key_prefix}:{digest}"

    async def get_retrieval(
        self,
        query: str,
        top_k: int,
        rrf_k: int,
    ) -> list[RetrievedChunk] | None:
        """Fetch cached retrieval results, returning None on miss or Redis failure."""
        if self.ttl_seconds <= 0:
            return None

        key = self._build_key(query, top_k, rrf_k)
        try:
            raw = await self._client.get(key)
        except Exception as exc:
            logger.warning(
                "Redis cache read failed; bypassing cache",
                extra={"error": str(exc) or type(exc).__name__},
            )
            return None

        if raw is None:
            return None

        try:
            items = json.loads(raw)
            return [RetrievedChunk.model_validate(item) for item in items]
        except Exception as exc:
            logger.warning(
                "Corrupted cache entry ignored",
                extra={"key": key, "error": str(exc) or type(exc).__name__},
            )
            return None

    async def set_retrieval(
        self,
        query: str,
        top_k: int,
        rrf_k: int,
        chunks: list[RetrievedChunk],
    ) -> None:
        """Store retrieval results with configured TTL."""
        if self.ttl_seconds <= 0:
            return

        key = self._build_key(query, top_k, rrf_k)
        payload = json.dumps([chunk.model_dump() for chunk in chunks])
        try:
            await self._client.set(key, payload, ex=self.ttl_seconds)
        except Exception as exc:
            logger.warning(
                "Redis cache write failed; continuing without caching",
                extra={"error": str(exc) or type(exc).__name__},
            )

    async def invalidate_all(self) -> int:
        """Invalidate all cached retrieval entries (called on new document ingest)."""
        pattern = f"{self.key_prefix}:*"
        deleted = 0
        try:
            cursor = 0
            while True:
                cursor, keys = await self._client.scan(cursor=cursor, match=pattern, count=200)
                if keys:
                    deleted += int(await self._client.delete(*keys))
                if cursor == 0:
                    break
        except Exception as exc:
            logger.warning(
                "Redis cache invalidation failed",
                extra={"error": str(exc) or type(exc).__name__},
            )
        return deleted
