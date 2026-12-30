"""Batched embedding generation with retry/backoff and provider abstraction."""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from typing import Protocol

import httpx

from rag_eval_bench.core.config import Settings, get_settings

_TOKEN_RE = re.compile(r"\w+")


class EmbeddingError(Exception):
    """Raised when an embedding provider fails after exhausting retries."""


class EmbeddingProvider(Protocol):
    """Protocol for async text embedding providers."""

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Return embedding vectors for a batch of input texts."""
        ...


class DeterministicHashEmbeddingProvider:
    """Offline, zero-dependency deterministic embedding provider using feature hashing."""

    def __init__(self, dim: int = 384) -> None:
        if dim <= 0:
            raise ValueError("dim must be > 0")
        self.dim = dim

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0.0:
            vec = [x / norm for x in vec]
        return vec


class OpenAICompatibleEmbeddingProvider:
    """HTTP embedding provider compatible with OpenAI / vLLM / TEI /embeddings APIs."""

    def __init__(
        self,
        api_url: str,
        api_key: str,
        model: str = "text-embedding-3-small",
        timeout_s: float = 30.0,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.model, "input": texts}
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            response = await client.post(
                f"{self.api_url}/embeddings",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            body = response.json()

        data = sorted(body["data"], key=lambda item: int(item["index"]))
        return [[float(x) for x in item["embedding"]] for item in data]


def get_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    """Build the configured embedding provider, falling back to deterministic hashing."""
    cfg = settings or get_settings()
    if cfg.embedding_api_url and cfg.embedding_api_key:
        return OpenAICompatibleEmbeddingProvider(
            api_url=cfg.embedding_api_url,
            api_key=cfg.embedding_api_key,
            model=cfg.embedding_model,
        )
    return DeterministicHashEmbeddingProvider(dim=cfg.embedding_dim)


async def _embed_with_retry(
    provider: EmbeddingProvider,
    batch: list[str],
    *,
    max_retries: int,
    base_delay_s: float,
) -> list[list[float]]:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return await provider.embed_batch(batch)
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries:
                break
            await asyncio.sleep(base_delay_s * (2**attempt))

    raise EmbeddingError(
        f"Embedding batch failed after {max_retries + 1} attempts: {last_exc}"
    ) from last_exc


async def embed_texts(
    texts: list[str],
    *,
    provider: EmbeddingProvider | None = None,
    batch_size: int = 32,
    max_retries: int = 3,
    base_delay_s: float = 0.25,
) -> list[list[float]]:
    """Generate embeddings for texts in batches with exponential backoff retries."""
    if not texts:
        return []
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")

    active_provider = provider or get_embedding_provider()
    vectors: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        batch_vectors = await _embed_with_retry(
            active_provider,
            batch,
            max_retries=max_retries,
            base_delay_s=base_delay_s,
        )
        vectors.extend(batch_vectors)

    return vectors
