"""Hybrid retrieval, embedding generation, and Redis caching exports."""

from rag_eval_bench.retrieval.cache import RedisCache, RetrievedChunk
from rag_eval_bench.retrieval.embeddings import (
    DeterministicHashEmbeddingProvider,
    EmbeddingError,
    EmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
    embed_texts,
    get_embedding_provider,
)
from rag_eval_bench.retrieval.hybrid import (
    compute_rrf_scores,
    hybrid_search,
    hybrid_search_with_cache,
)

__all__ = [
    "DeterministicHashEmbeddingProvider",
    "EmbeddingError",
    "EmbeddingProvider",
    "OpenAICompatibleEmbeddingProvider",
    "RedisCache",
    "RetrievedChunk",
    "compute_rrf_scores",
    "embed_texts",
    "get_embedding_provider",
    "hybrid_search",
    "hybrid_search_with_cache",
]
