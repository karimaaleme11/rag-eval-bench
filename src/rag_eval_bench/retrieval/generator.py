"""Grounded Q&A generation with strict inline [chunk_id] citation enforcement."""

from __future__ import annotations

import re
import time
from collections.abc import Sequence

import httpx
from pydantic import BaseModel

from rag_eval_bench.core.config import Settings, get_settings
from rag_eval_bench.retrieval.cache import RetrievedChunk

INSUFFICIENT_CONTEXT = "INSUFFICIENT_CONTEXT"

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
        "how",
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
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


class QueryResponse(BaseModel):
    """Grounded Q&A response with citations, scores, and latency telemetry."""

    answer: str
    cited_chunk_ids: list[str]
    similarity_scores: dict[str, float]
    cache_hit: bool
    retrieval_ms: float
    generation_ms: float
    total_ms: float


def build_grounded_system_prompt() -> str:
    """Construct the strict system prompt enforcing context-only answers and citations."""
    return (
        "You are a factual question-answering assistant. "
        "Answer the user's question EXCLUSIVELY using the provided context chunks. "
        "Every factual claim MUST include an inline citation in the exact format [chunk_id] "
        "matching one of the provided chunk IDs. "
        f"If the provided context does not contain enough information to answer, reply with "
        f"exactly '{INSUFFICIENT_CONTEXT}' and nothing else."
    )


def build_grounded_user_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks and the user question into a grounded prompt."""
    context_blocks = [f"[{chunk.chunk_id}]\n{chunk.text}" for chunk in chunks]
    context_str = "\n\n".join(context_blocks)
    return f"Context:\n{context_str}\n\nQuestion: {question}"


def extract_cited_chunk_ids(answer: str, valid_chunk_ids: set[str]) -> list[str]:
    """Extract unique inline [chunk_id] citations that exist in the retrieved context."""
    cited: list[str] = []
    seen: set[str] = set()
    for match in _CITATION_RE.finditer(answer):
        cid = match.group(1)
        if cid in valid_chunk_ids and cid not in seen:
            seen.add(cid)
            cited.append(cid)
    return cited


def _significant_tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1}


def _extractive_grounded_answer(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    """Deterministic offline grounded answer generator with inline [chunk_id] citations."""
    q_tokens = _significant_tokens(question)
    if not q_tokens:
        return INSUFFICIENT_CONTEXT

    scored_chunks: list[tuple[int, RetrievedChunk]] = []
    for chunk in chunks:
        overlap = len(q_tokens & _significant_tokens(chunk.text))
        if overlap > 0:
            scored_chunks.append((overlap, chunk))

    if not scored_chunks:
        return INSUFFICIENT_CONTEXT

    scored_chunks.sort(key=lambda pair: (-pair[0], -pair[1].score, pair[1].chunk_id))
    top_snippets = []
    for _, chunk in scored_chunks[:2]:
        snippet = chunk.text.strip().replace("\n", " ")
        if len(snippet) > 280:
            snippet = snippet[:277].rstrip() + "..."
        top_snippets.append(f"{snippet} [{chunk.chunk_id}]")

    return " ".join(top_snippets)


async def _call_openai_compatible_llm(
    system_prompt: str,
    user_prompt: str,
    settings: Settings,
) -> str:
    """Call an OpenAI-compatible /chat/completions endpoint."""
    assert settings.llm_api_url is not None
    assert settings.llm_api_key is not None
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.llm_model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            f"{settings.llm_api_url.rstrip('/')}/chat/completions",
            headers=headers,
            json=payload,
        )
        response.raise_for_status()
        data = response.json()
    return str(data["choices"][0]["message"]["content"]).strip()


async def generate_grounded_answer(
    question: str,
    chunks: list[RetrievedChunk],
    *,
    cache_hit: bool = False,
    retrieval_ms: float = 0.0,
    settings: Settings | None = None,
) -> QueryResponse:
    """Generate a grounded answer with enforced inline citations or INSUFFICIENT_CONTEXT."""
    gen_start = time.perf_counter()
    similarity_scores = {chunk.chunk_id: chunk.score for chunk in chunks}

    if not chunks:
        generation_ms = round((time.perf_counter() - gen_start) * 1000.0, 2)
        total_ms = round(retrieval_ms + generation_ms, 2)
        return QueryResponse(
            answer=INSUFFICIENT_CONTEXT,
            cited_chunk_ids=[],
            similarity_scores={},
            cache_hit=cache_hit,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            total_ms=total_ms,
        )

    cfg = settings or get_settings()
    if cfg.llm_api_url and cfg.llm_api_key:
        system_prompt = build_grounded_system_prompt()
        user_prompt = build_grounded_user_prompt(question, chunks)
        answer = await _call_openai_compatible_llm(system_prompt, user_prompt, cfg)
    else:
        answer = _extractive_grounded_answer(question, chunks)

    valid_ids = {chunk.chunk_id for chunk in chunks}
    cited_chunk_ids = extract_cited_chunk_ids(answer, valid_ids)

    if answer.strip() != INSUFFICIENT_CONTEXT and not cited_chunk_ids:
        answer = INSUFFICIENT_CONTEXT

    generation_ms = round((time.perf_counter() - gen_start) * 1000.0, 2)
    total_ms = round(retrieval_ms + generation_ms, 2)

    return QueryResponse(
        answer=answer,
        cited_chunk_ids=cited_chunk_ids,
        similarity_scores=similarity_scores,
        cache_hit=cache_hit,
        retrieval_ms=retrieval_ms,
        generation_ms=generation_ms,
        total_ms=total_ms,
    )
