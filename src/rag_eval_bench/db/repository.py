"""Transactional PostgreSQL repository for documents, chunks, search, and eval runs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from psycopg import AsyncConnection
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from rag_eval_bench.ingestion.chunker import ChunkRecord


@dataclass(frozen=True, slots=True)
class DocumentRow:
    """Persisted document metadata."""

    id: UUID
    filename: str
    content_hash: str
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RetrievedChunkRow:
    """Chunk row returned by vector or full-text search."""

    chunk_id: str
    document_id: str
    text: str
    chunk_index: int
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EvalResultInput:
    """Single evaluation question result to persist under an eval run."""

    question: str
    retrieved_chunk_ids: list[str]
    cited_chunk_ids: list[str]
    answer: str
    metrics: dict[str, float]
    latency_ms: float


def _format_vector(embedding: Sequence[float]) -> str:
    """Format a float vector into pgvector literal syntax."""
    return "[" + ",".join(f"{v:.8f}" for v in embedding) + "]"


async def get_document_by_hash(
    pool: AsyncConnectionPool[Any],
    content_hash: str,
) -> tuple[UUID, int] | None:
    """Return (document_id, chunk_count) if a content_hash already exists."""
    async with pool.connection() as conn:
        cur = await conn.execute(
            """
            SELECT d.id, COUNT(c.id)::int AS chunk_count
            FROM documents d
            LEFT JOIN chunks c ON c.document_id = d.id
            WHERE d.content_hash = %s
            GROUP BY d.id
            """,
            (content_hash,),
        )
        row = await cur.fetchone()
        if row is None:
            return None
        return UUID(str(row[0])), int(row[1])


async def upsert_document(
    conn: AsyncConnection[Any],
    filename: str,
    content_hash: str,
    metadata: dict[str, Any] | None = None,
) -> tuple[UUID, bool]:
    """Insert a document idempotently by content_hash inside an active transaction.

    Returns:
        Tuple of (document_id, deduplicated) where deduplicated is True if the row existed.
    """
    meta = metadata or {}
    cur = await conn.execute(
        """
        INSERT INTO documents (filename, content_hash, metadata)
        VALUES (%s, %s, %s)
        ON CONFLICT (content_hash) DO NOTHING
        RETURNING id
        """,
        (filename, content_hash, Jsonb(meta)),
    )
    inserted = await cur.fetchone()
    if inserted is not None:
        return UUID(str(inserted[0])), False

    existing_cur = await conn.execute(
        "SELECT id FROM documents WHERE content_hash = %s",
        (content_hash,),
    )
    existing = await existing_cur.fetchone()
    if existing is None:
        raise RuntimeError(f"Failed to upsert or fetch document for hash {content_hash}")
    return UUID(str(existing[0])), True


async def bulk_insert_chunks(
    conn: AsyncConnection[Any],
    document_id: UUID,
    chunks: Sequence[ChunkRecord],
    embeddings: Sequence[Sequence[float]] | None = None,
    metadata: dict[str, Any] | None = None,
) -> int:
    """Bulk-insert chunks for a document within an active transaction."""
    if not chunks:
        return 0
    if embeddings is not None and len(embeddings) != len(chunks):
        raise ValueError("embeddings length must match chunks length")

    meta_json = Jsonb(metadata or {})
    params: list[tuple[Any, ...]] = []
    for idx, chunk in enumerate(chunks):
        vec_literal = _format_vector(embeddings[idx]) if embeddings is not None else None
        params.append(
            (
                str(document_id),
                chunk.chunk_index,
                chunk.text,
                chunk.start_char,
                chunk.end_char,
                chunk.token_count,
                vec_literal,
                meta_json,
            )
        )

    async with conn.cursor() as cur:
        await cur.executemany(
            """
            INSERT INTO chunks (
                document_id, chunk_index, text, start_char, end_char,
                token_count, embedding, metadata
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s::vector, %s)
            ON CONFLICT (document_id, chunk_index) DO NOTHING
            """,
            params,
        )
    return len(chunks)


async def ingest_document_transactional(
    pool: AsyncConnectionPool[Any],
    filename: str,
    content_hash: str,
    chunks: Sequence[ChunkRecord],
    embeddings: Sequence[Sequence[float]] | None = None,
    metadata: dict[str, Any] | None = None,
) -> tuple[UUID, int, bool]:
    """Atomically upsert a document and bulk-insert its chunks, rolling back on error."""
    async with pool.connection() as conn:
        async with conn.transaction():
            doc_id, deduplicated = await upsert_document(conn, filename, content_hash, metadata)
            if deduplicated:
                count_cur = await conn.execute(
                    "SELECT COUNT(*)::int FROM chunks WHERE document_id = %s",
                    (str(doc_id),),
                )
                count_row = await count_cur.fetchone()
                existing_count = int(count_row[0]) if count_row is not None else 0
                return doc_id, existing_count, True

            inserted_count = await bulk_insert_chunks(
                conn,
                doc_id,
                chunks,
                embeddings=embeddings,
                metadata=metadata,
            )
            return doc_id, inserted_count, False


async def save_eval_run(
    pool: AsyncConnectionPool[Any],
    config_name: str,
    config: dict[str, Any],
    metrics: dict[str, Any],
    results: Sequence[EvalResultInput],
    dataset_id: UUID | None = None,
) -> UUID:
    """Persist an evaluation run and its per-question results atomically."""
    async with pool.connection() as conn:
        async with conn.transaction():
            run_cur = await conn.execute(
                """
                INSERT INTO eval_runs (dataset_id, config_name, config, metrics)
                VALUES (%s, %s, %s, %s)
                RETURNING id
                """,
                (
                    str(dataset_id) if dataset_id is not None else None,
                    config_name,
                    Jsonb(config),
                    Jsonb(metrics),
                ),
            )
            run_row = await run_cur.fetchone()
            if run_row is None:
                raise RuntimeError("Failed to insert eval_runs row")
            run_id = UUID(str(run_row[0]))

            if results:
                result_params = [
                    (
                        str(run_id),
                        item.question,
                        Jsonb(item.retrieved_chunk_ids),
                        Jsonb(item.cited_chunk_ids),
                        item.answer,
                        Jsonb(item.metrics),
                        item.latency_ms,
                    )
                    for item in results
                ]
                async with conn.cursor() as cur:
                    await cur.executemany(
                        """
                        INSERT INTO eval_results (
                            run_id, question, retrieved_chunk_ids, cited_chunk_ids,
                            answer, metrics, latency_ms
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        result_params,
                    )
            return run_id


async def vector_search(
    pool: AsyncConnectionPool[Any],
    query_embedding: Sequence[float],
    top_k: int = 5,
) -> list[RetrievedChunkRow]:
    """Retrieve top-k chunks ordered by pgvector cosine similarity."""
    vec_literal = _format_vector(query_embedding)
    async with pool.connection() as conn:
        cur = await conn.execute(
            """
            SELECT
                id::text,
                document_id::text,
                text,
                chunk_index,
                1.0 - (embedding <=> %s::vector) AS similarity,
                metadata
            FROM chunks
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (vec_literal, vec_literal, top_k),
        )
        rows = await cur.fetchall()

    return [
        RetrievedChunkRow(
            chunk_id=str(row[0]),
            document_id=str(row[1]),
            text=str(row[2]),
            chunk_index=int(row[3]),
            score=float(row[4]),
            metadata=dict(row[5]) if isinstance(row[5], dict) else {},
        )
        for row in rows
    ]


async def keyword_search(
    pool: AsyncConnectionPool[Any],
    query: str,
    top_k: int = 5,
) -> list[RetrievedChunkRow]:
    """Retrieve top-k chunks using PostgreSQL GIN full-text ts_rank_cd scoring."""
    async with pool.connection() as conn:
        cur = await conn.execute(
            """
            SELECT
                id::text,
                document_id::text,
                text,
                chunk_index,
                ts_rank_cd(text_search, websearch_to_tsquery('english', %s)) AS rank,
                metadata
            FROM chunks
            WHERE text_search @@ websearch_to_tsquery('english', %s)
            ORDER BY rank DESC
            LIMIT %s
            """,
            (query, query, top_k),
        )
        rows = await cur.fetchall()

    return [
        RetrievedChunkRow(
            chunk_id=str(row[0]),
            document_id=str(row[1]),
            text=str(row[2]),
            chunk_index=int(row[3]),
            score=float(row[4]),
            metadata=dict(row[5]) if isinstance(row[5], dict) else {},
        )
        for row in rows
    ]
