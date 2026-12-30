"""Document ingestion API endpoint backed by PostgreSQL and Redis cache invalidation."""

from __future__ import annotations

import json
import logging
from typing import Annotated, Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from psycopg import OperationalError
from psycopg_pool import AsyncConnectionPool, PoolTimeout
from pydantic import BaseModel

from rag_eval_bench.core.config import Settings, get_settings
from rag_eval_bench.db.repository import get_document_by_hash, ingest_document_transactional
from rag_eval_bench.ingestion import (
    CorruptedDocumentError,
    EmptyDocumentError,
    UnsupportedFileTypeError,
    chunk_text,
    compute_content_hash,
    extract_and_clean_text,
)
from rag_eval_bench.retrieval.cache import RedisCache
from rag_eval_bench.retrieval.embeddings import embed_texts, get_embedding_provider

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


class IngestResponse(BaseModel):
    """Response payload for document ingestion."""

    document_id: str
    filename: str
    content_hash: str
    chunk_count: int
    deduplicated: bool
    metadata: dict[str, Any]


def _parse_metadata(raw_metadata: str | None) -> dict[str, Any]:
    """Parse optional JSON metadata form field into a dictionary."""
    if raw_metadata is None or not raw_metadata.strip():
        return {}
    try:
        parsed = json.loads(raw_metadata)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid JSON in metadata field: {exc.msg}",
        ) from exc
    if not isinstance(parsed, dict):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="metadata field must be a JSON object",
        )
    return parsed


@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    metadata: Annotated[str | None, Form()] = None,
) -> IngestResponse:
    """Extract, deduplicate, embed, and persist a PDF, Markdown, or text document."""
    parsed_metadata = _parse_metadata(metadata)
    filename = file.filename or "untitled"
    app_settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    file_bytes = await file.read()
    if len(file_bytes) > app_settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {app_settings.max_upload_bytes} bytes",
        )

    try:
        cleaned_text = extract_and_clean_text(file_bytes, filename)
    except UnsupportedFileTypeError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc
    except (EmptyDocumentError, CorruptedDocumentError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    content_hash = compute_content_hash(cleaned_text)
    db_pool: AsyncConnectionPool[Any] | None = getattr(request.app.state, "db_pool", None)
    if db_pool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connection pool is not initialized",
        )

    try:
        existing = await get_document_by_hash(db_pool, content_hash)
        if existing is not None:
            existing_id, existing_count = existing
            return IngestResponse(
                document_id=str(existing_id),
                filename=filename,
                content_hash=content_hash,
                chunk_count=existing_count,
                deduplicated=True,
                metadata=parsed_metadata,
            )

        chunks = chunk_text(cleaned_text)
        provider = get_embedding_provider(app_settings)
        embeddings = await embed_texts(
            [chunk.text for chunk in chunks],
            provider=provider,
            batch_size=app_settings.embedding_batch_size,
        )

        doc_id, chunk_count, deduplicated = await ingest_document_transactional(
            db_pool,
            filename=filename,
            content_hash=content_hash,
            chunks=chunks,
            embeddings=embeddings,
            metadata=parsed_metadata,
        )
    except (OperationalError, PoolTimeout) as exc:
        logger.error(
            "Database unavailable during document ingest",
            extra={"error": str(exc) or type(exc).__name__},
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PostgreSQL database is unavailable",
        ) from exc

    if not deduplicated:
        cache: RedisCache | None = getattr(request.app.state, "cache", None)
        if cache is not None:
            await cache.invalidate_all()

    return IngestResponse(
        document_id=str(doc_id),
        filename=filename,
        content_hash=content_hash,
        chunk_count=chunk_count,
        deduplicated=deduplicated,
        metadata=parsed_metadata,
    )
