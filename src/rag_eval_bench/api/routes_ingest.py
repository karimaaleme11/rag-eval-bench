"""Document ingestion API endpoint with SHA-256 idempotent deduplication."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from pydantic import BaseModel

from rag_eval_bench.ingestion import (
    ChunkRecord,
    CorruptedDocumentError,
    EmptyDocumentError,
    UnsupportedFileTypeError,
    chunk_text,
    compute_content_hash,
    extract_and_clean_text,
)

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


@dataclass(frozen=True, slots=True)
class StoredDocument:
    """In-memory ingested document record (replaced by PostgreSQL in Milestone 3)."""

    document_id: str
    filename: str
    content_hash: str
    chunks: tuple[ChunkRecord, ...]
    metadata: dict[str, Any]


class IngestResponse(BaseModel):
    """Response payload for document ingestion."""

    document_id: str
    filename: str
    content_hash: str
    chunk_count: int
    deduplicated: bool
    metadata: dict[str, Any]


def _get_registry(request: Request) -> dict[str, StoredDocument]:
    """Return the app-scoped content-hash registry, initializing lazily if needed."""
    registry: dict[str, StoredDocument] | None = getattr(
        request.app.state, "ingest_registry", None
    )
    if registry is None:
        registry = {}
        request.app.state.ingest_registry = registry
    return registry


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
    """Extract, deduplicate, and chunk an uploaded PDF, Markdown, or text document."""
    parsed_metadata = _parse_metadata(metadata)
    filename = file.filename or "untitled"
    file_bytes = await file.read()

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
    registry = _get_registry(request)

    existing = registry.get(content_hash)
    if existing is not None:
        return IngestResponse(
            document_id=existing.document_id,
            filename=existing.filename,
            content_hash=existing.content_hash,
            chunk_count=len(existing.chunks),
            deduplicated=True,
            metadata=existing.metadata,
        )

    chunks = chunk_text(cleaned_text)
    document_id = str(uuid.uuid4())
    stored = StoredDocument(
        document_id=document_id,
        filename=filename,
        content_hash=content_hash,
        chunks=tuple(chunks),
        metadata=parsed_metadata,
    )
    registry[content_hash] = stored

    return IngestResponse(
        document_id=document_id,
        filename=filename,
        content_hash=content_hash,
        chunk_count=len(chunks),
        deduplicated=False,
        metadata=parsed_metadata,
    )
