"""Document ingestion, text extraction, hashing, and chunking exports."""

from rag_eval_bench.ingestion.chunker import (
    ChunkRecord,
    chunk_text,
    compute_content_hash,
)
from rag_eval_bench.ingestion.extractor import (
    CorruptedDocumentError,
    EmptyDocumentError,
    IngestionError,
    UnsupportedFileTypeError,
    extract_and_clean_text,
)

__all__ = [
    "ChunkRecord",
    "CorruptedDocumentError",
    "EmptyDocumentError",
    "IngestionError",
    "UnsupportedFileTypeError",
    "chunk_text",
    "compute_content_hash",
    "extract_and_clean_text",
]
