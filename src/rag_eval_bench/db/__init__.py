"""Database connection pool, schema, and repository exports."""

from rag_eval_bench.db.pool import close_db_pool, create_db_pool, init_schema, open_db_pool
from rag_eval_bench.db.repository import (
    DocumentRow,
    EvalResultInput,
    RetrievedChunkRow,
    bulk_insert_chunks,
    get_document_by_hash,
    ingest_document_transactional,
    keyword_search,
    save_eval_run,
    upsert_document,
    vector_search,
)

__all__ = [
    "DocumentRow",
    "EvalResultInput",
    "RetrievedChunkRow",
    "bulk_insert_chunks",
    "close_db_pool",
    "create_db_pool",
    "get_document_by_hash",
    "ingest_document_transactional",
    "init_schema",
    "keyword_search",
    "open_db_pool",
    "save_eval_run",
    "upsert_document",
    "vector_search",
]
