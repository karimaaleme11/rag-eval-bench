"""Unit tests for structured logging, DB pool/repository, and health probes."""

from __future__ import annotations

import json
import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from rag_eval_bench.api.main import _check_postgres, _check_redis
from rag_eval_bench.core.logging import JsonFormatter, configure_logging, request_id_ctx
from rag_eval_bench.db.pool import close_db_pool, create_db_pool, open_db_pool
from rag_eval_bench.db.repository import (
    EvalResultInput,
    get_document_by_hash,
    ingest_document_transactional,
    keyword_search,
    save_eval_run,
    vector_search,
)
from rag_eval_bench.ingestion.chunker import ChunkRecord


def test_json_formatter_with_request_id_and_exception() -> None:
    configure_logging("INFO")
    formatter = JsonFormatter()
    token = request_id_ctx.set("req-xyz")
    try:
        try:
            raise ValueError("boom")
        except ValueError as err:
            record = logging.LogRecord(
                name="test.logger",
                level=logging.ERROR,
                pathname=__file__,
                lineno=10,
                msg="failed step",
                args=(),
                exc_info=(type(err), err, err.__traceback__),
            )
            record.custom_field = 42
            formatted = json.loads(formatter.format(record))
    finally:
        request_id_ctx.reset(token)

    assert formatted["request_id"] == "req-xyz"
    assert formatted["message"] == "failed step"
    assert formatted["custom_field"] == 42
    assert "ValueError: boom" in formatted["exc_info"]


def _make_mock_pool(conn: MagicMock) -> MagicMock:
    pool = MagicMock()
    pool.open = AsyncMock()
    pool.close = AsyncMock()

    @asynccontextmanager
    async def _conn_ctx() -> Any:
        yield conn

    pool.connection = _conn_ctx
    return pool


def _make_mock_conn() -> MagicMock:
    conn = MagicMock()
    conn.execute = AsyncMock()

    @asynccontextmanager
    async def _tx_ctx() -> Any:
        yield

    conn.transaction = _tx_ctx

    cursor = MagicMock()
    cursor.executemany = AsyncMock()

    @asynccontextmanager
    async def _cursor_ctx() -> Any:
        yield cursor

    conn.cursor = _cursor_ctx
    return conn


async def test_db_pool_lifecycle_and_degraded_startup() -> None:
    pool = create_db_pool("postgresql://postgres:postgres@localhost:5432/test")
    assert pool is not None

    mock_conn = _make_mock_conn()
    mock_pool = _make_mock_pool(mock_conn)
    assert await open_db_pool(mock_pool, init_tables=True) is True
    mock_conn.execute.assert_awaited_once()

    mock_conn.execute.side_effect = RuntimeError("db down")
    assert await open_db_pool(mock_pool, init_tables=True) is False
    await close_db_pool(mock_pool)


async def test_repository_ingest_eval_and_search() -> None:
    doc_uuid = uuid.uuid4()
    run_uuid = uuid.uuid4()
    conn = _make_mock_conn()
    pool = _make_mock_pool(conn)

    # get_document_by_hash -> found
    cur_found = MagicMock()
    cur_found.fetchone = AsyncMock(return_value=(str(doc_uuid), 2))
    conn.execute = AsyncMock(return_value=cur_found)
    assert await get_document_by_hash(pool, "abc") == (doc_uuid, 2)

    # ingest_document_transactional -> new document
    insert_cur = MagicMock()
    insert_cur.fetchone = AsyncMock(return_value=(str(doc_uuid),))
    conn.execute = AsyncMock(return_value=insert_cur)
    chunk = ChunkRecord(text="hello", chunk_index=0, start_char=0, end_char=5, token_count=1)
    res_id, count, dedup = await ingest_document_transactional(
        pool,
        filename="a.txt",
        content_hash="abc",
        chunks=[chunk],
        embeddings=[[0.1, 0.2]],
    )
    assert res_id == doc_uuid
    assert count == 1
    assert dedup is False

    # save_eval_run
    run_cur = MagicMock()
    run_cur.fetchone = AsyncMock(return_value=(str(run_uuid),))
    conn.execute = AsyncMock(return_value=run_cur)
    saved_run = await save_eval_run(
        pool,
        config_name="hybrid",
        config={"top_k": 5},
        metrics={"mean_recall_at_k": 1.0},
        results=[
            EvalResultInput(
                question="q",
                retrieved_chunk_ids=["c1"],
                cited_chunk_ids=["c1"],
                answer="ans [c1]",
                metrics={"recall_at_k": 1.0},
                latency_ms=5.0,
            )
        ],
    )
    assert saved_run == run_uuid

    # vector_search & keyword_search
    search_cur = MagicMock()
    search_cur.fetchall = AsyncMock(
        return_value=[("c1", str(doc_uuid), "hello", 0, 0.95, {"source": "test"})]
    )
    conn.execute = AsyncMock(return_value=search_cur)
    vec_rows = await vector_search(pool, [0.1, 0.2], top_k=3)
    kw_rows = await keyword_search(pool, "hello", top_k=3)
    assert len(vec_rows) == 1 and vec_rows[0].chunk_id == "c1"
    assert len(kw_rows) == 1 and kw_rows[0].score == 0.95


async def test_health_probes_direct() -> None:
    conn = _make_mock_conn()
    pool = _make_mock_pool(conn)
    pg_up = await _check_postgres(pool, 1.0)
    assert pg_up.status == "up"

    conn.execute.side_effect = RuntimeError("pg down")
    pg_down = await _check_postgres(pool, 1.0)
    assert pg_down.status == "down"

    redis_client = AsyncMock()
    redis_client.ping = AsyncMock(return_value=True)
    r_up = await _check_redis(redis_client, 1.0)
    assert r_up.status == "up"

    redis_client.ping.side_effect = RuntimeError("redis down")
    with patch("rag_eval_bench.api.main.asyncio.timeout"):
        r_down = await _check_redis(redis_client, 1.0)
    assert r_down.status == "down"
