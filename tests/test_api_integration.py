"""Deterministic FastAPI integration tests with mocked DB, Redis, and LLM."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from rag_eval_bench.api.main import ComponentHealth, create_app
from rag_eval_bench.core.config import Settings
from rag_eval_bench.db.repository import RetrievedChunkRow
from rag_eval_bench.retrieval import RetrievedChunk


@pytest.fixture()
def client() -> Iterator[TestClient]:
    app = create_app()
    fake_pool = MagicMock()
    fake_redis = AsyncMock()
    app.state.settings = Settings(max_upload_bytes=1024, cache_ttl_seconds=60)
    app.state.db_pool = fake_pool
    app.state.redis_client = fake_redis
    app.state.cache = None

    with (
        patch("rag_eval_bench.api.main.open_db_pool", new=AsyncMock(return_value=True)),
        patch("rag_eval_bench.api.main.close_db_pool", new=AsyncMock()),
    ):
        yield TestClient(app)


def test_health_endpoint_healthy_and_unhealthy(client: TestClient) -> None:
    with (
        patch(
            "rag_eval_bench.api.main._check_postgres",
            new=AsyncMock(return_value=ComponentHealth(status="up", latency_ms=1.2)),
        ),
        patch(
            "rag_eval_bench.api.main._check_redis",
            new=AsyncMock(return_value=ComponentHealth(status="up", latency_ms=0.5)),
        ),
    ):
        resp = client.get("/api/v1/health", headers={"X-Request-ID": "req-123"})
    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "req-123"
    assert resp.json()["status"] == "healthy"

    with (
        patch(
            "rag_eval_bench.api.main._check_postgres",
            new=AsyncMock(
                return_value=ComponentHealth(status="down", latency_ms=2.0, error="refused")
            ),
        ),
        patch(
            "rag_eval_bench.api.main._check_redis",
            new=AsyncMock(return_value=ComponentHealth(status="up", latency_ms=0.4)),
        ),
    ):
        unhealthy = client.get("/api/v1/health")
    assert unhealthy.status_code == 503
    assert unhealthy.json()["status"] == "unhealthy"


def test_ingest_flow_idempotent_and_validation_errors(client: TestClient) -> None:
    doc_id = uuid.uuid4()
    client.app.state.cache = AsyncMock()  # type: ignore[attr-defined]

    with (
        patch(
            "rag_eval_bench.api.routes_ingest.get_document_by_hash",
            new=AsyncMock(side_effect=[None, (doc_id, 1)]),
        ),
        patch(
            "rag_eval_bench.api.routes_ingest.ingest_document_transactional",
            new=AsyncMock(return_value=(doc_id, 1, False)),
        ),
    ):
        first = client.post(
            "/api/v1/documents/ingest",
            files={"file": ("guide.md", b"PostgreSQL pgvector supports HNSW.", "text/markdown")},
            data={"metadata": '{"source": "docs"}'},
        )
        second = client.post(
            "/api/v1/documents/ingest",
            files={"file": ("guide.md", b"PostgreSQL pgvector supports HNSW.", "text/markdown")},
        )

    assert first.status_code == 200
    assert first.json()["deduplicated"] is False
    assert first.json()["document_id"] == str(doc_id)
    assert second.status_code == 200
    assert second.json()["deduplicated"] is True
    assert second.json()["document_id"] == str(doc_id)

    # Edge cases: 422 invalid metadata, 415 unsupported type, 400 empty file, 413 oversized
    bad_meta = client.post(
        "/api/v1/documents/ingest",
        files={"file": ("a.txt", b"hello", "text/plain")},
        data={"metadata": "not-json"},
    )
    assert bad_meta.status_code == 422

    unsupported = client.post(
        "/api/v1/documents/ingest",
        files={"file": ("a.exe", b"hello", "application/octet-stream")},
    )
    assert unsupported.status_code == 415

    empty = client.post(
        "/api/v1/documents/ingest",
        files={"file": ("a.txt", b"", "text/plain")},
    )
    assert empty.status_code == 400

    oversized = client.post(
        "/api/v1/documents/ingest",
        files={"file": ("big.txt", b"x" * 2048, "text/plain")},
    )
    assert oversized.status_code == 413


@pytest.mark.parametrize(
    "question",
    [
        "How does pgvector index vectors?",
        "'; DROP TABLE chunks; -- pgvector",
    ],
)
def test_query_endpoint_grounded_and_sqli_safe(client: TestClient, question: str) -> None:
    chunk = RetrievedChunk(
        chunk_id="chunk-1",
        document_id="doc-1",
        text="pgvector uses HNSW indexes for fast approximate cosine similarity search.",
        chunk_index=0,
        score=0.032,
    )
    with patch(
        "rag_eval_bench.api.routes_query.hybrid_search_with_cache",
        new=AsyncMock(return_value=([chunk], False)),
    ):
        resp = client.post("/api/v1/query", json={"question": question, "top_k": 3})

    assert resp.status_code == 200
    body = resp.json()
    assert "chunk-1" in body["cited_chunk_ids"]
    assert body["cache_hit"] is False
    assert body["total_ms"] >= 0.0


def test_query_endpoint_insufficient_context_and_422(client: TestClient) -> None:
    with patch(
        "rag_eval_bench.api.routes_query.hybrid_search_with_cache",
        new=AsyncMock(return_value=([], True)),
    ):
        resp = client.post("/api/v1/query", json={"question": "Unrelated question?"})

    assert resp.status_code == 200
    assert resp.json()["answer"] == "INSUFFICIENT_CONTEXT"
    assert resp.json()["cache_hit"] is True

    invalid = client.post("/api/v1/query", json={"question": ""})
    assert invalid.status_code == 422


def test_evaluate_endpoint_single_and_ab(client: TestClient) -> None:
    vec_row = RetrievedChunkRow(
        chunk_id="c1",
        document_id="d1",
        text="Hybrid retrieval combines dense vector search and BM25.",
        chunk_index=0,
        score=0.88,
    )
    with (
        patch(
            "rag_eval_bench.evaluation.runner.vector_search",
            new=AsyncMock(return_value=[vec_row]),
        ),
        patch(
            "rag_eval_bench.retrieval.hybrid.vector_search",
            new=AsyncMock(return_value=[vec_row]),
        ),
        patch(
            "rag_eval_bench.retrieval.hybrid.keyword_search",
            new=AsyncMock(return_value=[vec_row]),
        ),
    ):
        resp = client.post(
            "/api/v1/evaluate",
            json={
                "dataset": [{"question": "What is hybrid retrieval?", "ground_truth_ids": ["c1"]}],
                "config": {"name": "hybrid", "mode": "hybrid", "top_k": 3, "min_recall_at_k": 0.5},
                "baseline_config": {"name": "vector", "mode": "vector", "top_k": 3},
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["summary"]["passed_gate"] is True
    assert data["ab_comparison"]["passed_gate"] is True


def test_ui_workbench_and_docs_routes(client: TestClient) -> None:
    ui_resp = client.get("/ui")
    assert ui_resp.status_code == 200
    assert "text/html" in ui_resp.headers["content-type"]
    assert "rag-eval-bench" in ui_resp.text

    css_resp = client.get("/ui/static/styles.css")
    assert css_resp.status_code == 200

    js_resp = client.get("/ui/static/app.js")
    assert js_resp.status_code == 200

    docs_resp = client.get("/docs")
    assert docs_resp.status_code == 200

    root_resp = client.get("/", follow_redirects=False)
    assert root_resp.status_code in (302, 307)
    assert root_resp.headers["location"] == "/ui"
