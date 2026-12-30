"""Unit tests for retrieval RRF fusion, embeddings, cache, metrics, runner, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from rag_eval_bench.cli import main as cli_main
from rag_eval_bench.db.repository import RetrievedChunkRow
from rag_eval_bench.evaluation import (
    EvalCase,
    EvalConfig,
    compare_ab_runs,
    compute_latency_percentiles,
    compute_mrr,
    compute_ndcg_at_k,
    compute_recall_at_k,
    evaluate_dataset,
    load_config,
    load_dataset,
    verify_citation_faithfulness,
)
from rag_eval_bench.retrieval import (
    DeterministicHashEmbeddingProvider,
    EmbeddingError,
    RedisCache,
    RetrievedChunk,
    compute_rrf_scores,
    embed_texts,
)


@pytest.mark.parametrize(
    ("retrieved", "gt", "k", "expected"),
    [
        ([], {"a"}, 5, 0.0),
        (["a", "b"], set(), 5, 0.0),
        (["a", "b"], {"a", "b"}, 0, 0.0),
        (["c", "d"], {"a", "b"}, 2, 0.0),
        (["a", "c", "b"], {"a", "b"}, 2, 0.5),
        (["a", "b", "c"], {"a", "b"}, 3, 1.0),
    ],
)
def test_compute_recall_at_k(
    retrieved: list[str],
    gt: set[str],
    k: int,
    expected: float,
) -> None:
    assert compute_recall_at_k(retrieved, gt, k) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("retrieved", "gt", "expected"),
    [
        ([], {"a"}, 0.0),
        (["a"], set(), 0.0),
        (["x", "y"], {"a"}, 0.0),
        (["a", "b"], {"a"}, 1.0),
        (["x", "a", "b"], {"a", "b"}, 0.5),
        (["x", "y", "z", "a"], {"a"}, 0.25),
    ],
)
def test_compute_mrr(retrieved: list[str], gt: set[str], expected: float) -> None:
    assert compute_mrr(retrieved, gt) == pytest.approx(expected)


def test_compute_ndcg_at_k() -> None:
    assert compute_ndcg_at_k([], {"a"}, 5) == 0.0
    assert compute_ndcg_at_k(["a"], {"a"}, 0) == 0.0
    assert compute_ndcg_at_k(["x", "y"], {"a"}, 2) == 0.0
    assert compute_ndcg_at_k(["a", "b"], {"a", "b"}, 2) == pytest.approx(1.0)
    partial = compute_ndcg_at_k(["x", "a"], {"a"}, 2)
    assert 0.0 < partial < 1.0


def test_verify_citation_faithfulness() -> None:
    assert verify_citation_faithfulness("INSUFFICIENT_CONTEXT", []) == 1.0
    assert verify_citation_faithfulness("", ["some context"]) == 0.0
    assert verify_citation_faithfulness("Answer [c1]", [], valid_chunk_ids={"c1"}) == 0.0
    assert (
        verify_citation_faithfulness(
            "Answer [hallucinated]", ["Answer"], valid_chunk_ids={"c1"}
        )
        == 0.0
    )
    score = verify_citation_faithfulness(
        "Vector search uses cosine similarity [c1].",
        ["Vector search uses cosine similarity in pgvector."],
        valid_chunk_ids={"c1"},
    )
    assert score == pytest.approx(1.0)


def test_compute_latency_percentiles() -> None:
    assert compute_latency_percentiles([]) == {"p50": 0.0, "p95": 0.0, "p99": 0.0}
    assert compute_latency_percentiles([12.345]) == {"p50": 12.35, "p95": 12.35, "p99": 12.35}
    pcts = compute_latency_percentiles([10.0, 20.0, 30.0, 40.0, 100.0])
    assert pcts["p50"] == 30.0
    assert pcts["p95"] >= pcts["p50"]
    assert pcts["p99"] >= pcts["p95"]


def test_compute_rrf_scores_fusion_and_edge_cases() -> None:
    vec = [
        RetrievedChunkRow(chunk_id="c1", document_id="d1", text="one", chunk_index=0, score=0.9),
        RetrievedChunkRow(chunk_id="c2", document_id="d1", text="two", chunk_index=1, score=0.8),
    ]
    kw = [
        RetrievedChunkRow(chunk_id="c2", document_id="d1", text="two", chunk_index=1, score=0.7),
        RetrievedChunkRow(chunk_id="c3", document_id="d1", text="three", chunk_index=2, score=0.6),
    ]
    fused = compute_rrf_scores(vec, kw, rrf_k=60, top_k=3)
    assert [c.chunk_id for c in fused] == ["c2", "c1", "c3"]
    assert fused[0].score == pytest.approx((1.0 / 62.0) + (1.0 / 61.0), rel=1e-5)
    assert compute_rrf_scores(vec, kw, rrf_k=60, top_k=0) == []

    with pytest.raises(ValueError):
        compute_rrf_scores(vec, kw, rrf_k=0, top_k=3)


async def test_embeddings_batching_and_retry() -> None:
    provider = DeterministicHashEmbeddingProvider(dim=32)
    vecs = await embed_texts(["hello world", "pgvector hybrid"], provider=provider, batch_size=1)
    assert len(vecs) == 2
    assert len(vecs[0]) == 32
    assert await embed_texts([], provider=provider) == []

    flaky = AsyncMock()
    flaky.embed_batch.side_effect = [RuntimeError("transient"), [[0.1, 0.2]]]
    retried = await embed_texts(["hi"], provider=flaky, max_retries=2, base_delay_s=0.0)
    assert retried == [[0.1, 0.2]]

    failing = AsyncMock()
    failing.embed_batch.side_effect = RuntimeError("down")
    with pytest.raises(EmbeddingError):
        await embed_texts(["hi"], provider=failing, max_retries=1, base_delay_s=0.0)


async def test_redis_cache_roundtrip_and_invalidation() -> None:
    store: dict[str, str] = {}
    mock_redis = AsyncMock()

    async def fake_get(key: str) -> str | None:
        return store.get(key)

    async def fake_set(key: str, value: str, ex: int | None = None) -> bool:
        store[key] = value
        return True

    async def fake_scan(
        cursor: int = 0, match: str = "*", count: int = 200
    ) -> tuple[int, list[str]]:
        return 0, list(store.keys())

    async def fake_delete(*keys: str) -> int:
        for k in keys:
            store.pop(k, None)
        return len(keys)

    mock_redis.get.side_effect = fake_get
    mock_redis.set.side_effect = fake_set
    mock_redis.scan.side_effect = fake_scan
    mock_redis.delete.side_effect = fake_delete

    cache = RedisCache(mock_redis, ttl_seconds=60)
    chunk = RetrievedChunk(chunk_id="c1", document_id="d1", text="hello", chunk_index=0, score=0.5)
    assert await cache.get_retrieval("q", 5, 60) is None
    await cache.set_retrieval("q", 5, 60, [chunk])
    hit = await cache.get_retrieval("q", 5, 60)
    assert hit is not None and hit[0].chunk_id == "c1"
    assert await cache.invalidate_all() == 1
    assert await cache.get_retrieval("q", 5, 60) is None


async def test_evaluate_dataset_ab_and_cli(tmp_path: Path) -> None:
    cases = [
        EvalCase(question="What is hybrid search?", ground_truth_ids=["c1"]),
    ]
    baseline_cfg = EvalConfig(name="vector", mode="vector", top_k=2, min_recall_at_k=0.5)
    candidate_cfg = EvalConfig(name="hybrid", mode="hybrid", top_k=2, min_recall_at_k=0.9)

    async def fake_retriever(question: str, cfg: EvalConfig) -> list[RetrievedChunk]:
        if cfg.mode == "vector":
            return [
                RetrievedChunk(
                    chunk_id="c2",
                    document_id="d1",
                    text="Unrelated text.",
                    chunk_index=1,
                    score=0.4,
                )
            ]
        return [
            RetrievedChunk(
                chunk_id="c1",
                document_id="d1",
                text="Hybrid search combines vector and keyword search.",
                chunk_index=0,
                score=0.9,
            )
        ]

    ab = await compare_ab_runs(cases, baseline_cfg, candidate_cfg, retriever=fake_retriever)
    assert ab.passed_gate is True
    assert ab.delta_recall_at_k == pytest.approx(1.0)

    failing_cfg = EvalConfig(name="strict_vector", mode="vector", top_k=2, min_recall_at_k=0.8)
    summary = await evaluate_dataset(cases, failing_cfg, retriever=fake_retriever)
    assert summary.passed_gate is False


def test_cli_run_and_exit_codes(tmp_path: Path) -> None:
    async def fake_retriever(question: str, cfg: EvalConfig) -> list[RetrievedChunk]:
        if cfg.mode == "vector":
            return [
                RetrievedChunk(
                    chunk_id="c2",
                    document_id="d1",
                    text="Unrelated text.",
                    chunk_index=1,
                    score=0.4,
                )
            ]
        return [
            RetrievedChunk(
                chunk_id="c1",
                document_id="d1",
                text="Hybrid search combines vector and keyword search.",
                chunk_index=0,
                score=0.9,
            )
        ]

    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(
        json.dumps([{"question": "What is hybrid search?", "ground_truth_ids": ["c1"]}]),
        encoding="utf-8",
    )
    cfg_path = tmp_path / "hybrid.yaml"
    cfg_path.write_text(
        "name: hybrid\nmode: hybrid\ntop_k: 2\nmin_recall_at_k: 0.9\n",
        encoding="utf-8",
    )
    fail_cfg_path = tmp_path / "fail.yaml"
    fail_cfg_path.write_text(
        "name: vec\nmode: vector\ntop_k: 2\nmin_recall_at_k: 0.8\n",
        encoding="utf-8",
    )
    out_path = tmp_path / "report.json"

    assert len(load_dataset(dataset_path)) == 1
    assert load_config(cfg_path).mode == "hybrid"

    exit_ok = cli_main(
        [
            "run",
            "--dataset",
            str(dataset_path),
            "--config",
            str(cfg_path),
            "--output-json",
            str(out_path),
        ],
        retriever=fake_retriever,
    )
    assert exit_ok == 0
    assert out_path.exists()

    exit_fail = cli_main(
        ["run", "--dataset", str(dataset_path), "--config", str(fail_cfg_path)],
        retriever=fake_retriever,
    )
    assert exit_fail == 1
