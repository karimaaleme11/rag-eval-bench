"""Automated RAG evaluation runner and A/B regression gate."""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, Field

from rag_eval_bench.core.config import Settings
from rag_eval_bench.db.repository import (
    EvalResultInput,
    keyword_search,
    save_eval_run,
    vector_search,
)
from rag_eval_bench.evaluation.metrics import (
    compute_latency_percentiles,
    compute_mrr,
    compute_ndcg_at_k,
    compute_recall_at_k,
    verify_citation_faithfulness,
)
from rag_eval_bench.retrieval.cache import RetrievedChunk
from rag_eval_bench.retrieval.embeddings import EmbeddingProvider, embed_texts
from rag_eval_bench.retrieval.generator import generate_grounded_answer
from rag_eval_bench.retrieval.hybrid import hybrid_search


class EvalCase(BaseModel):
    """Single golden benchmark question and its ground-truth chunk IDs."""

    question: str = Field(..., min_length=1)
    ground_truth_ids: list[str] = Field(default_factory=list)
    expected_answer: str | None = None


class EvalConfig(BaseModel):
    """Evaluation run configuration and regression quality thresholds."""

    name: str = "hybrid"
    mode: Literal["hybrid", "vector", "keyword"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1, le=200)
    min_recall_at_k: float = Field(default=0.0, ge=0.0, le=1.0)
    min_mrr: float = Field(default=0.0, ge=0.0, le=1.0)
    min_faithfulness: float = Field(default=0.0, ge=0.0, le=1.0)
    max_p95_ms: float | None = Field(default=None, gt=0.0)


class EvalSummary(BaseModel):
    """Aggregated evaluation metrics and CI quality gate verdict."""

    config_name: str
    mode: Literal["hybrid", "vector", "keyword"]
    total_cases: int
    mean_recall_at_k: float
    mean_mrr: float
    mean_ndcg_at_k: float
    mean_faithfulness: float
    latency_percentiles: dict[str, float]
    passed_gate: bool
    failures: list[str] = Field(default_factory=list)
    run_id: str | None = None


class ABComparisonResult(BaseModel):
    """Side-by-side comparison between a baseline and candidate evaluation run."""

    baseline: EvalSummary
    candidate: EvalSummary
    delta_recall_at_k: float
    delta_mrr: float
    delta_ndcg_at_k: float
    delta_faithfulness: float
    delta_p95_ms: float
    passed_gate: bool
    failures: list[str] = Field(default_factory=list)


RetrieverFn = Callable[[str, EvalConfig], Awaitable[list[RetrievedChunk]]]


def load_dataset(path: Path) -> list[EvalCase]:
    """Load golden Q&A evaluation cases from a JSON file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "cases" in raw:
        raw = raw["cases"]
    if not isinstance(raw, list):
        raise ValueError("Dataset JSON must be a list of cases or {'cases': [...]}")
    return [EvalCase.model_validate(item) for item in raw]


def load_config(path: Path) -> EvalConfig:
    """Load evaluation configuration from a YAML or JSON file."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Eval config file must deserialize to a mapping")
    return EvalConfig.model_validate(data)


async def _default_retrieve(
    question: str,
    config: EvalConfig,
    *,
    db_pool: AsyncConnectionPool[Any],
    embedding_provider: EmbeddingProvider | None = None,
) -> list[RetrievedChunk]:
    if config.mode == "hybrid":
        return await hybrid_search(
            question,
            top_k=config.top_k,
            rrf_k=config.rrf_k,
            db_pool=db_pool,
            embedding_provider=embedding_provider,
        )

    if config.mode == "vector":
        vectors = await embed_texts([question], provider=embedding_provider)
        rows = await vector_search(db_pool, vectors[0], top_k=config.top_k)
        return [
            RetrievedChunk(
                chunk_id=r.chunk_id,
                document_id=r.document_id,
                text=r.text,
                chunk_index=r.chunk_index,
                score=r.score,
                vector_score=r.score,
                metadata=r.metadata,
            )
            for r in rows
        ]

    rows = await keyword_search(db_pool, question, top_k=config.top_k)
    return [
        RetrievedChunk(
            chunk_id=r.chunk_id,
            document_id=r.document_id,
            text=r.text,
            chunk_index=r.chunk_index,
            score=r.score,
            keyword_score=r.score,
            metadata=r.metadata,
        )
        for r in rows
    ]


def _evaluate_gate(
    config: EvalConfig,
    mean_recall: float,
    mean_mrr: float,
    mean_faithfulness: float,
    percentiles: dict[str, float],
) -> list[str]:
    failures: list[str] = []
    if mean_recall < config.min_recall_at_k:
        failures.append(
            f"mean_recall_at_k {mean_recall:.4f} < min_recall_at_k {config.min_recall_at_k:.4f}"
        )
    if mean_mrr < config.min_mrr:
        failures.append(f"mean_mrr {mean_mrr:.4f} < min_mrr {config.min_mrr:.4f}")
    if mean_faithfulness < config.min_faithfulness:
        failures.append(
            f"mean_faithfulness {mean_faithfulness:.4f} < "
            f"min_faithfulness {config.min_faithfulness:.4f}"
        )
    if config.max_p95_ms is not None and percentiles["p95"] > config.max_p95_ms:
        failures.append(f"p95 latency {percentiles['p95']:.2f}ms > max_p95_ms {config.max_p95_ms}")
    return failures


async def evaluate_dataset(
    cases: Sequence[EvalCase],
    config: EvalConfig,
    *,
    db_pool: AsyncConnectionPool[Any] | None = None,
    retriever: RetrieverFn | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    settings: Settings | None = None,
    persist: bool = False,
) -> EvalSummary:
    """Run retrieval + grounded Q&A across an evaluation dataset and check quality gates."""
    if retriever is None and db_pool is None:
        raise ValueError("Either retriever or db_pool must be provided")

    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    faithfulness_scores: list[float] = []
    latencies: list[float] = []
    persisted_results: list[EvalResultInput] = []

    for case in cases:
        start = time.perf_counter()
        if retriever is not None:
            chunks = await retriever(case.question, config)
        else:
            assert db_pool is not None
            chunks = await _default_retrieve(
                case.question,
                config,
                db_pool=db_pool,
                embedding_provider=embedding_provider,
            )
        retrieval_ms = round((time.perf_counter() - start) * 1000.0, 2)

        response = await generate_grounded_answer(
            case.question,
            chunks,
            retrieval_ms=retrieval_ms,
            settings=settings,
        )

        retrieved_ids = [chunk.chunk_id for chunk in chunks]
        gt_set = set(case.ground_truth_ids)
        recall = compute_recall_at_k(retrieved_ids, gt_set, config.top_k)
        mrr = compute_mrr(retrieved_ids, gt_set)
        ndcg = compute_ndcg_at_k(retrieved_ids, gt_set, config.top_k)

        chunk_text_map = {chunk.chunk_id: chunk.text for chunk in chunks}
        cited_texts = [
            chunk_text_map[cid] for cid in response.cited_chunk_ids if cid in chunk_text_map
        ]
        faithfulness = verify_citation_faithfulness(
            response.answer,
            cited_texts,
            valid_chunk_ids=set(retrieved_ids),
        )

        recalls.append(recall)
        mrrs.append(mrr)
        ndcgs.append(ndcg)
        faithfulness_scores.append(faithfulness)
        latencies.append(response.total_ms)

        persisted_results.append(
            EvalResultInput(
                question=case.question,
                retrieved_chunk_ids=retrieved_ids,
                cited_chunk_ids=response.cited_chunk_ids,
                answer=response.answer,
                metrics={
                    "recall_at_k": recall,
                    "mrr": mrr,
                    "ndcg_at_k": ndcg,
                    "faithfulness": faithfulness,
                },
                latency_ms=response.total_ms,
            )
        )

    total = len(cases)
    mean_recall = round(sum(recalls) / total, 6) if total else 0.0
    mean_mrr = round(sum(mrrs) / total, 6) if total else 0.0
    mean_ndcg = round(sum(ndcgs) / total, 6) if total else 0.0
    mean_faithfulness = round(sum(faithfulness_scores) / total, 6) if total else 0.0
    percentiles = compute_latency_percentiles(latencies)
    failures = _evaluate_gate(config, mean_recall, mean_mrr, mean_faithfulness, percentiles)

    run_id: str | None = None
    if persist and db_pool is not None:
        saved_id = await save_eval_run(
            db_pool,
            config_name=config.name,
            config=config.model_dump(),
            metrics={
                "mean_recall_at_k": mean_recall,
                "mean_mrr": mean_mrr,
                "mean_ndcg_at_k": mean_ndcg,
                "mean_faithfulness": mean_faithfulness,
                "latency_percentiles": percentiles,
            },
            results=persisted_results,
        )
        run_id = str(saved_id)

    return EvalSummary(
        config_name=config.name,
        mode=config.mode,
        total_cases=total,
        mean_recall_at_k=mean_recall,
        mean_mrr=mean_mrr,
        mean_ndcg_at_k=mean_ndcg,
        mean_faithfulness=mean_faithfulness,
        latency_percentiles=percentiles,
        passed_gate=len(failures) == 0,
        failures=failures,
        run_id=run_id,
    )


async def compare_ab_runs(
    cases: Sequence[EvalCase],
    baseline_config: EvalConfig,
    candidate_config: EvalConfig,
    *,
    db_pool: AsyncConnectionPool[Any] | None = None,
    retriever: RetrieverFn | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    settings: Settings | None = None,
    max_regression: float = 0.0,
) -> ABComparisonResult:
    """Compare baseline vs. candidate configs and fail if candidate regresses."""
    baseline = await evaluate_dataset(
        cases,
        baseline_config,
        db_pool=db_pool,
        retriever=retriever,
        embedding_provider=embedding_provider,
        settings=settings,
    )
    candidate = await evaluate_dataset(
        cases,
        candidate_config,
        db_pool=db_pool,
        retriever=retriever,
        embedding_provider=embedding_provider,
        settings=settings,
    )

    delta_recall = round(candidate.mean_recall_at_k - baseline.mean_recall_at_k, 6)
    delta_mrr = round(candidate.mean_mrr - baseline.mean_mrr, 6)
    delta_ndcg = round(candidate.mean_ndcg_at_k - baseline.mean_ndcg_at_k, 6)
    delta_faithfulness = round(candidate.mean_faithfulness - baseline.mean_faithfulness, 6)
    delta_p95 = round(
        candidate.latency_percentiles["p95"] - baseline.latency_percentiles["p95"], 2
    )

    failures = list(candidate.failures)
    if delta_recall < -max_regression:
        failures.append(
            f"Recall regression: candidate {candidate.mean_recall_at_k:.4f} vs "
            f"baseline {baseline.mean_recall_at_k:.4f} (delta {delta_recall:.4f})"
        )
    if delta_mrr < -max_regression:
        failures.append(
            f"MRR regression: candidate {candidate.mean_mrr:.4f} vs "
            f"baseline {baseline.mean_mrr:.4f} (delta {delta_mrr:.4f})"
        )

    return ABComparisonResult(
        baseline=baseline,
        candidate=candidate,
        delta_recall_at_k=delta_recall,
        delta_mrr=delta_mrr,
        delta_ndcg_at_k=delta_ndcg,
        delta_faithfulness=delta_faithfulness,
        delta_p95_ms=delta_p95,
        passed_gate=len(failures) == 0,
        failures=failures,
    )
