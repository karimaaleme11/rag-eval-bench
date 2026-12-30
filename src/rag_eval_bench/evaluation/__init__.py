"""Automated evaluation metrics, benchmark runner, and A/B regression gate exports."""

from rag_eval_bench.evaluation.metrics import (
    compute_latency_percentiles,
    compute_mrr,
    compute_ndcg_at_k,
    compute_recall_at_k,
    verify_citation_faithfulness,
)
from rag_eval_bench.evaluation.runner import (
    ABComparisonResult,
    EvalCase,
    EvalConfig,
    EvalSummary,
    compare_ab_runs,
    evaluate_dataset,
    load_config,
    load_dataset,
)

__all__ = [
    "ABComparisonResult",
    "EvalCase",
    "EvalConfig",
    "EvalSummary",
    "compare_ab_runs",
    "compute_latency_percentiles",
    "compute_mrr",
    "compute_ndcg_at_k",
    "compute_recall_at_k",
    "evaluate_dataset",
    "load_config",
    "load_dataset",
    "verify_citation_faithfulness",
]
