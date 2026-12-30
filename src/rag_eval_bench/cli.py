"""Command-line entrypoint for rag-eval-bench."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from rag_eval_bench.core.config import get_settings
from rag_eval_bench.db.pool import close_db_pool, create_db_pool, open_db_pool
from rag_eval_bench.evaluation.runner import (
    ABComparisonResult,
    EvalSummary,
    RetrieverFn,
    compare_ab_runs,
    evaluate_dataset,
    load_config,
    load_dataset,
)
from rag_eval_bench.retrieval.embeddings import get_embedding_provider


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="rag-eval-bench",
        description="Automated RAG Regression Testing, Hybrid Retrieval & Benchmarking Engine",
    )
    parser.add_argument(
        "--version",
        action="version",
        version="rag-eval-bench 0.1.0",
    )

    subparsers = parser.add_subparsers(dest="command")
    run_parser = subparsers.add_parser(
        "run",
        help="Run RAG evaluation against a golden dataset and enforce quality gates",
    )
    run_parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
        help="Path to golden Q&A dataset JSON file",
    )
    run_parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Path to evaluation YAML/JSON configuration file",
    )
    run_parser.add_argument(
        "--baseline-config",
        type=Path,
        default=None,
        help="Optional baseline YAML/JSON config for A/B regression comparison",
    )
    run_parser.add_argument(
        "--max-regression",
        type=float,
        default=0.0,
        help="Maximum allowed metric drop vs baseline before failing CI gate",
    )
    run_parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write full evaluation JSON report",
    )
    return parser


async def _execute_run(
    args: argparse.Namespace,
    *,
    retriever: RetrieverFn | None = None,
) -> EvalSummary | ABComparisonResult:
    cases = load_dataset(args.dataset)
    config = load_config(args.config)
    settings = get_settings()

    if retriever is not None:
        if args.baseline_config is not None:
            baseline = load_config(args.baseline_config)
            return await compare_ab_runs(
                cases,
                baseline,
                config,
                retriever=retriever,
                settings=settings,
                max_regression=args.max_regression,
            )
        return await evaluate_dataset(
            cases,
            config,
            retriever=retriever,
            settings=settings,
        )

    db_pool = create_db_pool(str(settings.database_url), min_size=1, max_size=5)
    await open_db_pool(db_pool, init_tables=False)
    provider = get_embedding_provider(settings)
    try:
        if args.baseline_config is not None:
            baseline = load_config(args.baseline_config)
            return await compare_ab_runs(
                cases,
                baseline,
                config,
                db_pool=db_pool,
                embedding_provider=provider,
                settings=settings,
                max_regression=args.max_regression,
            )
        return await evaluate_dataset(
            cases,
            config,
            db_pool=db_pool,
            embedding_provider=provider,
            settings=settings,
        )
    finally:
        await close_db_pool(db_pool)


def main(
    argv: Sequence[str] | None = None,
    *,
    retriever: RetrieverFn | None = None,
) -> int:
    """Run the rag-eval-bench CLI and return a POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command != "run":
        parser.print_help()
        return 0

    result = asyncio.run(_execute_run(args, retriever=retriever))
    payload = result.model_dump()
    if args.output_json is not None:
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(payload, indent=2))
    if not result.passed_gate:
        print(f"Quality gate FAILED: {result.failures}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
