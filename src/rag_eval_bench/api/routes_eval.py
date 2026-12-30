"""Evaluation and A/B regression benchmarking API endpoint."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from psycopg import OperationalError
from psycopg_pool import AsyncConnectionPool, PoolTimeout
from pydantic import BaseModel, Field

from rag_eval_bench.core.config import Settings, get_settings
from rag_eval_bench.evaluation.runner import (
    ABComparisonResult,
    EvalCase,
    EvalConfig,
    EvalSummary,
    compare_ab_runs,
    evaluate_dataset,
)
from rag_eval_bench.retrieval.embeddings import get_embedding_provider

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["evaluation"])


class EvaluateRequest(BaseModel):
    """Request payload for running an evaluation or A/B regression comparison."""

    dataset: list[EvalCase] = Field(..., min_length=1)
    config: EvalConfig = Field(default_factory=EvalConfig)
    baseline_config: EvalConfig | None = None
    max_regression: float = Field(default=0.0, ge=0.0, le=1.0)
    persist: bool = False


class EvaluateResponse(BaseModel):
    """Evaluation summary and optional A/B comparison result."""

    summary: EvalSummary
    ab_comparison: ABComparisonResult | None = None


@router.post("/evaluate", response_model=EvaluateResponse)
async def run_evaluation(request: Request, body: EvaluateRequest) -> EvaluateResponse:
    """Execute evaluation (or A/B comparison) over golden Q&A cases."""
    db_pool: AsyncConnectionPool[Any] | None = getattr(request.app.state, "db_pool", None)
    if db_pool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connection pool is not initialized",
        )

    app_settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    provider = get_embedding_provider(app_settings)

    try:
        if body.baseline_config is not None:
            ab = await compare_ab_runs(
                body.dataset,
                body.baseline_config,
                body.config,
                db_pool=db_pool,
                embedding_provider=provider,
                settings=app_settings,
                max_regression=body.max_regression,
            )
            return EvaluateResponse(summary=ab.candidate, ab_comparison=ab)

        summary = await evaluate_dataset(
            body.dataset,
            body.config,
            db_pool=db_pool,
            embedding_provider=provider,
            settings=app_settings,
            persist=body.persist,
        )
        return EvaluateResponse(summary=summary)
    except (OperationalError, PoolTimeout) as exc:
        logger.error(
            "Database unavailable during evaluation",
            extra={"error": str(exc) or type(exc).__name__},
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PostgreSQL database is unavailable",
        ) from exc
