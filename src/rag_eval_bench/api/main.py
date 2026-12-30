"""FastAPI application factory, lifecycle management, and health endpoints."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel
from redis.asyncio import Redis

from rag_eval_bench.api.routes_eval import router as eval_router
from rag_eval_bench.api.routes_ingest import router as ingest_router
from rag_eval_bench.api.routes_query import router as query_router
from rag_eval_bench.api.routes_ui import STATIC_DIR
from rag_eval_bench.api.routes_ui import router as ui_router
from rag_eval_bench.core.config import Settings, get_settings
from rag_eval_bench.core.logging import configure_logging, request_id_ctx
from rag_eval_bench.db.pool import close_db_pool, create_db_pool, open_db_pool
from rag_eval_bench.retrieval.cache import RedisCache

logger = logging.getLogger(__name__)


class ComponentHealth(BaseModel):
    """Health status and latency for a single backing service."""

    status: Literal["up", "down"]
    latency_ms: float | None = None
    error: str | None = None


class HealthResponse(BaseModel):
    """Aggregated service readiness and dependency health payload."""

    status: Literal["healthy", "unhealthy"]
    version: str
    environment: str
    components: dict[str, ComponentHealth]


async def _check_postgres(pool: AsyncConnectionPool[Any], timeout_s: float) -> ComponentHealth:
    """Probe PostgreSQL connectivity and measure query latency."""
    start = time.perf_counter()
    try:
        async with asyncio.timeout(timeout_s):
            async with pool.connection() as conn:
                await conn.execute("SELECT 1")
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return ComponentHealth(status="up", latency_ms=elapsed_ms)
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return ComponentHealth(
            status="down",
            latency_ms=elapsed_ms,
            error=str(exc) or type(exc).__name__,
        )


async def _check_redis(client: Redis, timeout_s: float) -> ComponentHealth:
    """Probe Redis connectivity with PING and measure latency."""
    start = time.perf_counter()
    try:
        async with asyncio.timeout(timeout_s):
            await client.ping()
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return ComponentHealth(status="up", latency_ms=elapsed_ms)
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return ComponentHealth(
            status="down",
            latency_ms=elapsed_ms,
            error=str(exc) or type(exc).__name__,
        )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize and tear down database and Redis clients."""
    settings = get_settings()
    configure_logging(settings.log_level)

    db_pool = create_db_pool(str(settings.database_url), min_size=1, max_size=10)
    await open_db_pool(db_pool, init_tables=True)

    redis_client: Redis = Redis.from_url(
        str(settings.redis_url),
        decode_responses=True,
    )
    cache = RedisCache(redis_client, ttl_seconds=settings.cache_ttl_seconds)

    app.state.settings = settings
    app.state.db_pool = db_pool
    app.state.redis_client = redis_client
    app.state.cache = cache

    logger.info("Application startup complete", extra={"environment": settings.environment})
    try:
        yield
    finally:
        await redis_client.aclose()
        await close_db_pool(db_pool)
        logger.info("Application shutdown complete")


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    settings = get_settings()
    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
    )
    application.include_router(ingest_router)
    application.include_router(query_router)
    application.include_router(eval_router)
    application.include_router(ui_router)
    application.mount("/ui/static", StaticFiles(directory=STATIC_DIR), name="ui-static")

    @application.middleware("http")
    async def request_id_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        token = request_id_ctx.set(request_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            request_id_ctx.reset(token)

        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "HTTP request completed",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

    @application.get("/api/v1/health", response_model=HealthResponse, tags=["health"])
    async def health_check(request: Request) -> Response:
        app_settings: Settings = request.app.state.settings
        db_pool: AsyncConnectionPool[Any] = request.app.state.db_pool
        redis_client: Redis = request.app.state.redis_client

        pg_health, redis_health = await asyncio.gather(
            _check_postgres(db_pool, app_settings.health_check_timeout_s),
            _check_redis(redis_client, app_settings.health_check_timeout_s),
        )

        components = {
            "postgres": pg_health,
            "redis": redis_health,
        }
        all_up = all(c.status == "up" for c in components.values())
        payload = HealthResponse(
            status="healthy" if all_up else "unhealthy",
            version=app_settings.app_version,
            environment=app_settings.environment,
            components=components,
        )

        status_code = 200 if all_up else 503
        return JSONResponse(status_code=status_code, content=payload.model_dump())

    return application


app = create_app()
