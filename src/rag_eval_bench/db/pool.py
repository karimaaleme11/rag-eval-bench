"""Async PostgreSQL connection pool lifecycle and schema initialization."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from psycopg_pool import AsyncConnectionPool

logger = logging.getLogger(__name__)

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def create_db_pool(
    database_url: str,
    *,
    min_size: int = 1,
    max_size: int = 10,
) -> AsyncConnectionPool[Any]:
    """Create an unopened AsyncConnectionPool for PostgreSQL."""
    return AsyncConnectionPool(
        conninfo=database_url,
        min_size=min_size,
        max_size=max_size,
        open=False,
    )


async def open_db_pool(pool: AsyncConnectionPool[Any], *, init_tables: bool = True) -> bool:
    """Open the pool without crashing startup if Postgres is temporarily unreachable.

    Returns:
        True if the database was reachable and schema initialization succeeded, else False.
    """
    await pool.open(wait=False)
    if not init_tables:
        return True

    try:
        await init_schema(pool)
        return True
    except Exception as exc:
        logger.warning(
            "PostgreSQL unreachable during startup; continuing in degraded mode",
            extra={"error": str(exc) or type(exc).__name__},
        )
        return False


async def close_db_pool(pool: AsyncConnectionPool[Any]) -> None:
    """Gracefully close the PostgreSQL connection pool."""
    await pool.close()


async def init_schema(pool: AsyncConnectionPool[Any]) -> None:
    """Execute schema.sql idempotently against the database."""
    sql = _SCHEMA_PATH.read_text(encoding="utf-8")
    async with pool.connection() as conn:
        await conn.execute(sql)
