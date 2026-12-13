"""PostgreSQL connection pooling and Forced RLS tenant session management.

Every runtime database transaction connects as the non-superuser `resolveai_app`
role and executes `SET LOCAL app.current_tenant_id = '<tenant_id>'` before running
any SQL statement.
"""

from __future__ import annotations

import re
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import AsyncIterator, Iterator

import psycopg
from pgvector.psycopg import register_vector, register_vector_async
from psycopg import sql
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool, ConnectionPool

from resolveai.config import get_settings

TENANT_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{2,64}$")
MIGRATIONS_PATH = Path(__file__).resolve().parent / "migrations.sql"

_sync_pool: ConnectionPool | None = None
_async_pool: AsyncConnectionPool | None = None


def validate_tenant_id(tenant_id: str) -> str:
    if not TENANT_ID_PATTERN.match(tenant_id):
        raise ValueError(f"Invalid tenant_id format: {tenant_id!r}")
    return tenant_id


def run_migrations(admin_database_url: str | None = None) -> None:
    """Apply migrations.sql using the admin role (idempotent)."""
    settings = get_settings()
    dsn = admin_database_url or settings.admin_database_url
    ddl = MIGRATIONS_PATH.read_text(encoding="utf-8")
    with psycopg.connect(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(ddl)


def _configure_sync_conn(conn: psycopg.Connection) -> None:
    register_vector(conn)


async def _configure_async_conn(conn: psycopg.AsyncConnection) -> None:
    await register_vector_async(conn)


def get_sync_pool(database_url: str | None = None) -> ConnectionPool:
    global _sync_pool
    if _sync_pool is None:
        settings = get_settings()
        dsn = database_url or settings.database_url
        _sync_pool = ConnectionPool(
            conninfo=dsn,
            min_size=1,
            max_size=12,
            configure=_configure_sync_conn,
            kwargs={"row_factory": dict_row},
            open=True,
        )
    return _sync_pool


async def get_async_pool(database_url: str | None = None) -> AsyncConnectionPool:
    global _async_pool
    if _async_pool is None:
        settings = get_settings()
        dsn = database_url or settings.database_url
        _async_pool = AsyncConnectionPool(
            conninfo=dsn,
            min_size=1,
            max_size=12,
            configure=_configure_async_conn,
            kwargs={"row_factory": dict_row},
            open=False,
        )
        await _async_pool.open()
    return _async_pool


def close_sync_pool() -> None:
    global _sync_pool
    if _sync_pool is not None:
        _sync_pool.close()
        _sync_pool = None


async def close_async_pool() -> None:
    global _async_pool
    if _async_pool is not None:
        await _async_pool.close()
        _async_pool = None


@contextmanager
def tenant_connection(
    tenant_id: str,
    *,
    database_url: str | None = None,
) -> Iterator[psycopg.Connection]:
    """Yield a transaction-scoped connection bound to `tenant_id` via SET LOCAL."""
    safe_tenant = validate_tenant_id(tenant_id)
    pool = get_sync_pool(database_url)
    with pool.connection() as conn:
        with conn.transaction():
            conn.execute(
                sql.SQL("SET LOCAL app.current_tenant_id = {}").format(
                    sql.Literal(safe_tenant)
                )
            )
            yield conn


@asynccontextmanager
async def async_tenant_connection(
    tenant_id: str,
    *,
    database_url: str | None = None,
) -> AsyncIterator[psycopg.AsyncConnection]:
    """Async context manager yielding a transaction bound to `tenant_id` via SET LOCAL."""
    safe_tenant = validate_tenant_id(tenant_id)
    pool = await get_async_pool(database_url)
    async with pool.connection() as conn:
        async with conn.transaction():
            await conn.execute(
                sql.SQL("SET LOCAL app.current_tenant_id = {}").format(
                    sql.Literal(safe_tenant)
                )
            )
            yield conn


@contextmanager
def unscoped_app_connection(
    database_url: str | None = None,
) -> Iterator[psycopg.Connection]:
    """Open an app-role connection WITHOUT setting app.current_tenant_id (for RLS negative tests)."""
    pool = get_sync_pool(database_url)
    with pool.connection() as conn:
        with conn.transaction():
            yield conn
