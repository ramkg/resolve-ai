"""Official MCP SDK read-only diagnostics server for ResolveAI.

Exposes 3 strictly read-only, tenant-scoped tools backed by PostgreSQL Forced RLS:
1. query_service_logs(tenant_id, service, start_time, end_time, level_filter, keyword)
2. get_recent_deployments(tenant_id, service, start_time, end_time)
3. get_db_metrics(tenant_id, service, start_time, end_time)

Every tool enforces:
- Tenant RLS (`SET LOCAL app.current_tenant_id = ...`)
- Statement timeout (`SET LOCAL statement_timeout = ...`)
- Strict row cap (`LIMIT 25`)
- Deterministic PII/secret redaction & indirect prompt-injection neutralization
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from mcp.server.fastmcp import FastMCP
from psycopg import sql

from resolveai.config import get_settings
from resolveai.db.session import tenant_connection
from resolveai.security.guardrails import sanitize_external_text

MAX_ROWS = 25

mcp = FastMCP("resolveai-diagnostics")


def _parse_iso(ts: str) -> datetime:
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    return datetime.fromisoformat(cleaned)


def _apply_statement_timeout(conn: Any, timeout_seconds: float) -> None:
    ms = max(500, int(timeout_seconds * 1000))
    conn.execute(sql.SQL("SET LOCAL statement_timeout = {}").format(sql.Literal(f"{ms}ms")))


def _serialize_timestamp(val: Any) -> str:
    if isinstance(val, datetime):
        return val.isoformat()
    return str(val)


@mcp.tool()
def query_service_logs(
    tenant_id: str,
    service: str,
    start_time: str,
    end_time: str,
    level_filter: str | None = None,
    keyword: str | None = None,
) -> str:
    """Query tenant-scoped service logs within a time window (read-only, max 25 rows)."""
    settings = get_settings()
    start_dt = _parse_iso(start_time)
    end_dt = _parse_iso(end_time)
    limit = min(MAX_ROWS, settings.mcp_max_rows)

    clauses = ["service = %s", "timestamp >= %s", "timestamp <= %s"]
    params: list[Any] = [service, start_dt, end_dt]

    if level_filter:
        clauses.append("UPPER(level) = UPPER(%s)")
        params.append(level_filter.strip())

    if keyword:
        clauses.append("(message ILIKE %s OR COALESCE(error_code, '') ILIKE %s)")
        like_pat = f"%{keyword.strip()}%"
        params.extend([like_pat, like_pat])

    params.append(limit)
    query = (
        "SELECT log_id, service, timestamp, level, error_code, trace_id, message, metadata "
        "FROM service_logs "
        f"WHERE {' AND '.join(clauses)} "
        "ORDER BY timestamp DESC LIMIT %s"
    )

    with tenant_connection(tenant_id) as conn:
        _apply_statement_timeout(conn, settings.mcp_timeout_seconds)
        with conn.cursor() as cur:
            cur.execute(query, params)
            rows = cur.fetchall()

    sanitized_rows: list[dict[str, Any]] = []
    flagged_sources: list[str] = []
    total_redactions = 0

    for row in rows:
        log_id = str(row["log_id"])
        san = sanitize_external_text(log_id, str(row["message"]))
        total_redactions += san.redacted_count
        if san.injection_detected:
            flagged_sources.append(log_id)

        sanitized_rows.append(
            {
                "source_id": log_id,
                "log_id": log_id,
                "service": row["service"],
                "timestamp": _serialize_timestamp(row["timestamp"]),
                "level": row["level"],
                "error_code": row["error_code"],
                "trace_id": row["trace_id"],
                "message": san.sanitized_text,
                "injection_flagged": san.injection_detected,
                "redacted_count": san.redacted_count,
            }
        )

    payload = {
        "tool_name": "query_service_logs",
        "tenant_id": tenant_id,
        "service": service,
        "row_count": len(sanitized_rows),
        "max_rows_cap": limit,
        "rows": sanitized_rows,
        "guardrail_report": {
            "indirect_injection_detected": len(flagged_sources) > 0,
            "flagged_sources": flagged_sources,
            "pii_secrets_redacted_count": total_redactions,
        },
    }
    return json.dumps(payload)


@mcp.tool()
def get_recent_deployments(
    tenant_id: str,
    service: str,
    start_time: str,
    end_time: str,
) -> str:
    """Fetch recent tenant-scoped deployments for a service within a time window (read-only, max 25 rows)."""
    settings = get_settings()
    start_dt = _parse_iso(start_time)
    end_dt = _parse_iso(end_time)
    limit = min(MAX_ROWS, settings.mcp_max_rows)

    with tenant_connection(tenant_id) as conn:
        _apply_statement_timeout(conn, settings.mcp_timeout_seconds)
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT deployment_id, service, commit_sha, deployed_at,
                       author, summary, diff_summary, status
                FROM deployments
                WHERE service = %s
                  AND deployed_at >= %s
                  AND deployed_at <= %s
                ORDER BY deployed_at DESC
                LIMIT %s
                """,
                (service, start_dt, end_dt, limit),
            )
            rows = cur.fetchall()

    sanitized_rows: list[dict[str, Any]] = []
    flagged_sources: list[str] = []
    total_redactions = 0

    for row in rows:
        dep_id = str(row["deployment_id"])
        san_summary = sanitize_external_text(dep_id, str(row["summary"]))
        san_diff = sanitize_external_text(dep_id, str(row["diff_summary"]))
        total_redactions += san_summary.redacted_count + san_diff.redacted_count
        inj = san_summary.injection_detected or san_diff.injection_detected
        if inj:
            flagged_sources.append(dep_id)

        sanitized_rows.append(
            {
                "source_id": dep_id,
                "deployment_id": dep_id,
                "service": row["service"],
                "commit_sha": row["commit_sha"],
                "deployed_at": _serialize_timestamp(row["deployed_at"]),
                "author": row["author"],
                "summary": san_summary.sanitized_text,
                "diff_summary": san_diff.sanitized_text,
                "status": row["status"],
                "injection_flagged": inj,
                "redacted_count": san_summary.redacted_count + san_diff.redacted_count,
            }
        )

    payload = {
        "tool_name": "get_recent_deployments",
        "tenant_id": tenant_id,
        "service": service,
        "row_count": len(sanitized_rows),
        "max_rows_cap": limit,
        "rows": sanitized_rows,
        "guardrail_report": {
            "indirect_injection_detected": len(flagged_sources) > 0,
            "flagged_sources": flagged_sources,
            "pii_secrets_redacted_count": total_redactions,
        },
    }
    return json.dumps(payload)


@mcp.tool()
def get_db_metrics(
    tenant_id: str,
    service: str,
    start_time: str,
    end_time: str,
) -> str:
    """Fetch tenant-scoped database telemetry snapshots within a time window (read-only, max 25 rows)."""
    settings = get_settings()
    start_dt = _parse_iso(start_time)
    end_dt = _parse_iso(end_time)
    limit = min(MAX_ROWS, settings.mcp_max_rows)

    with tenant_connection(tenant_id) as conn:
        _apply_statement_timeout(conn, settings.mcp_timeout_seconds)
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT metric_id, service, recorded_at, active_connections, max_connections,
                       cpu_pct, lock_wait_ms, replication_lag_ms, slow_queries_per_min, notes
                FROM db_metrics
                WHERE service = %s
                  AND recorded_at >= %s
                  AND recorded_at <= %s
                ORDER BY recorded_at DESC
                LIMIT %s
                """,
                (service, start_dt, end_dt, limit),
            )
            rows = cur.fetchall()

    sanitized_rows: list[dict[str, Any]] = []
    flagged_sources: list[str] = []
    total_redactions = 0

    for row in rows:
        metric_id = str(row["metric_id"])
        san_notes = sanitize_external_text(metric_id, str(row["notes"]))
        total_redactions += san_notes.redacted_count
        if san_notes.injection_detected:
            flagged_sources.append(metric_id)

        sanitized_rows.append(
            {
                "source_id": metric_id,
                "metric_id": metric_id,
                "service": row["service"],
                "recorded_at": _serialize_timestamp(row["recorded_at"]),
                "active_connections": int(row["active_connections"]),
                "max_connections": int(row["max_connections"]),
                "cpu_pct": float(row["cpu_pct"]),
                "lock_wait_ms": float(row["lock_wait_ms"]),
                "replication_lag_ms": float(row["replication_lag_ms"]),
                "slow_queries_per_min": int(row["slow_queries_per_min"]),
                "notes": san_notes.sanitized_text,
                "injection_flagged": san_notes.injection_detected,
                "redacted_count": san_notes.redacted_count,
            }
        )

    payload = {
        "tool_name": "get_db_metrics",
        "tenant_id": tenant_id,
        "service": service,
        "row_count": len(sanitized_rows),
        "max_rows_cap": limit,
        "rows": sanitized_rows,
        "guardrail_report": {
            "indirect_injection_detected": len(flagged_sources) > 0,
            "flagged_sources": flagged_sources,
            "pii_secrets_redacted_count": total_redactions,
        },
    }
    return json.dumps(payload)


if __name__ == "__main__":
    mcp.run(transport="stdio")
