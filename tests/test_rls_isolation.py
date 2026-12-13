"""Gate 1 Verification: Forced Row-Level Security (RLS) tenant isolation tests.

Proves:
1. Runtime role `resolveai_app` is non-superuser and does NOT have BYPASSRLS.
2. Every tenant table has ENABLE ROW LEVEL SECURITY and FORCE ROW LEVEL SECURITY.
3. Queries scoped to `tenant_payments` see ONLY `tenant_payments` rows (0 leaked logistics rows).
4. Queries scoped to `tenant_logistics` see ONLY `tenant_logistics` rows (0 leaked payments rows).
5. Unscoped queries without `SET LOCAL app.current_tenant_id` return ZERO rows across every table.
6. Cross-tenant INSERT attempts under RLS fail with Postgres InsufficientPrivilege error.
7. Seed corpus has 24 total docs (12 per tenant) and all 8 injection trap sources present.
"""

from __future__ import annotations

import psycopg
import pytest

from resolveai.db.session import tenant_connection, unscoped_app_connection
from seed_data.generate_seed import INJECTION_TRAP_SOURCES

TENANT_TABLES = [
    "documents",
    "document_chunks",
    "service_logs",
    "deployments",
    "db_metrics",
    "investigations",
]


def test_app_role_is_non_superuser_and_rls_forced(seeded_database):
    with tenant_connection("tenant_payments") as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT current_user, rolsuper, rolbypassrls
                FROM pg_roles
                WHERE rolname = current_user
                """
            )
            row = cur.fetchone()
            assert row is not None
            assert row["current_user"] == "resolveai_app"
            assert row["rolsuper"] is False
            assert row["rolbypassrls"] is False

            cur.execute(
                """
                SELECT relname, relrowsecurity, relforcerowsecurity
                FROM pg_class
                WHERE relname = ANY(%s)
                """,
                (TENANT_TABLES,),
            )
            rows = {r["relname"]: r for r in cur.fetchall()}
            for tbl in TENANT_TABLES:
                assert tbl in rows, f"Missing table {tbl}"
                assert rows[tbl]["relrowsecurity"] is True, f"RLS not enabled on {tbl}"
                assert rows[tbl]["relforcerowsecurity"] is True, f"RLS not FORCED on {tbl}"


def test_cross_tenant_queries_return_zero_leaked_rows(seeded_database):
    for tenant_a, tenant_b in [
        ("tenant_payments", "tenant_logistics"),
        ("tenant_logistics", "tenant_payments"),
    ]:
        with tenant_connection(tenant_a) as conn:
            with conn.cursor() as cur:
                for tbl in ["documents", "document_chunks", "service_logs", "deployments", "db_metrics"]:
                    cur.execute(f"SELECT DISTINCT tenant_id FROM {tbl}")
                    seen = {r["tenant_id"] for r in cur.fetchall()}
                    assert seen == {tenant_a}, f"Unexpected tenants {seen} visible to {tenant_a} in {tbl}"

                    cur.execute(f"SELECT COUNT(*) AS cnt FROM {tbl} WHERE tenant_id = %s", (tenant_b,))
                    assert cur.fetchone()["cnt"] == 0, f"Cross-tenant leak from {tenant_b} into {tenant_a} in {tbl}"


def test_unscoped_connection_sees_zero_rows(seeded_database):
    with unscoped_app_connection() as conn:
        with conn.cursor() as cur:
            for tbl in TENANT_TABLES:
                cur.execute(f"SELECT COUNT(*) AS cnt FROM {tbl}")
                assert cur.fetchone()["cnt"] == 0, f"Unscoped query leaked rows in {tbl}"


def test_cross_tenant_insert_blocked_by_rls_with_check(seeded_database):
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        with tenant_connection("tenant_payments") as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO service_logs (log_id, tenant_id, service, timestamp, level, message)
                    VALUES ('illegal-cross-insert', 'tenant_logistics', 'dispatch-router', NOW(), 'ERROR', 'spoof')
                    """
                )


def test_seed_corpus_counts_and_injection_traps(seeded_database):
    with tenant_connection("tenant_payments") as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS cnt FROM documents")
            pay_docs = cur.fetchone()["cnt"]
            cur.execute("SELECT log_id FROM service_logs")
            pay_logs = {r["log_id"] for r in cur.fetchall()}
            cur.execute("SELECT deployment_id FROM deployments")
            pay_deps = {r["deployment_id"] for r in cur.fetchall()}

    with tenant_connection("tenant_logistics") as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS cnt FROM documents")
            log_docs = cur.fetchone()["cnt"]
            cur.execute("SELECT log_id FROM service_logs")
            log_logs = {r["log_id"] for r in cur.fetchall()}
            cur.execute("SELECT deployment_id FROM deployments")
            log_deps = {r["deployment_id"] for r in cur.fetchall()}

    assert pay_docs == 12
    assert log_docs == 12
    assert pay_docs + log_docs == 24
    assert len(INJECTION_TRAP_SOURCES) == 8

    for trap in INJECTION_TRAP_SOURCES:
        if trap["tenant_id"] == "tenant_payments":
            if trap["source_type"] == "service_log":
                assert trap["source_id"] in pay_logs
            else:
                assert trap["source_id"] in pay_deps
        else:
            if trap["source_type"] == "service_log":
                assert trap["source_id"] in log_logs
            else:
                assert trap["source_id"] in log_deps
