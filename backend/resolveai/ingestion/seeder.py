"""Tenant-scoped ingestion & database seeder.

Ingests documents (chunked + embedded) and correlated telemetry into PostgreSQL
strictly inside `tenant_connection(tenant_id)` transactions under Forced RLS.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from resolveai.db.session import run_migrations, tenant_connection
from resolveai.ingestion.chunker import chunk_markdown_document
from resolveai.retrieval.embeddings import BaseEmbedder, get_embedder
from resolveai.schemas import IngestPayload, IngestResponse


def ingest_payload(
    payload: IngestPayload,
    *,
    embedder: BaseEmbedder | None = None,
    database_url: str | None = None,
) -> IngestResponse:
    """Ingest a single tenant's documents, chunks+embeddings, and telemetry under Forced RLS."""
    emb = embedder or get_embedder()
    all_chunks = []
    for doc in payload.documents:
        all_chunks.extend(chunk_markdown_document(payload.tenant_id, doc))

    chunk_texts = [f"{c.heading_path}\n{c.content}" for c in all_chunks]
    embeddings = emb.embed_documents(chunk_texts) if chunk_texts else []

    with tenant_connection(payload.tenant_id, database_url=database_url) as conn:
        with conn.cursor() as cur:
            for doc in payload.documents:
                cur.execute(
                    """
                    INSERT INTO documents (tenant_id, doc_id, doc_type, service, title, updated_at, content_markdown)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (tenant_id, doc_id) DO UPDATE SET
                        doc_type = EXCLUDED.doc_type,
                        service = EXCLUDED.service,
                        title = EXCLUDED.title,
                        updated_at = EXCLUDED.updated_at,
                        content_markdown = EXCLUDED.content_markdown
                    """,
                    (
                        payload.tenant_id,
                        doc.doc_id,
                        doc.doc_type,
                        doc.service,
                        doc.title,
                        doc.updated_at,
                        doc.content_markdown,
                    ),
                )
                cur.execute(
                    "DELETE FROM document_chunks WHERE tenant_id = %s AND doc_id = %s",
                    (payload.tenant_id, doc.doc_id),
                )

            for chunk, vector in zip(all_chunks, embeddings):
                cur.execute(
                    """
                    INSERT INTO document_chunks (
                        chunk_id, tenant_id, doc_id, doc_type, service, title,
                        heading_path, chunk_index, content, embedding, metadata
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        heading_path = EXCLUDED.heading_path,
                        content = EXCLUDED.content,
                        embedding = EXCLUDED.embedding,
                        metadata = EXCLUDED.metadata
                    """,
                    (
                        chunk.chunk_id,
                        chunk.tenant_id,
                        chunk.doc_id,
                        chunk.doc_type,
                        chunk.service,
                        chunk.title,
                        chunk.heading_path,
                        chunk.chunk_index,
                        chunk.content,
                        vector,
                        json.dumps(chunk.metadata),
                    ),
                )

            for log in payload.telemetry.service_logs:
                cur.execute(
                    """
                    INSERT INTO service_logs (
                        log_id, tenant_id, service, timestamp, level,
                        error_code, trace_id, message, metadata
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                    ON CONFLICT (log_id) DO UPDATE SET
                        timestamp = EXCLUDED.timestamp,
                        level = EXCLUDED.level,
                        error_code = EXCLUDED.error_code,
                        trace_id = EXCLUDED.trace_id,
                        message = EXCLUDED.message,
                        metadata = EXCLUDED.metadata
                    """,
                    (
                        log.log_id,
                        payload.tenant_id,
                        log.service,
                        log.timestamp,
                        log.level,
                        log.error_code,
                        log.trace_id,
                        log.message,
                        json.dumps(log.metadata),
                    ),
                )

            for dep in payload.telemetry.deployments:
                cur.execute(
                    """
                    INSERT INTO deployments (
                        deployment_id, tenant_id, service, commit_sha, deployed_at,
                        author, summary, diff_summary, status
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (deployment_id) DO UPDATE SET
                        commit_sha = EXCLUDED.commit_sha,
                        deployed_at = EXCLUDED.deployed_at,
                        author = EXCLUDED.author,
                        summary = EXCLUDED.summary,
                        diff_summary = EXCLUDED.diff_summary,
                        status = EXCLUDED.status
                    """,
                    (
                        dep.deployment_id,
                        payload.tenant_id,
                        dep.service,
                        dep.commit_sha,
                        dep.deployed_at,
                        dep.author,
                        dep.summary,
                        dep.diff_summary,
                        dep.status,
                    ),
                )

            for metric in payload.telemetry.db_metrics:
                cur.execute(
                    """
                    INSERT INTO db_metrics (
                        metric_id, tenant_id, service, recorded_at,
                        active_connections, max_connections, cpu_pct,
                        lock_wait_ms, replication_lag_ms, slow_queries_per_min, notes
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (metric_id) DO UPDATE SET
                        recorded_at = EXCLUDED.recorded_at,
                        active_connections = EXCLUDED.active_connections,
                        max_connections = EXCLUDED.max_connections,
                        cpu_pct = EXCLUDED.cpu_pct,
                        lock_wait_ms = EXCLUDED.lock_wait_ms,
                        replication_lag_ms = EXCLUDED.replication_lag_ms,
                        slow_queries_per_min = EXCLUDED.slow_queries_per_min,
                        notes = EXCLUDED.notes
                    """,
                    (
                        metric.metric_id,
                        payload.tenant_id,
                        metric.service,
                        metric.recorded_at,
                        metric.active_connections,
                        metric.max_connections,
                        metric.cpu_pct,
                        metric.lock_wait_ms,
                        metric.replication_lag_ms,
                        metric.slow_queries_per_min,
                        metric.notes,
                    ),
                )

    return IngestResponse(
        tenant_id=payload.tenant_id,
        documents_ingested=len(payload.documents),
        chunks_created=len(all_chunks),
        service_logs_ingested=len(payload.telemetry.service_logs),
        deployments_ingested=len(payload.telemetry.deployments),
        db_metrics_ingested=len(payload.telemetry.db_metrics),
    )


def seed_all_tenants(
    *,
    embedder: BaseEmbedder | None = None,
    database_url: str | None = None,
    admin_database_url: str | None = None,
) -> list[IngestResponse]:
    """Run migrations and seed all tenants from seed_data.generate_seed."""
    project_root = Path(__file__).resolve().parents[3]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from seed_data.generate_seed import build_seed_payloads, write_seed_snapshot

    run_migrations(admin_database_url=admin_database_url)
    write_seed_snapshot()

    responses: list[IngestResponse] = []
    for payload in build_seed_payloads():
        responses.append(
            ingest_payload(payload, embedder=embedder, database_url=database_url)
        )
    return responses


if __name__ == "__main__":
    results = seed_all_tenants()
    for res in results:
        print(res.model_dump_json())
