-- ResolveAI PostgreSQL 16 Schema: pgvector + tsvector GIN + Forced Row-Level Security
-- Executed as admin role (resolveai_admin); runtime queries run as non-superuser resolveai_app.

CREATE EXTENSION IF NOT EXISTS vector;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'resolveai_app') THEN
        CREATE ROLE resolveai_app
            LOGIN
            NOSUPERUSER
            NOCREATEDB
            NOCREATEROLE
            NOINHERIT
            NOBYPASSRLS
            PASSWORD 'resolveai_app_pass';
    ELSE
        ALTER ROLE resolveai_app
            LOGIN
            NOSUPERUSER
            NOCREATEDB
            NOCREATEROLE
            NOINHERIT
            NOBYPASSRLS
            PASSWORD 'resolveai_app_pass';
    END IF;
END
$$;

-- Dedicated schema for LangGraph Postgres checkpointer (accessible by resolveai_app)
CREATE SCHEMA IF NOT EXISTS langgraph_cp AUTHORIZATION resolveai_app;

-- 1. Documents
CREATE TABLE IF NOT EXISTS documents (
    tenant_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    doc_type TEXT NOT NULL,
    service TEXT NOT NULL,
    title TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    content_markdown TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, doc_id)
);

-- 2. Document Chunks (pgvector 384-dim + stored tsvector GIN)
CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    doc_type TEXT NOT NULL,
    service TEXT NOT NULL,
    title TEXT NOT NULL,
    heading_path TEXT NOT NULL,
    chunk_index INT NOT NULL,
    content TEXT NOT NULL,
    content_tsv TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(heading_path, '') || ' ' || coalesce(content, ''))
    ) STORED,
    embedding vector(384),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    FOREIGN KEY (tenant_id, doc_id) REFERENCES documents (tenant_id, doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_document_chunks_tsv
    ON document_chunks USING GIN (content_tsv);
CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
    ON document_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_document_chunks_tenant_service
    ON document_chunks (tenant_id, service);

-- 3. Service Logs
CREATE TABLE IF NOT EXISTS service_logs (
    log_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    service TEXT NOT NULL,
    timestamp TIMESTAMPTZ NOT NULL,
    level TEXT NOT NULL,
    error_code TEXT,
    trace_id TEXT,
    message TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_service_logs_tenant_svc_ts
    ON service_logs (tenant_id, service, timestamp DESC);

-- 4. Deployments
CREATE TABLE IF NOT EXISTS deployments (
    deployment_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    service TEXT NOT NULL,
    commit_sha TEXT NOT NULL,
    deployed_at TIMESTAMPTZ NOT NULL,
    author TEXT NOT NULL,
    summary TEXT NOT NULL,
    diff_summary TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'succeeded'
);

CREATE INDEX IF NOT EXISTS idx_deployments_tenant_svc_ts
    ON deployments (tenant_id, service, deployed_at DESC);

-- 5. DB Metrics
CREATE TABLE IF NOT EXISTS db_metrics (
    metric_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    service TEXT NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL,
    active_connections INT NOT NULL,
    max_connections INT NOT NULL,
    cpu_pct DOUBLE PRECISION NOT NULL,
    lock_wait_ms DOUBLE PRECISION NOT NULL,
    replication_lag_ms DOUBLE PRECISION NOT NULL,
    slow_queries_per_min INT NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_db_metrics_tenant_svc_ts
    ON db_metrics (tenant_id, service, recorded_at DESC);

-- 6. Investigations (persists HITL state, approval tokens, and results per tenant)
CREATE TABLE IF NOT EXISTS investigations (
    investigation_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    incident_id TEXT NOT NULL,
    status TEXT NOT NULL,
    request_payload JSONB NOT NULL,
    result_payload JSONB,
    approval_token TEXT,
    operator_note TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_investigations_tenant_created
    ON investigations (tenant_id, created_at DESC);

-- Enforce strict tenant Row-Level Security (ENABLE + FORCE) on every tenant table
DO $$
DECLARE
    tbl TEXT;
BEGIN
    FOREACH tbl IN ARRAY ARRAY[
        'documents',
        'document_chunks',
        'service_logs',
        'deployments',
        'db_metrics',
        'investigations'
    ]
    LOOP
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY;', tbl);
        EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY;', tbl);
        EXECUTE format('DROP POLICY IF EXISTS tenant_isolation_policy ON %I;', tbl);
        EXECUTE format(
            'CREATE POLICY tenant_isolation_policy ON %I
             USING (tenant_id = current_setting(''app.current_tenant_id'', true))
             WITH CHECK (tenant_id = current_setting(''app.current_tenant_id'', true));',
            tbl
        );
    END LOOP;
END
$$;

-- Least-privilege grants for non-superuser resolveai_app
GRANT USAGE ON SCHEMA public TO resolveai_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO resolveai_app;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO resolveai_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO resolveai_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT USAGE, SELECT ON SEQUENCES TO resolveai_app;
