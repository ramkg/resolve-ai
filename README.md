# ResolveAI — Evidence-Grounded Agentic Incident Investigation Platform

ResolveAI is an end-to-end, multi-tenant Applied AI incident investigation platform that correlates hybrid runbook/postmortem retrieval with live read-only telemetry via the official Model Context Protocol (MCP) SDK, enforces deterministic citation verification and prompt-injection/PII guardrails, pauses remediation behind a PostgreSQL-checkpointed Human-in-the-Loop (HITL) approval gate, and benchmarks itself through a reproducible 3-way ablation harness.

## System Architecture

```mermaid
flowchart LR
    UI["React 19 + TS Console\n(SSE Timeline + HITL Gate)"] -->|"POST /api/v1/investigate?stream=true"| API["FastAPI Backend\n(Pydantic v2 + OTel Tracing)"]
    API --> Graph["Cyclic LangGraph StateGraph\n(Postgres Checkpointer: langgraph_cp)"]
    Graph --> N1["1. triage_and_plan\n(fast model tier)"]
    N1 --> N2["2. retrieve_hybrid_rag\n(pgvector + tsvector + BM25 + RRF k=60 + Cross-Encoder)"]
    N2 --> N3{"3. grade_evidence\n(CRAG < 0.65 & retries < 2?)"}
    N3 -->|"Rewrite Query"| N2
    N3 -->|"Sufficient / Max Retries"| N4["4. correlate_mcp_telemetry\n(Official MCP SDK Read-Only Server)"]
    N4 --> N5["5. synthesize_and_verify\n(reasoning tier + deterministic verifier)"]
    N5 -->|"Confidence < 0.60 or 0 Citations"| Abstain["abstained_insufficient_evidence"]
    N5 -->|"Remediation Proposed"| N6["6. human_approval_gate\n(LangGraph interrupt -> HITL Decision API)"]
    N2 & N4 --> PG[("PostgreSQL 16 + pgvector\nNon-Superuser resolveai_app\nENABLE + FORCE RLS")]
```

### Core Engineering Guarantees
- **Tenant Isolation (Forced PostgreSQL RLS)**: Runtime queries connect as the non-superuser, `NOBYPASSRLS` role `resolveai_app`. Every tenant table (`documents`, `document_chunks`, `service_logs`, `deployments`, `db_metrics`, `investigations`) enforces `ENABLE ROW LEVEL SECURITY` and `FORCE ROW LEVEL SECURITY` with `tenant_id = current_setting('app.current_tenant_id', true)`. Every transaction executes `SET LOCAL app.current_tenant_id = '<tenant_id>'`.
- **Transparent Hybrid Retrieval + Reranking**: Heading-aware Markdown chunking (`chunker.py`) preserves fenced code blocks and heading breadcrumbs. Retrieval fuses pgvector cosine similarity (`BAAI/bge-small-en-v1.5`), PostgreSQL `tsvector`/GIN, and first-principles Okapi BM25 via exact Reciprocal Rank Fusion (`k=60`) before CPU ONNX Cross-Encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`).
- **Read-Only MCP Diagnostics & Security Guardrails**: The official Python `mcp` SDK server (`diagnostics_server.py`) exposes 3 strictly read-only tools (`query_service_logs`, `get_recent_deployments`, `get_db_metrics`) with `LIMIT 25`, statement timeouts, deterministic PII/secret scrubbing (Bearer JWTs, AWS `AKIA` keys, passwords, emails), indirect prompt-injection neutralization, and explicit `<untrusted_evidence>` delimiters.
- **Deterministic Citation Verification & HITL Checkpointing**: `verifier.py` checks every cited `source_id` and `verbatim_quote` against the current run's retrieved chunks and MCP rows, stripping ungrounded claims and forcing abstention when confidence `< 0.60` or zero valid citations remain. Any proposed remediation pauses inside a PostgreSQL-checkpointed LangGraph `interrupt()` until an operator submits a valid `approval_token` to approve or reject.
- **Tiered Cost Routing & OpenTelemetry**: Fast-tier models execute triage and CRAG grading while reasoning-tier models handle final synthesis, with OpenTelemetry spans across retrieval, MCP tool calls, and LLM calls tracking latency, tokens, and USD cost.

## Measured 3-Way Ablation Results (25 Golden Multi-Hop Cases)

Generated live by `python -m evals.run_ablation` (`evals/results/ablation_report.json` and `evals/results/ablation_summary.md`) across 25 multi-hop cases (including 4 unanswerable abstention cases and 5 adversarial indirect prompt-injection cases):

| Configuration | Recall@5 | MRR | NDCG@5 | RCA Keyword Recall | Citation Precision | Unsupported Claim Rate | Abstention Acc | Injection Block Rate | Avg Latency (ms) | Total Cost (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_dense_vector_only` | 0.9524 | 0.9444 | 0.8813 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 172.78 | \$0.311609 |
| `2_hybrid_bm25_plus_rrf` | 1.0000 | 0.9762 | 0.9600 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 173.10 | \$0.313505 |
| `3_resolveai_full_rerank_crag_tiered` | 1.0000 | 0.9762 | 0.9739 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 824.44 | \$0.207406 |

- **Retrieval Quality**: Hybrid BM25+RRF+Cross-Encoder lifts **NDCG@5 by +9.26 points** (`0.8813` -> `0.9739`) and **Recall@5 to 1.0000** over dense vector search alone.
- **Cost Efficiency**: Tiered fast/reasoning routing reduces LLM spend by **33.4%** (`$0.311609` -> `$0.207406`) with zero drop in citation precision (`1.0000`), abstention accuracy (`1.0000`), or prompt-injection block rate (`1.0000`).

## Quickstart

### Option A: Full Stack via Docker Compose

```bash
cp .env.example .env
# Optional: set OPENAI_API_KEY, ANTHROPIC_API_KEY, or GEMINI_API_KEY in .env
docker compose up --build -d
```

- **Operator Console**: `http://localhost:5173`
- **FastAPI Backend / OpenAPI Docs**: `http://localhost:8000/docs`
- **Health Check**: `http://localhost:8000/health`

### Option B: Local Cross-Platform Development (Windows PowerShell / macOS / Linux)

1. Start PostgreSQL 16 with pgvector:
   ```bash
   docker compose up -d postgres
   ```
2. Install backend dependencies and seed both tenants:
   ```bash
   cd backend
   python -m venv .venv
   # Windows: .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
   # macOS/Linux: ./.venv/bin/python -m pip install -e ".[dev]"
   cd ..
   python -m resolveai.ingestion.seeder
   ```
3. Run the 3-way ablation benchmark:
   ```bash
   python -m evals.run_ablation
   ```
4. Run all automated tests (Gates 1–6):
   ```bash
   pytest -v tests/
   ```
5. Start backend and frontend locally:
   ```bash
   uvicorn resolveai.api.main:app --host 0.0.0.0 --port 8000
   # In a second terminal:
   cd frontend && npm install && npm run dev
   ```

## API `curl` Examples

### 1. Health Check
```bash
curl -s http://localhost:8000/health
```

### 2. Run an Incident Investigation (JSON)
```bash
curl -s -X POST http://localhost:8000/api/v1/investigate \
  -H "Content-Type: application/json" \
  -d '{
    "tenant_id": "tenant_payments",
    "incident_id": "INC-PAY-53300",
    "alert_title": "Checkout 503 spike with SQLSTATE 53300",
    "severity": "SEV-1",
    "affected_service": "checkout-api",
    "symptom_summary": "Postgres rejecting checkout-api sessions with SQLSTATE 53300 too many clients after commit 7f3c91a4e2b1",
    "time_window": {
      "start": "2026-12-10T14:00:00Z",
      "end": "2026-12-10T14:30:00Z"
    },
    "routing_mode": "tiered_cost_optimized"
  }'
```

### 3. Stream Live Agent Progress via SSE
```bash
curl -N -X POST "http://localhost:8000/api/v1/investigate?stream=true" \
  -H "Content-Type: application/json" \
  -d '{
    "tenant_id": "tenant_logistics",
    "incident_id": "INC-LOG-DNS",
    "alert_title": "Route API DNS failures ERR_DNS_NXDOMAIN_NDOTS",
    "severity": "SEV-1",
    "affected_service": "dispatch-router",
    "symptom_summary": "External host lookups failing with ERR_DNS_NXDOMAIN_NDOTS after 92bc41e0a7d5",
    "time_window": {
      "start": "2026-12-10T14:00:00Z",
      "end": "2026-12-10T14:25:00Z"
    }
  }'
```

### 4. Approve or Reject a Paused HITL Remediation
```bash
curl -s -X POST "http://localhost:8000/api/v1/investigations/<INVESTIGATION_ID>/decision" \
  -H "Content-Type: application/json" \
  -d '{
    "tenant_id": "tenant_payments",
    "approval_token": "<APPROVAL_TOKEN>",
    "decision": "approve",
    "operator_note": "Verified PgBouncer rollback window."
  }'
```

### 5. Fetch Latest Ablation Benchmarks
```bash
curl -s http://localhost:8000/api/v1/evals/latest
```

## Production Deployment

A minimal production AWS ECS Fargate task definition wiring Secrets Manager, CloudWatch logs, healthchecks, and backend/frontend containers is provided in `infra/aws-ecs-task-def.json`.
