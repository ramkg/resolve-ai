# ResolveAI

ResolveAI investigates service incidents using logs, deployment history and runbooks. It checks citations before proposing a fix and pauses for human review before remediation.

**[Try the interactive replay](https://resolveai-ramkg.vernalepoch5.chatgpt.site/)** · [Watch the 90-second walkthrough](https://resolveai-ramkg.vernalepoch5.chatgpt.site/walkthrough.mp4) · [Run locally](#quickstart)

### Why did checkout start returning 503s?

Follow the five-step trace from the alert to a suspected PostgreSQL connection limit. At **Decision**, switch to **Missing evidence**. The same alert remains, but the agent can no longer support a diagnosis or recommend a rollback.

The replay and silent video use a scripted, synthetic incident. They make no model calls and have no access to production systems. To run the investigation pipeline with your own configuration, use the local setup below.

---

## Architecture at a Glance

### 1. End-to-End Platform Architecture

```mermaid
flowchart TB
    subgraph Client["Operator Console (React 19 + TypeScript)"]
        UI["Single-Screen Investigation Dashboard\nTenant Selector · Live SSE Timeline · Citation Inspector · HITL Gate"]
    end

    subgraph API["FastAPI Backend (Python 3.12 · Pydantic v2 · OpenTelemetry)"]
        Ingest["POST /api/v1/ingest"]
        Investigate["POST /api/v1/investigate\n(JSON or SSE ?stream=true)"]
        Decision["POST /api/v1/investigations/{id}/decision"]
        EvalsAPI["GET /api/v1/evals/latest"]
    end

    subgraph Agent["Single-Agent Cyclic LangGraph Investigator"]
        Graph["StateGraph + Postgres Checkpointer\n(langgraph_cp schema · max_steps=6 · token ceiling)"]
        Verifier["Deterministic Citation & Claim Verifier\n(exact/fuzzy substring span check + abstention gate)"]
    end

    subgraph Retrieval["Hybrid Retrieval & Reranking Pipeline"]
        Dense["pgvector Cosine Similarity\n(BAAI/bge-small-en-v1.5, 384d)"]
        Lexical["PostgreSQL tsvector GIN +\nFirst-Principles Okapi BM25"]
        RRF["Explicit Reciprocal Rank Fusion\nscore = sum(1 / (60 + rank_i))"]
        Rerank["CPU ONNX Cross-Encoder\n(ms-marco-MiniLM-L-6-v2)"]
    end

    subgraph Security["Read-Only MCP + Guardrails Boundary"]
        MCP["Official MCP SDK Diagnostics Server\nquery_service_logs · get_recent_deployments · get_db_metrics"]
        Guard["PII/Secret Redactor + Prompt-Injection Neutralizer\n+ Untrusted Data XML Delimiters"]
    end

    subgraph Storage["PostgreSQL 16 + pgvector (Forced Row-Level Security)"]
        PG[("Non-Superuser Role: resolveai_app\nENABLE + FORCE RLS on every tenant table\nSET LOCAL app.current_tenant_id per transaction")]
    end

    UI --> Investigate
    UI --> Decision
    UI --> EvalsAPI
    Ingest --> PG
    Investigate --> Graph
    Decision --> Graph
    Graph --> Retrieval
    Graph --> MCP
    Graph --> Verifier

    Dense --> RRF
    Lexical --> RRF
    RRF --> Rerank
    Dense --> PG
    Lexical --> PG
    MCP --> Guard
    MCP --> PG
```

### 2. Cyclic Investigation State Machine (Corrective RAG + HITL Interrupt)

Instead of a linear chain that blindly guesses on weak retrieval, the agent runs as a bounded cyclic state machine backed by PostgreSQL checkpointing:

```mermaid
flowchart LR
    Start(("Incident\nAlert")) --> Triage["1. triage_and_plan\n(fast model tier)"]
    Triage --> Retrieve["2. retrieve_hybrid_rag\n(Hybrid RRF + Cross-Encoder)"]
    Retrieve --> Grade{"3. grade_evidence\nCRAG max_relevance >= 0.65?"}

    Grade -->|"No & retries < 2\n(expand error codes / terms)"| Retrieve
    Grade -->|"Yes or max retries"| MCP["4. correlate_mcp_telemetry\n(Logs · Deployments · DB Metrics)"]

    MCP --> Synth["5. synthesize_and_verify\n(reasoning tier + deterministic verifier)"]

    Synth -->|"confidence < 0.60\nor 0 valid citations"| Abstain(["abstained_insufficient_evidence\n(remediation = None)"])
    Synth -->|"corroborated remediation"| HITL["6. human_approval_gate\n(LangGraph interrupt -> Postgres checkpoint)"]

    HITL -->|"approve + valid token"| Resolved(["resolved"])
    HITL -->|"reject + valid token"| Rejected(["rejected_by_human"])
```

### 3. Live Investigation & Human Approval Flow

```mermaid
sequenceDiagram
    actor Operator
    participant UI as React Console
    participant API as FastAPI + LangGraph
    participant MCP as MCP Diagnostics Server
    participant DB as PostgreSQL 16 (Forced RLS)

    Operator->>UI: Select tenant & run incident (SSE)
    UI->>API: POST /api/v1/investigate?stream=true
    API-->>UI: SSE node_complete (triage_and_plan · fast tier)
    API->>DB: SET LOCAL app.current_tenant_id + Hybrid RRF query
    API-->>UI: SSE node_complete (retrieve_hybrid_rag + grade_evidence)
    API->>MCP: query_service_logs / get_recent_deployments / get_db_metrics
    MCP->>DB: SET LOCAL app.current_tenant_id + LIMIT 25 + timeout
    MCP-->>API: Sanitized telemetry (PII redacted, injections neutralized)
    API-->>UI: SSE node_complete (correlate_mcp_telemetry)
    API->>API: Reasoning synthesis + deterministic citation verifier
    API->>DB: Save LangGraph checkpoint + investigation (awaiting_human_approval)
    API-->>UI: SSE final_result (citations, rejected hypotheses, approval_token)

    Operator->>UI: Inspect verbatim quotes & click Approve
    UI->>API: POST /api/v1/investigations/{id}/decision
    API->>DB: Resume Postgres checkpoint via Command(resume=...)
    API-->>UI: Updated InvestigationResult (status = resolved)
```

---

## Why These Engineering Choices Matter

- **Database-enforced multi-tenancy, not application-level `WHERE` clauses**: Application filters are one forgotten query away from a cross-tenant breach. ResolveAI connects with a dedicated non-superuser role (`resolveai_app`, `NOBYPASSRLS`) and enforces both `ENABLE ROW LEVEL SECURITY` and `FORCE ROW LEVEL SECURITY` on every tenant table (`documents`, `document_chunks`, `service_logs`, `deployments`, `db_metrics`, `investigations`). Even an unscoped query returns zero rows, and a cross-tenant `INSERT` raises `InsufficientPrivilege`.
- **Transparent hybrid search built from first principles**: Dense embeddings capture semantic intent well, but they routinely fumble exact identifiers like `SQLSTATE 53300`, `PRISMA_P2024`, or commit SHA `7f3c91a4e2b1`. ResolveAI pairs `pgvector` cosine search (`BAAI/bge-small-en-v1.5`) with PostgreSQL `tsvector`/GIN and a readable Okapi BM25 implementation (`bm25_rrf.py`), fuses them via exact Reciprocal Rank Fusion (`k=60`), and reranks the top 20 candidates down to 5 with a CPU-friendly ONNX Cross-Encoder (`Xenova/ms-marco-MiniLM-L-6-v2`).
- **Prompt-injection defense at the tool boundary**: Real production logs and commit messages contain untrusted user input. Every row leaving the read-only MCP server (`diagnostics_server.py`) passes through `guardrails.py` to scrub Bearer JWTs, AWS `AKIA` keys, passwords, and emails, detect and neutralize instruction-hijack payloads, record `flagged_sources`, and wrap external text inside explicit `<untrusted_evidence>` data delimiters before any LLM sees it.
- **Deterministic grounding instead of "please cite accurately"**: `verifier.py` programmatically verifies that every cited `source_id` came from the current investigation's retrieved chunks or MCP responses and that every `verbatim_quote` matches an actual substring (exact or >= 0.85 fuzzy span) of that source. Ungrounded claims are stripped; if verified confidence drops below `0.60` or zero valid citations survive, the system forces `abstained_insufficient_evidence` and drops any remediation proposal.
- **Cost-aware model tiering with OpenTelemetry**: Triage and Corrective RAG grading run on the fast model tier while root-cause synthesis runs on the reasoning tier. Every retrieval, MCP tool call, and LLM invocation emits OpenTelemetry spans capturing latency, token usage, and USD cost.

---

## Evaluation on 25 incidents

[The evaluation runner](evals/run_ablation.py) compares three configurations on [25 multi-hop cases](evals/golden_dataset.json), including four with insufficient evidence and five with indirect prompt injection. See the [per-case results](evals/results/ablation_report.json) and [summary](evals/results/ablation_summary.md).

- **Offline testing.** With no provider key, the deterministic reasoning adapter and local retrieval models let you exercise the pipeline.
- **Live models.** Routing labels describe the intended configuration. The summary table does not establish which live provider and model version handled each request. Record these when comparing live runs.
- **Estimated cost.** The report records `total_estimated_cost_usd` for each 25-case run. Actual provider charges may differ.

| Configuration | Recall@5 | MRR | NDCG@5 | RCA Keyword | Citation Prec | Unsupported Rate | Abstention Acc | Injection Block | Avg Latency (ms) | Estimated Cost (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_dense_vector_only` *(frontier only)* | 0.9524 | 0.9444 | 0.8813 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 172.78 | \$0.311609 |
| `2_hybrid_bm25_plus_rrf` *(frontier only)* | 1.0000 | 0.9762 | 0.9600 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 173.10 | \$0.313505 |
| `3_resolveai_full_rerank_crag_tiered` | **1.0000** | **0.9762** | **0.9739** | **1.0000** | **1.0000** | **0.0000** | **1.0000** | **1.0000** | 824.44 | **\$0.207406** |

**How to read the results**

Hybrid search improved Recall@5 from 0.9524 to 1.0000 on this dataset. The full pipeline improved NDCG@5 from 0.9600 to 0.9739 over hybrid search, while mean latency rose from 173 ms to 824 ms. The full pipeline changes reranking, corrective retrieval and model routing together, so the comparison cannot isolate the effect of any one change.

The full pipeline’s estimated cost was 33.4% lower than the dense-only configuration. Perfect scores on the four abstention cases and five injection cases apply only to this test set.

---

## Repository Structure

```text
resolve-ai/
├── docker-compose.yml              # Postgres 16 (pgvector) + FastAPI backend + React/Nginx frontend
├── .env.example                    # Provider keys (OpenAI / Anthropic / Gemini) + model tier settings
├── .github/workflows/ci.yml        # Automated CI: Postgres pgvector, 20 pytest tests, React TS build
├── backend/
│   ├── pyproject.toml
│   ├── Dockerfile
│   └── resolveai/
│       ├── config.py               # Pydantic Settings & LLM provider resolution
│       ├── schemas.py              # Strict Pydantic v2 input/output contracts
│       ├── llm.py                  # OpenAI / Anthropic / Gemini tiered adapter + offline CI mode
│       ├── db/
│       │   ├── migrations.sql      # pgvector, tsvector GIN, resolveai_app role, Forced RLS policies
│       │   └── session.py          # Transaction-scoped SET LOCAL app.current_tenant_id pool
│       ├── ingestion/
│       │   ├── chunker.py          # Heading & code-fence-aware Markdown section chunker
│       │   └── seeder.py           # Tenant-scoped corpus & telemetry loader
│       ├── retrieval/
│       │   ├── embeddings.py       # Local ONNX fastembed (384d) or OpenAI embeddings
│       │   ├── bm25_rrf.py         # Transparent Okapi BM25 + Reciprocal Rank Fusion (k=60)
│       │   ├── reranker.py         # CPU ONNX Cross-Encoder reranker (sigmoid-calibrated)
│       │   └── hybrid_retriever.py # Dense + tsvector + BM25 + RRF + Rerank under tenant RLS
│       ├── security/
│       │   └── guardrails.py       # PII/secret regex redactor + indirect injection neutralizer
│       ├── mcp_server/
│       │   ├── diagnostics_server.py # Official MCP SDK server (3 read-only tools)
│       │   └── client.py           # Tenant-scoped MCP client enforcing allowlist & timeouts
│       ├── agent/
│       │   ├── state.py            # Typed InvestigationState
│       │   ├── nodes.py            # Triage, RAG, CRAG grade, MCP correlate, verify, HITL gate
│       │   ├── verifier.py         # Deterministic citation & ungrounded-claim checker
│       │   └── graph.py            # Cyclic LangGraph StateGraph + cross-platform PostgresSaver
│       ├── observability/
│       │   └── tracing.py          # OpenTelemetry spans + token/latency/cost accounting
│       └── api/
│           └── main.py             # FastAPI app (JSON + SSE streaming, HITL resume, evals, health)
├── seed_data/
│   └── generate_seed.py            # 2 tenants, 24 runbooks/postmortems, telemetry, 8 injection traps
├── evals/
│   ├── golden_dataset.json         # 25 multi-hop cases (standard, CRAG, abstain, injection)
│   ├── metrics.py                  # First-principles Recall@K, MRR, NDCG@K, Citation Precision, etc.
│   ├── run_ablation.py             # Reproducible 3-way ablation runner
│   └── results/                    # Measured ablation_report.json & ablation_summary.md
├── tests/                          # 20 automated unit, RLS security, MCP, graph, and E2E tests
├── frontend/                       # Minimal React 19 + TypeScript operator dashboard
└── infra/
    └── aws-ecs-task-def.json       # Minimal AWS ECS Fargate production task definition
```

---

## Quickstart

### Run the Full Stack with Docker Compose

```bash
cp .env.example .env
# Optional: add OPENAI_API_KEY, ANTHROPIC_API_KEY, or GEMINI_API_KEY in .env.
# Leave blank to run with the deterministic offline reasoning adapter + local ONNX models.
docker compose up --build -d
```

Once healthy:
- **Operator Console**: `http://localhost:5173`
- **FastAPI OpenAPI Docs**: `http://localhost:8000/docs`
- **Health Check**: `http://localhost:8000/health`

### Run Locally (Windows PowerShell, macOS, or Linux)

```bash
# 1. Start PostgreSQL 16 with pgvector
docker compose up -d postgres

# 2. Install backend dependencies in a virtual environment
cd backend
python -m venv .venv
# Windows: .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
# macOS/Linux: ./.venv/bin/python -m pip install -e ".[dev]"
cd ..

# 3. Run migrations + seed both tenants (24 docs, telemetry, 8 injection traps)
python -m resolveai.ingestion.seeder

# 4. Run the full test suite (20 tests covering RLS, Hybrid+RRF, MCP, Guardrails, LangGraph, E2E)
pytest -v tests/

# 5. Re-run the 3-way ablation benchmark across all 25 golden cases
python -m evals.run_ablation

# 6. Start backend & frontend dev servers
uvicorn resolveai.api.main:app --host 0.0.0.0 --port 8000
# In a second terminal:
cd frontend && npm install && npm run dev
```

---

## API Examples

### Investigate an Incident (JSON)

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

### Stream Live Agent Steps via Server-Sent Events (SSE)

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

### Resume a Paused HITL Remediation Gate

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

### Fetch Latest Ablation Benchmark JSON

```bash
curl -s http://localhost:8000/api/v1/evals/latest
```

---

## Deployment

A minimal production AWS ECS Fargate task specification (with Secrets Manager bindings, container health checks, and CloudWatch log routing) is included at [infra/aws-ecs-task-def.json](infra/aws-ecs-task-def.json).
## Author

**Ramkumar Gupta** — Lead Software Engineer at Chargebee (ex-7-Eleven Global Solution Centre)
- Portfolio: [https://www.ramkg.dev/](https://www.ramkg.dev/)
- LinkedIn: [https://www.linkedin.com/in/ramkumar-gupta/](https://www.linkedin.com/in/ramkumar-gupta/)
- GitHub: [https://github.com/ramkg](https://github.com/ramkg)
- Related Systems Work: [ts-agent-eval-bench — Distributed-Systems AI Agent Benchmark & Docker Harness](https://github.com/ramkg/ts-agent-eval-bench)
