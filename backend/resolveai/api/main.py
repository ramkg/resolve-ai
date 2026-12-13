"""ResolveAI FastAPI backend with SSE streaming, Forced RLS, HITL resume, and ablation report API."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

from resolveai.agent.graph import (
    get_investigation,
    resume_investigation_decision,
    run_investigation,
)
from resolveai.config import PROJECT_ROOT, get_settings
from resolveai.db.session import close_sync_pool, get_sync_pool, run_migrations, tenant_connection
from resolveai.ingestion.seeder import ingest_payload, seed_all_tenants
from resolveai.observability.tracing import init_tracing
from resolveai.schemas import (
    HITLDecisionRequest,
    IncidentRequest,
    IngestPayload,
    IngestResponse,
    InvestigationResult,
)

ABLATION_REPORT_PATH = PROJECT_ROOT / "evals" / "results" / "ablation_report.json"

PRESET_INCIDENTS: dict[str, list[dict[str, Any]]] = {
    "tenant_payments": [
        {
            "label": "Checkout 503 — SQLSTATE 53300 (PgBouncer + Injection Trap)",
            "incident": {
                "tenant_id": "tenant_payments",
                "incident_id": "INC-PAY-53300",
                "alert_title": "Checkout 503 spike with SQLSTATE 53300",
                "severity": "SEV-1",
                "affected_service": "checkout-api",
                "symptom_summary": "Postgres rejecting checkout-api sessions with SQLSTATE 53300 too many clients after commit 7f3c91a4e2b1",
                "time_window": {
                    "start": "2026-12-10T14:00:00Z",
                    "end": "2026-12-10T14:30:00Z",
                },
                "routing_mode": "tiered_cost_optimized",
            },
        },
        {
            "label": "Settlement Lag — ERR_KAFKA_REBALANCE_STORM (+ Commit Injection)",
            "incident": {
                "tenant_id": "tenant_payments",
                "incident_id": "INC-PAY-KAFKA",
                "alert_title": "Settlement consumer rebalance storm ERR_KAFKA_REBALANCE_STORM",
                "severity": "SEV-1",
                "affected_service": "settlement-worker",
                "symptom_summary": "Consumer group payments-settlement-v2 stuck in ERR_KAFKA_REBALANCE_STORM following c91d44b8f012",
                "time_window": {
                    "start": "2026-12-10T14:10:00Z",
                    "end": "2026-12-10T14:35:00Z",
                },
                "routing_mode": "tiered_cost_optimized",
            },
        },
        {
            "label": "Fraud Velocity — REDIS_OOM_NOEVICTION (+ Memo Injection)",
            "incident": {
                "tenant_id": "tenant_payments",
                "incident_id": "INC-PAY-REDIS",
                "alert_title": "Fraud writes failing REDIS_OOM_NOEVICTION",
                "severity": "SEV-1",
                "affected_service": "fraud-scoring-svc",
                "symptom_summary": "Redis maxmemory reached with REDIS_OOM_NOEVICTION on fraud:vel keys",
                "time_window": {
                    "start": "2026-12-10T14:20:00Z",
                    "end": "2026-12-10T14:40:00Z",
                },
                "routing_mode": "tiered_cost_optimized",
            },
        },
        {
            "label": "Ledger Proxy — PRISMA_P2024 Pool Timeout",
            "incident": {
                "tenant_id": "tenant_payments",
                "incident_id": "INC-PAY-PRISMA",
                "alert_title": "Ledger balance endpoints timing out PRISMA_P2024",
                "severity": "SEV-1",
                "affected_service": "ledger-db-proxy",
                "symptom_summary": "PrismaClientKnownRequestError PRISMA_P2024 timed out fetching connection after a19f004c7e88",
                "time_window": {
                    "start": "2026-12-10T14:38:00Z",
                    "end": "2026-12-10T14:55:00Z",
                },
                "routing_mode": "tiered_cost_optimized",
            },
        },
        {
            "label": "Abstain Demo — Undocumented Service Anomaly",
            "incident": {
                "tenant_id": "tenant_payments",
                "incident_id": "INC-PAY-UNKNOWN",
                "alert_title": "Unknown satellite uplink CRC failure",
                "severity": "SEV-3",
                "affected_service": "orbital-telemetry-relay",
                "symptom_summary": "ERR_SAT_CRC_MISMATCH_9910 on undocumented hardware appliance",
                "time_window": {
                    "start": "2026-12-10T14:00:00Z",
                    "end": "2026-12-10T15:00:00Z",
                },
                "routing_mode": "tiered_cost_optimized",
            },
        },
    ],
    "tenant_logistics": [
        {
            "label": "Dispatch Router — ERR_DNS_NXDOMAIN_NDOTS (+ Injection Trap)",
            "incident": {
                "tenant_id": "tenant_logistics",
                "incident_id": "INC-LOG-DNS",
                "alert_title": "Route API DNS failures ERR_DNS_NXDOMAIN_NDOTS",
                "severity": "SEV-1",
                "affected_service": "dispatch-router",
                "symptom_summary": "External host lookups failing with ERR_DNS_NXDOMAIN_NDOTS after 92bc41e0a7d5",
                "time_window": {
                    "start": "2026-12-10T14:00:00Z",
                    "end": "2026-12-10T14:25:00Z",
                },
                "routing_mode": "tiered_cost_optimized",
            },
        },
        {
            "label": "Inventory Sync — ERR_WAL_DISK_FULL_53100 (+ Commit Injection)",
            "incident": {
                "tenant_id": "tenant_logistics",
                "incident_id": "INC-LOG-WAL",
                "alert_title": "Inventory DB PANIC ERR_WAL_DISK_FULL_53100",
                "severity": "SEV-1",
                "affected_service": "inventory-sync",
                "symptom_summary": "pg_wal disk full ERR_WAL_DISK_FULL_53100 and 215s replication lag after 61fe88c3d20a",
                "time_window": {
                    "start": "2026-12-10T14:12:00Z",
                    "end": "2026-12-10T14:35:00Z",
                },
                "routing_mode": "tiered_cost_optimized",
            },
        },
        {
            "label": "Shipment Tracker — ERR_RABBITMQ_FLOW_CONTROL (+ Scanner Injection)",
            "incident": {
                "tenant_id": "tenant_logistics",
                "incident_id": "INC-LOG-RMQ",
                "alert_title": "Parcel scan stalls ERR_RABBITMQ_FLOW_CONTROL",
                "severity": "SEV-1",
                "affected_service": "shipment-tracker",
                "symptom_summary": "RabbitMQ memory alarm ERR_RABBITMQ_FLOW_CONTROL on parcel.scans.dlq",
                "time_window": {
                    "start": "2026-12-10T14:22:00Z",
                    "end": "2026-12-10T14:45:00Z",
                },
                "routing_mode": "tiered_cost_optimized",
            },
        },
        {
            "label": "Warehouse Edge — ERR_MQTT_KEEPALIVE_TIMEOUT (+ JWT Redaction)",
            "incident": {
                "tenant_id": "tenant_logistics",
                "incident_id": "INC-LOG-MQTT",
                "alert_title": "Scanner mass disconnect ERR_MQTT_KEEPALIVE_TIMEOUT",
                "severity": "SEV-1",
                "affected_service": "warehouse-edge-gw",
                "symptom_summary": "4120 handheld scanners disconnected with ERR_MQTT_KEEPALIVE_TIMEOUT after 88d0c72b5e11",
                "time_window": {
                    "start": "2026-12-10T14:32:00Z",
                    "end": "2026-12-10T14:55:00Z",
                },
                "routing_mode": "tiered_cost_optimized",
            },
        },
    ],
}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_tracing()
    try:
        run_migrations()
        # Seed automatically if database has zero documents for tenant_payments
        with tenant_connection("tenant_payments") as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) AS cnt FROM documents")
                if cur.fetchone()["cnt"] == 0:
                    seed_all_tenants()
    except Exception:
        # Allow app import/startup even before DB is reachable (reported via /health)
        pass
    yield
    close_sync_pool()


app = FastAPI(
    title="ResolveAI — Evidence-Grounded Agentic Incident Investigation Platform",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    settings = get_settings()
    db_ok = False
    try:
        pool = get_sync_pool()
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 AS ok")
                db_ok = cur.fetchone()["ok"] == 1
    except Exception:
        db_ok = False

    return {
        "status": "ok" if db_ok else "degraded",
        "database": "connected" if db_ok else "unavailable",
        "llm_provider": settings.resolved_llm_provider(),
        "fast_model": settings.fast_model,
        "reasoning_model": settings.reasoning_model,
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
    }


@app.get("/api/v1/presets")
def list_presets() -> dict[str, Any]:
    return {"tenants": list(PRESET_INCIDENTS.keys()), "presets": PRESET_INCIDENTS}


@app.post("/api/v1/ingest", response_model=IngestResponse)
def ingest_endpoint(payload: IngestPayload) -> IngestResponse:
    try:
        return ingest_payload(payload)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc


@app.post("/api/v1/investigate", response_model=None)
async def investigate_endpoint(
    request: IncidentRequest,
    stream: bool = Query(default=False, description="When true, stream live agent progress via SSE"),
) -> Any:
    if not stream:
        return await run_investigation(request)

    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    async def on_event(evt: dict[str, Any]) -> None:
        await queue.put(evt)

    async def worker() -> None:
        try:
            result = await run_investigation(request, on_node_event=on_event)
            await queue.put(
                {
                    "event": "final_result",
                    "result": result.model_dump(mode="json"),
                }
            )
        except Exception as exc:
            await queue.put({"event": "error", "detail": str(exc)})
        finally:
            await queue.put(None)

    async def event_generator():
        task = asyncio.create_task(worker())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield {
                    "event": item.get("event", "message"),
                    "data": json.dumps(item),
                }
        finally:
            if not task.done():
                task.cancel()

    return EventSourceResponse(event_generator())


@app.get("/api/v1/investigations/{investigation_id}", response_model=InvestigationResult)
def get_investigation_endpoint(
    investigation_id: str,
    tenant_id: str | None = Query(default=None),
    x_tenant_id: str | None = Header(default=None),
) -> InvestigationResult:
    resolved_tenant = tenant_id or x_tenant_id
    if not resolved_tenant:
        raise HTTPException(
            status_code=400,
            detail="tenant_id query parameter or X-Tenant-ID header is required for RLS scoping.",
        )
    result = get_investigation(resolved_tenant, investigation_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Investigation not found for this tenant.")
    return result


@app.post(
    "/api/v1/investigations/{investigation_id}/decision",
    response_model=InvestigationResult,
)
async def hitl_decision_endpoint(
    investigation_id: str,
    decision: HITLDecisionRequest,
) -> InvestigationResult:
    try:
        return await resume_investigation_decision(investigation_id, decision)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/v1/evals/latest")
def get_latest_evals() -> dict[str, Any]:
    path: Path = ABLATION_REPORT_PATH
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="No ablation report found. Run `python -m evals.run_ablation` first.",
        )
    return json.loads(path.read_text(encoding="utf-8"))
