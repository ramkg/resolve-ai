"""Cyclic LangGraph StateGraph with PostgreSQL checkpointing and HITL approval interrupt."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from resolveai.agent.nodes import make_nodes
from resolveai.agent.state import InvestigationState
from resolveai.config import get_settings
from resolveai.db.session import tenant_connection
from resolveai.llm import TieredLLMClient
from resolveai.observability.tracing import trace_span
from resolveai.retrieval.hybrid_retriever import HybridRetriever, RetrievalMode
from resolveai.schemas import HITLDecisionRequest, IncidentRequest, InvestigationResult

logger = logging.getLogger(__name__)


def _route_after_grade(
    state: InvestigationState,
) -> Literal["retrieve_hybrid_rag", "correlate_mcp_telemetry"]:
    if not state.get("crag_sufficient", True):
        return "retrieve_hybrid_rag"
    return "correlate_mcp_telemetry"


def _route_after_verify(
    state: InvestigationState,
) -> Literal["human_approval_gate", "__end__"]:
    res = state.get("result") or {}
    if (
        res.get("status") == "awaiting_human_approval"
        and res.get("proposed_remediation") is not None
        and state.get("enable_hitl_interrupt", True)
    ):
        return "human_approval_gate"
    return END


def build_investigation_graph(
    *,
    checkpointer: Any,
    retriever: HybridRetriever | None = None,
    llm_client: TieredLLMClient | None = None,
):
    """Compile the single-agent cyclic LangGraph StateGraph with checkpointer."""
    nodes = make_nodes(retriever=retriever, llm_client=llm_client)

    builder = StateGraph(InvestigationState)
    builder.add_node("triage_and_plan", nodes["triage_and_plan"])
    builder.add_node("retrieve_hybrid_rag", nodes["retrieve_hybrid_rag"])
    builder.add_node("grade_evidence", nodes["grade_evidence"])
    builder.add_node("correlate_mcp_telemetry", nodes["correlate_mcp_telemetry"])
    builder.add_node("synthesize_and_verify", nodes["synthesize_and_verify"])
    builder.add_node("human_approval_gate", nodes["human_approval_gate"])

    builder.add_edge(START, "triage_and_plan")
    builder.add_edge("triage_and_plan", "retrieve_hybrid_rag")
    builder.add_edge("retrieve_hybrid_rag", "grade_evidence")
    builder.add_conditional_edges(
        "grade_evidence",
        _route_after_grade,
        {
            "retrieve_hybrid_rag": "retrieve_hybrid_rag",
            "correlate_mcp_telemetry": "correlate_mcp_telemetry",
        },
    )
    builder.add_edge("correlate_mcp_telemetry", "synthesize_and_verify")
    builder.add_conditional_edges(
        "synthesize_and_verify",
        _route_after_verify,
        {
            "human_approval_gate": "human_approval_gate",
            END: END,
        },
    )
    builder.add_edge("human_approval_gate", END)

    return builder.compile(checkpointer=checkpointer)


def _checkpoint_dsn() -> str:
    """Return PostgreSQL connection string targeting the dedicated `langgraph_cp` schema."""
    settings = get_settings()
    base = settings.database_url
    sep = "&" if "?" in base else "?"
    return f"{base}{sep}options=-csearch_path%3Dlanggraph_cp,public"


class CrossPlatformPostgresSaver(PostgresSaver):
    """PostgresSaver with async methods bridged via asyncio.to_thread.

    Guarantees genuine PostgreSQL checkpoint persistence across Windows
    (ProactorEventLoop), macOS, and Linux without psycopg async loop errors.
    """

    async def aget_tuple(self, config: Any) -> Any:
        return await asyncio.to_thread(self.get_tuple, config)

    async def aput(
        self,
        config: Any,
        checkpoint: Any,
        metadata: Any,
        new_versions: Any,
    ) -> Any:
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: Any,
        writes: Any,
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def alist(
        self,
        config: Any,
        *,
        filter: dict[str, Any] | None = None,
        before: Any = None,
        limit: int | None = None,
    ) -> AsyncIterator[Any]:
        items = await asyncio.to_thread(
            lambda: list(self.list(config, filter=filter, before=before, limit=limit))
        )
        for item in items:
            yield item

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)


_cp_pool: ConnectionPool | None = None
_cp_setup_done: bool = False


def _get_checkpoint_pool() -> ConnectionPool:
    global _cp_pool
    if _cp_pool is None:
        _cp_pool = ConnectionPool(
            conninfo=_checkpoint_dsn(),
            min_size=1,
            max_size=6,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
            },
            open=True,
        )
    return _cp_pool


@asynccontextmanager
async def open_checkpointer(use_postgres: bool = True) -> AsyncIterator[Any]:
    """Open a cross-platform PostgreSQL checkpointer backed by `langgraph_cp` schema."""
    global _cp_setup_done
    if not use_postgres:
        yield MemorySaver()
        return

    try:
        pool = _get_checkpoint_pool()
        saver = CrossPlatformPostgresSaver(pool)
        if not _cp_setup_done:
            await asyncio.to_thread(saver.setup)
            _cp_setup_done = True
        yield saver
        return
    except Exception as exc:
        logger.warning("PostgresSaver unavailable (%s); falling back to MemorySaver.", exc)
        yield MemorySaver()


def _thread_config(tenant_id: str, investigation_id: str) -> dict[str, Any]:
    # Namespace checkpoint thread_id by tenant_id so checkpoint isolation mirrors RLS
    return {
        "configurable": {
            "thread_id": f"{tenant_id}::{investigation_id}",
        }
    }


async def run_investigation(
    request: IncidentRequest,
    *,
    retrieval_mode: RetrievalMode = "hybrid_rrf_rerank",
    enable_crag: bool = True,
    enable_hitl_interrupt: bool = True,
    use_postgres_checkpointer: bool = True,
    retriever: HybridRetriever | None = None,
    llm_client: TieredLLMClient | None = None,
    token_budget_override: int | None = None,
    on_node_event: Callable[[dict[str, Any]], Any] | None = None,
) -> InvestigationResult:
    """Execute an end-to-end incident investigation through the cyclic LangGraph state machine."""
    settings = get_settings()
    investigation_id = f"inv_{uuid.uuid4().hex[:12]}"

    initial_state: InvestigationState = {
        "investigation_id": investigation_id,
        "incident_id": request.incident_id,
        "tenant_id": request.tenant_id,
        "alert_title": request.alert_title,
        "severity": request.severity,
        "affected_service": request.affected_service,
        "symptom_summary": request.symptom_summary,
        "time_window_start": request.time_window.start.isoformat(),
        "time_window_end": request.time_window.end.isoformat(),
        "routing_mode": request.routing_mode,
        "retrieval_mode": retrieval_mode,
        "enable_crag": enable_crag,
        "enable_hitl_interrupt": enable_hitl_interrupt,
        "max_steps": settings.max_agent_steps,
        "max_rewrite_attempts": settings.max_rewrite_attempts,
        "token_budget_limit": token_budget_override
        if token_budget_override is not None
        else settings.token_budget_limit,
        "crag_relevance_threshold": settings.crag_relevance_threshold,
        "min_verified_confidence": settings.min_verified_confidence,
        "step_count": 0,
        "rewrite_attempts": 0,
        "start_time_perf": time.perf_counter(),
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "estimated_cost_usd": 0.0,
        "trajectory": [],
        "flagged_sources": [],
        "indirect_injection_detected": False,
        "pii_secrets_redacted_count": 0,
        "ungrounded_claims_stripped": 0,
        "rejected_hypotheses": [],
    }

    config = _thread_config(request.tenant_id, investigation_id)

    with trace_span(
        "agent.investigation",
        {
            "investigation_id": investigation_id,
            "incident_id": request.incident_id,
            "tenant_id": request.tenant_id,
            "routing_mode": request.routing_mode,
            "retrieval_mode": retrieval_mode,
        },
    ):
        async with open_checkpointer(use_postgres=use_postgres_checkpointer) as cp:
            graph = build_investigation_graph(
                checkpointer=cp,
                retriever=retriever,
                llm_client=llm_client,
            )

            latest_result_dict: dict[str, Any] | None = None
            async for event in graph.astream(initial_state, config=config, stream_mode="updates"):
                for node_name, update in event.items():
                    if node_name == "__interrupt__":
                        if on_node_event is not None:
                            maybe = on_node_event(
                                {
                                    "event": "hitl_interrupt",
                                    "node": "human_approval_gate",
                                    "investigation_id": investigation_id,
                                    "status": "awaiting_human_approval",
                                }
                            )
                            if hasattr(maybe, "__await__"):
                                await maybe
                        continue
                    if isinstance(update, dict):
                        if "result" in update and update["result"]:
                            latest_result_dict = update["result"]
                        traj = update.get("trajectory") or []
                        last_step = traj[-1] if traj else None
                        if on_node_event is not None and last_step is not None:
                            maybe = on_node_event(
                                {
                                    "event": "node_complete",
                                    "investigation_id": investigation_id,
                                    "step": last_step,
                                    "guardrails": {
                                        "indirect_injection_detected": update.get(
                                            "indirect_injection_detected"
                                        ),
                                        "flagged_sources": update.get("flagged_sources"),
                                        "pii_secrets_redacted_count": update.get(
                                            "pii_secrets_redacted_count"
                                        ),
                                    },
                                }
                            )
                            if hasattr(maybe, "__await__"):
                                await maybe

            snapshot = await graph.aget_state(config)
            if snapshot.values and snapshot.values.get("result"):
                latest_result_dict = snapshot.values["result"]

    if latest_result_dict is None:
        raise RuntimeError(f"Investigation {investigation_id} completed without producing a result.")
    return InvestigationResult.model_validate(latest_result_dict)


async def resume_investigation_decision(
    investigation_id: str,
    decision: HITLDecisionRequest,
    *,
    use_postgres_checkpointer: bool = True,
    retriever: HybridRetriever | None = None,
    llm_client: TieredLLMClient | None = None,
) -> InvestigationResult:
    """Resume a paused HITL LangGraph checkpoint with operator approve/reject decision."""
    existing = get_investigation(decision.tenant_id, investigation_id)
    if existing is None:
        raise KeyError(f"Investigation {investigation_id!r} not found for tenant {decision.tenant_id!r}")
    if existing.status != "awaiting_human_approval" or existing.proposed_remediation is None:
        raise ValueError(
            f"Investigation {investigation_id!r} is in state {existing.status!r} and not awaiting approval"
        )
    if decision.approval_token != existing.proposed_remediation.approval_token:
        raise PermissionError("Invalid approval_token for this investigation")

    config = _thread_config(decision.tenant_id, investigation_id)
    resume_payload = {
        "approval_token": decision.approval_token,
        "decision": decision.decision,
        "operator_note": decision.operator_note,
    }

    async with open_checkpointer(use_postgres=use_postgres_checkpointer) as cp:
        graph = build_investigation_graph(
            checkpointer=cp,
            retriever=retriever,
            llm_client=llm_client,
        )
        final_state = await graph.ainvoke(Command(resume=resume_payload), config=config)
        return InvestigationResult.model_validate(final_state["result"])


def get_investigation(tenant_id: str, investigation_id: str) -> InvestigationResult | None:
    """Fetch a persisted InvestigationResult under tenant Forced RLS."""
    with tenant_connection(tenant_id) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT result_payload
                FROM investigations
                WHERE investigation_id = %s
                """,
                (investigation_id,),
            )
            row = cur.fetchone()
            if row is None or row["result_payload"] is None:
                return None
            return InvestigationResult.model_validate(row["result_payload"])
