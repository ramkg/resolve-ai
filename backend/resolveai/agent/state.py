"""Typed LangGraph state definition for the cyclic ResolveAI investigation agent."""

from __future__ import annotations

from typing import Any, Literal, TypedDict


class InvestigationState(TypedDict, total=False):
    # Request metadata
    investigation_id: str
    incident_id: str
    tenant_id: str
    alert_title: str
    severity: Literal["SEV-1", "SEV-2", "SEV-3"]
    affected_service: str
    symptom_summary: str
    time_window_start: str
    time_window_end: str
    routing_mode: Literal["tiered_cost_optimized", "frontier_only"]

    # Ablation / execution configuration
    retrieval_mode: Literal["dense_only", "hybrid_rrf", "hybrid_rrf_rerank"]
    enable_crag: bool
    enable_hitl_interrupt: bool
    max_steps: int
    max_rewrite_attempts: int
    token_budget_limit: int
    crag_relevance_threshold: float
    min_verified_confidence: float

    # Triage & retrieval working memory
    extracted_error_codes: list[str]
    extracted_commit_shas: list[str]
    current_query: str
    query_history: list[str]
    rewrite_attempts: int
    retrieved_chunks: list[dict[str, Any]]
    max_relevance: float
    crag_sufficient: bool
    crag_reason: str

    # MCP correlation evidence
    mcp_logs: list[dict[str, Any]]
    mcp_deployments: list[dict[str, Any]]
    mcp_db_metrics: list[dict[str, Any]]
    mcp_tools_called: list[str]
    rejected_hypotheses: list[dict[str, str]]

    # Security guardrails accounting
    indirect_injection_detected: bool
    flagged_sources: list[str]
    pii_secrets_redacted_count: int
    ungrounded_claims_stripped: int

    # Step & cost accounting
    step_count: int
    start_time_perf: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    trajectory: list[dict[str, Any]]

    # Verification & HITL state
    stop_reason: Literal[
        "evidence_corroborated",
        "max_steps_reached",
        "insufficient_evidence_abstain",
        "token_budget_exceeded",
    ]
    approval_token: str | None
    result: dict[str, Any]
