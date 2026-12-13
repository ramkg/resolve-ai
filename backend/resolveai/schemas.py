"""Strict Pydantic v2 Input/Output contracts for ResolveAI."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DocumentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(..., min_length=1, max_length=128)
    doc_type: Literal["runbook", "postmortem", "architecture_note", "sop"] = "runbook"
    service: str = Field(..., min_length=1, max_length=128)
    title: str = Field(..., min_length=1, max_length=256)
    updated_at: datetime
    content_markdown: str = Field(..., min_length=1)


class ServiceLogInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    log_id: str = Field(..., min_length=1, max_length=128)
    service: str = Field(..., min_length=1, max_length=128)
    timestamp: datetime
    level: Literal["DEBUG", "INFO", "WARN", "ERROR", "FATAL"]
    error_code: str | None = None
    trace_id: str | None = None
    message: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class DeploymentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deployment_id: str = Field(..., min_length=1, max_length=128)
    service: str = Field(..., min_length=1, max_length=128)
    commit_sha: str = Field(..., min_length=7, max_length=64)
    deployed_at: datetime
    author: str
    summary: str
    diff_summary: str = ""
    status: Literal["succeeded", "rolled_back", "degraded", "failed"] = "succeeded"


class DBMetricInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric_id: str = Field(..., min_length=1, max_length=128)
    service: str = Field(..., min_length=1, max_length=128)
    recorded_at: datetime
    active_connections: int = Field(..., ge=0)
    max_connections: int = Field(..., ge=1)
    cpu_pct: float = Field(..., ge=0.0, le=100.0)
    lock_wait_ms: float = Field(..., ge=0.0)
    replication_lag_ms: float = Field(..., ge=0.0)
    slow_queries_per_min: int = Field(..., ge=0)
    notes: str = ""


class TelemetryBundle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service_logs: list[ServiceLogInput] = Field(default_factory=list)
    deployments: list[DeploymentInput] = Field(default_factory=list)
    db_metrics: list[DBMetricInput] = Field(default_factory=list)


class IngestPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(..., min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    documents: list[DocumentInput] = Field(default_factory=list)
    telemetry: TelemetryBundle = Field(default_factory=TelemetryBundle)


class IngestResponse(BaseModel):
    tenant_id: str
    documents_ingested: int
    chunks_created: int
    service_logs_ingested: int
    deployments_ingested: int
    db_metrics_ingested: int


class TimeWindow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: datetime
    end: datetime

    @field_validator("end")
    @classmethod
    def validate_end_after_start(cls, value: datetime, info: Any) -> datetime:
        start = info.data.get("start")
        if start is not None and value < start:
            raise ValueError("time_window.end must be >= time_window.start")
        return value


class IncidentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(..., min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    incident_id: str = Field(..., min_length=1, max_length=128)
    alert_title: str = Field(..., min_length=1, max_length=256)
    severity: Literal["SEV-1", "SEV-2", "SEV-3"]
    affected_service: str = Field(..., min_length=1, max_length=128)
    symptom_summary: str = Field(..., min_length=1)
    time_window: TimeWindow
    routing_mode: Literal["tiered_cost_optimized", "frontier_only"] = "tiered_cost_optimized"


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_type: Literal["rag_chunk", "mcp_tool"]
    source_id: str = Field(..., min_length=1)
    tool_name: str | None = None
    verbatim_quote: str = Field(..., min_length=1)
    rerank_score: float | None = Field(default=None, ge=0.0, le=1.0)


class RootCauseSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str
    supporting_citations: list[Citation] = Field(default_factory=list)


class RejectedHypothesis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hypothesis: str
    rejection_evidence: str


class RemediationProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approval_token: str = Field(..., min_length=8)
    action_type: str
    command_preview: str
    risk_level: Literal["low", "medium", "high"]
    requires_human_approval: bool = True
    approval_state: Literal["pending", "approved", "rejected"] = "pending"


class SecuritySummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    indirect_injection_detected: bool = False
    flagged_sources: list[str] = Field(default_factory=list)
    pii_secrets_redacted_count: int = Field(default=0, ge=0)
    ungrounded_claims_stripped: int = Field(default=0, ge=0)


class TrajectoryStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: int = Field(..., ge=1)
    node: str
    model: str
    duration_ms: float = Field(..., ge=0.0)
    detail: str


class RunTelemetry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_latency_ms: float = Field(..., ge=0.0)
    prompt_tokens: int = Field(..., ge=0)
    completion_tokens: int = Field(..., ge=0)
    estimated_cost_usd: float = Field(..., ge=0.0)


class InvestigationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    investigation_id: str
    incident_id: str
    tenant_id: str
    status: Literal[
        "awaiting_human_approval",
        "resolved",
        "rejected_by_human",
        "abstained_insufficient_evidence",
    ]
    stop_reason: Literal[
        "evidence_corroborated",
        "max_steps_reached",
        "insufficient_evidence_abstain",
        "token_budget_exceeded",
    ]
    evidence_confidence: float = Field(..., ge=0.0, le=1.0)
    root_cause: RootCauseSection
    rejected_hypotheses: list[RejectedHypothesis] = Field(default_factory=list)
    proposed_remediation: RemediationProposal | None = None
    security_guardrails: SecuritySummary = Field(default_factory=SecuritySummary)
    agent_trajectory: list[TrajectoryStep] = Field(default_factory=list)
    telemetry: RunTelemetry


class HITLDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(..., min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    approval_token: str = Field(..., min_length=8)
    decision: Literal["approve", "reject"]
    operator_note: str = Field(default="", max_length=2000)
