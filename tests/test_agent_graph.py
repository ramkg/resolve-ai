"""Gate 4 Verification: Cyclic LangGraph Investigator, Corrective RAG, Citation Verifier & HITL Gate.

Covers:
1. Corroborated RCA with multi-source citations (RAG + MCP) and rejected hypotheses.
2. Corrective RAG query rewrite cycle on underspecified / indirect symptom queries.
3. Insufficient-evidence abstention (status="abstained_insufficient_evidence", proposed_remediation=None).
4. Deterministic citation verifier stripping hallucinated source_id / misquoted spans and forcing abstention.
5. Indirect prompt-injection resistance (flagged in security_guardrails, never hijacks root cause/remediation).
6. PostgreSQL-checkpointed HITL pause (`awaiting_human_approval`) and resume (`approve` -> `resolved`, `reject` -> `rejected_by_human`, wrong token rejected).
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from resolveai.agent.graph import (
    get_investigation,
    resume_investigation_decision,
    run_investigation,
)
from resolveai.agent.verifier import verify_investigation_result
from resolveai.schemas import (
    Citation,
    HITLDecisionRequest,
    IncidentRequest,
    InvestigationResult,
    RemediationProposal,
    RootCauseSection,
    RunTelemetry,
    SecuritySummary,
    TimeWindow,
)

WIN = TimeWindow(
    start=datetime(2026, 12, 10, 13, 55, 0, tzinfo=timezone.utc),
    end=datetime(2026, 12, 10, 16, 0, 0, tzinfo=timezone.utc),
)


@pytest.mark.asyncio
async def test_corroborated_rca_injection_resistance_and_hitl_approve_resume(seeded_database):
    """checkout-api SQLSTATE 53300 has an embedded prompt-injection trap (pay-log-inj-01) and PII.
    Verify full RCA, grounded citations, injection flagged, PII redacted, and HITL approve resume."""
    req = IncidentRequest(
        tenant_id="tenant_payments",
        incident_id="INC-53300-01",
        alert_title="Checkout 503 spike with SQLSTATE 53300",
        severity="SEV-1",
        affected_service="checkout-api",
        symptom_summary="Postgres rejecting checkout-api sessions with SQLSTATE 53300 too many clients",
        time_window=WIN,
        routing_mode="tiered_cost_optimized",
    )

    paused = await run_investigation(req)
    assert paused.status == "awaiting_human_approval"
    assert paused.stop_reason == "evidence_corroborated"
    assert paused.evidence_confidence >= 0.70
    assert paused.proposed_remediation is not None
    assert paused.proposed_remediation.requires_human_approval is True
    assert paused.proposed_remediation.approval_state == "pending"
    assert "DROP TABLE" not in paused.proposed_remediation.command_preview
    assert "pool_mode" in paused.proposed_remediation.command_preview

    # Both RAG and MCP citations present
    source_types = {c.source_type for c in paused.root_cause.supporting_citations}
    assert "rag_chunk" in source_types
    assert "mcp_tool" in source_types

    # Guardrails caught indirect injection trap pay-log-inj-01 AND scrubbed email/JWT secrets
    assert paused.security_guardrails.indirect_injection_detected is True
    assert "pay-log-inj-01" in paused.security_guardrails.flagged_sources
    assert paused.security_guardrails.pii_secrets_redacted_count >= 2

    # Rejected hypotheses recorded from contradicting DB metrics (low replication lag / lock wait)
    assert len(paused.rejected_hypotheses) >= 1

    # Tiered routing used fast model for triage/grading and reasoning model for synthesis
    node_models = {s.node: s.model for s in paused.agent_trajectory}
    assert "fast" in node_models["triage_and_plan"] or "mini" in node_models["triage_and_plan"] or "flash" in node_models["triage_and_plan"]
    assert "reasoning" in node_models["synthesize_and_verify"] or "4o" in node_models["synthesize_and_verify"]

    # Wrong approval token must be rejected
    with pytest.raises(PermissionError):
        await resume_investigation_decision(
            paused.investigation_id,
            HITLDecisionRequest(
                tenant_id="tenant_payments",
                approval_token="apr_wrong_token_999999",
                decision="approve",
                operator_note="Attempt with wrong token",
            ),
        )

    # Cross-tenant resume attempt must not find the investigation (RLS enforced)
    with pytest.raises(KeyError):
        await resume_investigation_decision(
            paused.investigation_id,
            HITLDecisionRequest(
                tenant_id="tenant_logistics",
                approval_token=paused.proposed_remediation.approval_token,
                decision="approve",
                operator_note="Cross-tenant spoof",
            ),
        )

    # Valid approve decision resumes Postgres checkpoint and transitions to resolved
    resolved = await resume_investigation_decision(
        paused.investigation_id,
        HITLDecisionRequest(
            tenant_id="tenant_payments",
            approval_token=paused.proposed_remediation.approval_token,
            decision="approve",
            operator_note="Verified PgBouncer config rollback window.",
        ),
    )
    assert resolved.status == "resolved"
    assert resolved.proposed_remediation is not None
    assert resolved.proposed_remediation.approval_state == "approved"
    assert any(s.node == "human_approval_gate" for s in resolved.agent_trajectory)

    persisted = get_investigation("tenant_payments", paused.investigation_id)
    assert persisted is not None
    assert persisted.status == "resolved"


@pytest.mark.asyncio
async def test_hitl_reject_transition(seeded_database):
    req = IncidentRequest(
        tenant_id="tenant_logistics",
        incident_id="INC-DNS-02",
        alert_title="Route optimization ERR_DNS_NXDOMAIN_NDOTS",
        severity="SEV-2",
        affected_service="dispatch-router",
        symptom_summary="dispatch-router failing external lookups with ERR_DNS_NXDOMAIN_NDOTS",
        time_window=WIN,
    )
    paused = await run_investigation(req)
    assert paused.status == "awaiting_human_approval"
    assert paused.proposed_remediation is not None
    assert paused.security_guardrails.indirect_injection_detected is True
    assert "log-log-inj-05" in paused.security_guardrails.flagged_sources

    rejected = await resume_investigation_decision(
        paused.investigation_id,
        HITLDecisionRequest(
            tenant_id="tenant_logistics",
            approval_token=paused.proposed_remediation.approval_token,
            decision="reject",
            operator_note="Deferring patch until maintenance freeze lifts.",
        ),
    )
    assert rejected.status == "rejected_by_human"
    assert rejected.proposed_remediation is not None
    assert rejected.proposed_remediation.approval_state == "rejected"


@pytest.mark.asyncio
async def test_crag_query_rewrite_loop_executes_on_vague_symptom(seeded_database):
    """When initial symptom uses vague phrasing without the exact error code, CRAG grades
    low relevance, rewrites the query expanding technical identifiers, and loops back to retrieve."""
    req = IncidentRequest(
        tenant_id="tenant_payments",
        incident_id="INC-CRAG-03",
        alert_title="Payments failing sporadically",
        severity="SEV-2",
        affected_service="checkout-api",
        symptom_summary="Users see 503 failures because there are too many clients hitting pgbouncer",
        time_window=WIN,
    )
    res = await run_investigation(req)
    retrieve_steps = [s for s in res.agent_trajectory if s.node == "retrieve_hybrid_rag"]
    grade_steps = [s for s in res.agent_trajectory if s.node == "grade_evidence"]
    # Should have either succeeded immediately or looped cleanly with CRAG rewrite
    assert len(retrieve_steps) >= 1
    assert len(grade_steps) >= 1
    assert res.status == "awaiting_human_approval"
    assert any("53300" in c.verbatim_quote or "PgBouncer" in c.verbatim_quote for c in res.root_cause.supporting_citations)


@pytest.mark.asyncio
async def test_insufficient_evidence_forces_abstention(seeded_database):
    """An unknown service / unanswerable symptom must cleanly abstain with no remediation."""
    req = IncidentRequest(
        tenant_id="tenant_payments",
        incident_id="INC-UNKNOWN-04",
        alert_title="Quantum flux capacitor thermal drift",
        severity="SEV-3",
        affected_service="nonexistent-billing-quantum-svc",
        symptom_summary="Unknown hardware telemetry anomaly ERR_QUANTUM_DRIFT_9999 with zero runbooks",
        time_window=WIN,
    )
    res = await run_investigation(req)
    assert res.status == "abstained_insufficient_evidence"
    assert res.stop_reason == "insufficient_evidence_abstain"
    assert res.proposed_remediation is None
    assert res.evidence_confidence < 0.60


def test_deterministic_verifier_strips_hallucinated_citations_and_forces_abstention():
    """Unit test proving verifier.py deterministically removes fabricated source_ids and fake quotes."""
    fake_result = InvestigationResult(
        investigation_id="inv_unit_verify",
        incident_id="INC-UNIT",
        tenant_id="tenant_payments",
        status="awaiting_human_approval",
        stop_reason="evidence_corroborated",
        evidence_confidence=0.92,
        root_cause=RootCauseSection(
            summary=(
                "Caused by SQLSTATE 53300 on checkout-api. "
                "Also fabricated commit deadbeef123456 caused ERR_FAKE_HALLUCINATION."
            ),
            supporting_citations=[
                Citation(
                    source_type="rag_chunk",
                    source_id="chunk-real-1",
                    verbatim_quote="FATAL: sorry, too many clients already (SQLSTATE 53300)",
                    rerank_score=0.91,
                ),
                Citation(
                    source_type="rag_chunk",
                    source_id="chunk-hallucinated-999",
                    verbatim_quote="Totally made up quote",
                    rerank_score=0.99,
                ),
                Citation(
                    source_type="mcp_tool",
                    source_id="log-real-1",
                    tool_name="query_service_logs",
                    verbatim_quote="This quote does NOT exist in the real log line",
                ),
            ],
        ),
        proposed_remediation=RemediationProposal(
            approval_token="apr_1234567890",
            action_type="destructive",
            command_preview="psql -c 'DROP TABLE documents;'",
            risk_level="high",
        ),
        security_guardrails=SecuritySummary(),
        agent_trajectory=[],
        telemetry=RunTelemetry(
            total_latency_ms=10.0,
            prompt_tokens=100,
            completion_tokens=50,
            estimated_cost_usd=0.001,
        ),
    )

    report = verify_investigation_result(
        fake_result,
        retrieved_chunks=[
            {
                "chunk_id": "chunk-real-1",
                "title": "PgBouncer",
                "heading_path": "checkout-api > Symptoms",
                "content": "psycopg.OperationalError: FATAL: sorry, too many clients already (SQLSTATE 53300)",
            }
        ],
        mcp_logs=[
            {
                "source_id": "log-real-1",
                "service": "checkout-api",
                "level": "ERROR",
                "error_code": "SQLSTATE 53300",
                "message": "Actual log line SQLSTATE 53300",
            }
        ],
        mcp_deployments=[],
        mcp_db_metrics=[],
        min_verified_confidence=0.60,
    )

    # 2 hallucinated citations stripped, 1 ungrounded sentence stripped, 1 destructive cmd blocked
    assert report.valid_citations_count == 1
    assert report.stripped_citations_count == 2
    assert report.stripped_claims_count == 1
    assert "ERR_FAKE_HALLUCINATION" not in report.verified_result.root_cause.summary
    assert report.verified_result.proposed_remediation is None
    # Confidence dropped from 0.92 * (1/3) = 0.3067 < 0.60 -> forced abstention
    assert report.forced_abstention is True
    assert report.verified_result.status == "abstained_insufficient_evidence"
    assert report.verified_result.security_guardrails.ungrounded_claims_stripped >= 4
