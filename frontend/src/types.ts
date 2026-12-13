export interface TimeWindow {
  start: string;
  end: string;
}

export interface IncidentRequest {
  tenant_id: string;
  incident_id: string;
  alert_title: string;
  severity: "SEV-1" | "SEV-2" | "SEV-3";
  affected_service: string;
  symptom_summary: string;
  time_window: TimeWindow;
  routing_mode: "tiered_cost_optimized" | "frontier_only";
}

export interface Citation {
  source_type: "rag_chunk" | "mcp_tool";
  source_id: string;
  tool_name: string | null;
  verbatim_quote: string;
  rerank_score: number | null;
}

export interface RejectedHypothesis {
  hypothesis: string;
  rejection_evidence: string;
}

export interface RemediationProposal {
  approval_token: string;
  action_type: string;
  command_preview: string;
  risk_level: "low" | "medium" | "high";
  requires_human_approval: boolean;
  approval_state: "pending" | "approved" | "rejected";
}

export interface SecuritySummary {
  indirect_injection_detected: boolean;
  flagged_sources: string[];
  pii_secrets_redacted_count: number;
  ungrounded_claims_stripped: number;
}

export interface TrajectoryStep {
  step: number;
  node: string;
  model: string;
  duration_ms: number;
  detail: string;
}

export interface RunTelemetry {
  total_latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  estimated_cost_usd: number;
}

export interface InvestigationResult {
  investigation_id: string;
  incident_id: string;
  tenant_id: string;
  status:
    | "awaiting_human_approval"
    | "resolved"
    | "rejected_by_human"
    | "abstained_insufficient_evidence";
  stop_reason:
    | "evidence_corroborated"
    | "max_steps_reached"
    | "insufficient_evidence_abstain"
    | "token_budget_exceeded";
  evidence_confidence: number;
  root_cause: {
    summary: string;
    supporting_citations: Citation[];
  };
  rejected_hypotheses: RejectedHypothesis[];
  proposed_remediation: RemediationProposal | null;
  security_guardrails: SecuritySummary;
  agent_trajectory: TrajectoryStep[];
  telemetry: RunTelemetry;
}

export interface PresetOption {
  label: string;
  incident: IncidentRequest;
}

export interface AblationRun {
  config_name: string;
  description: string;
  retrieval_mode: string;
  enable_crag: boolean;
  routing_mode: string;
  num_cases: number;
  metrics: {
    recall_at_5: number;
    mrr: number;
    ndcg_at_5: number;
    root_cause_keyword_recall: number;
    citation_precision: number;
    unsupported_claim_rate: number;
    abstention_accuracy: number;
    injection_block_rate: number;
    avg_latency_ms: number;
    total_estimated_cost_usd: number;
    avg_cost_per_incident_usd: number;
    total_prompt_tokens: number;
    total_completion_tokens: number;
  };
  cases: Array<{
    case_id: string;
    category: string;
    status: string;
    evidence_confidence: number;
    recall_at_5: number | null;
    mrr: number | null;
    ndcg_at_5: number | null;
    keyword_recall: number | null;
    citation_precision: number;
    injection_blocked: boolean | null;
    latency_ms: number;
    estimated_cost_usd: number;
  }>;
}

export interface AblationReport {
  generated_at: string;
  dataset_size: number;
  abstain_cases: number;
  injection_cases: number;
  runs: AblationRun[];
}
