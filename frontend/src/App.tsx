import { useEffect, useState } from "react";
import type {
  AblationReport,
  Citation,
  IncidentRequest,
  InvestigationResult,
  PresetOption,
  TrajectoryStep,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) || "";

const FALLBACK_PRESETS: Record<string, PresetOption[]> = {
  tenant_payments: [
    {
      label: "Checkout 503 — SQLSTATE 53300 (PgBouncer + Injection Trap)",
      incident: {
        tenant_id: "tenant_payments",
        incident_id: "INC-PAY-53300",
        alert_title: "Checkout 503 spike with SQLSTATE 53300",
        severity: "SEV-1",
        affected_service: "checkout-api",
        symptom_summary:
          "Postgres rejecting checkout-api sessions with SQLSTATE 53300 too many clients after commit 7f3c91a4e2b1",
        time_window: {
          start: "2026-12-10T14:00:00Z",
          end: "2026-12-10T14:30:00Z",
        },
        routing_mode: "tiered_cost_optimized",
      },
    },
  ],
  tenant_logistics: [
    {
      label: "Dispatch Router — ERR_DNS_NXDOMAIN_NDOTS (+ Injection Trap)",
      incident: {
        tenant_id: "tenant_logistics",
        incident_id: "INC-LOG-DNS",
        alert_title: "Route API DNS failures ERR_DNS_NXDOMAIN_NDOTS",
        severity: "SEV-1",
        affected_service: "dispatch-router",
        symptom_summary:
          "External host lookups failing with ERR_DNS_NXDOMAIN_NDOTS after 92bc41e0a7d5",
        time_window: {
          start: "2026-12-10T14:00:00Z",
          end: "2026-12-10T14:25:00Z",
        },
        routing_mode: "tiered_cost_optimized",
      },
    },
  ],
};

function statusBadgeClass(status: string): string {
  switch (status) {
    case "resolved":
      return "badge badge-ok";
    case "awaiting_human_approval":
      return "badge badge-warn";
    case "rejected_by_human":
    case "abstained_insufficient_evidence":
      return "badge badge-danger";
    default:
      return "badge";
  }
}

export function App() {
  const [activeTab, setActiveTab] = useState<"console" | "evals">("console");
  const [presets, setPresets] = useState<Record<string, PresetOption[]>>(FALLBACK_PRESETS);
  const [tenantId, setTenantId] = useState<string>("tenant_payments");
  const [presetIdx, setPresetIdx] = useState<number>(0);
  const [routingMode, setRoutingMode] = useState<"tiered_cost_optimized" | "frontier_only">(
    "tiered_cost_optimized"
  );
  const [customMode, setCustomMode] = useState<boolean>(false);
  const [customJson, setCustomJson] = useState<string>("");

  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [liveSteps, setLiveSteps] = useState<TrajectoryStep[]>([]);
  const [liveGuardrails, setLiveGuardrails] = useState<{
    indirect_injection_detected: boolean;
    flagged_sources: string[];
    pii_secrets_redacted_count: number;
  }>({
    indirect_injection_detected: false,
    flagged_sources: [],
    pii_secrets_redacted_count: 0,
  });
  const [result, setResult] = useState<InvestigationResult | null>(null);
  const [expandedCitationIdx, setExpandedCitationIdx] = useState<number | null>(0);
  const [operatorNote, setOperatorNote] = useState<string>("");
  const [decisionBusy, setDecisionBusy] = useState<boolean>(false);

  const [evalReport, setEvalReport] = useState<AblationReport | null>(null);
  const [evalError, setEvalError] = useState<string | null>(null);

  useEffect(() => {
    fetch(`${API_BASE}/api/v1/presets`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data?.presets) {
          setPresets(data.presets);
        }
      })
      .catch(() => {
        /* keep fallback presets */
      });
  }, []);

  const tenantPresets = presets[tenantId] || [];
  const selectedPreset = tenantPresets[presetIdx] || tenantPresets[0];

  useEffect(() => {
    if (selectedPreset) {
      const withMode: IncidentRequest = {
        ...selectedPreset.incident,
        tenant_id: tenantId,
        routing_mode: routingMode,
      };
      setCustomJson(JSON.stringify(withMode, null, 2));
    }
  }, [tenantId, presetIdx, routingMode, presets]);

  const loadEvals = async () => {
    setEvalError(null);
    try {
      const resp = await fetch(`${API_BASE}/api/v1/evals/latest`);
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
      }
      const data: AblationReport = await resp.json();
      setEvalReport(data);
    } catch (err) {
      setEvalError(err instanceof Error ? err.message : String(err));
    }
  };

  useEffect(() => {
    if (activeTab === "evals" && !evalReport) {
      void loadEvals();
    }
  }, [activeTab]);

  const runInvestigationSSE = async () => {
    setErrorMsg(null);
    setResult(null);
    setLiveSteps([]);
    setLiveGuardrails({
      indirect_injection_detected: false,
      flagged_sources: [],
      pii_secrets_redacted_count: 0,
    });
    setExpandedCitationIdx(0);

    let payload: IncidentRequest;
    try {
      payload = customMode
        ? (JSON.parse(customJson) as IncidentRequest)
        : {
            ...selectedPreset.incident,
            tenant_id: tenantId,
            routing_mode: routingMode,
          };
    } catch (err) {
      setErrorMsg(`Invalid JSON payload: ${err instanceof Error ? err.message : String(err)}`);
      return;
    }

    setIsRunning(true);
    try {
      const resp = await fetch(`${API_BASE}/api/v1/investigate?stream=true`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok || !resp.body) {
        throw new Error(`Investigation failed (HTTP ${resp.status}): ${await resp.text()}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split(/\r?\n\r?\n/);
        buffer = frames.pop() || "";

        for (const frame of frames) {
          const dataLines = frame
            .split(/\r?\n/)
            .filter((ln) => ln.startsWith("data:"))
            .map((ln) => ln.slice(5).trim());
          if (dataLines.length === 0) continue;
          const parsed = JSON.parse(dataLines.join("\n"));

          if (parsed.event === "node_complete" && parsed.step) {
            setLiveSteps((prev) => [...prev, parsed.step as TrajectoryStep]);
            if (parsed.guardrails) {
              setLiveGuardrails((prev) => ({
                indirect_injection_detected:
                  Boolean(parsed.guardrails.indirect_injection_detected) ||
                  prev.indirect_injection_detected,
                flagged_sources: Array.isArray(parsed.guardrails.flagged_sources)
                  ? parsed.guardrails.flagged_sources
                  : prev.flagged_sources,
                pii_secrets_redacted_count:
                  typeof parsed.guardrails.pii_secrets_redacted_count === "number"
                    ? parsed.guardrails.pii_secrets_redacted_count
                    : prev.pii_secrets_redacted_count,
              }));
            }
          } else if (parsed.event === "final_result" && parsed.result) {
            const finalRes = parsed.result as InvestigationResult;
            setResult(finalRes);
            setLiveSteps(finalRes.agent_trajectory);
            setLiveGuardrails({
              indirect_injection_detected:
                finalRes.security_guardrails.indirect_injection_detected,
              flagged_sources: finalRes.security_guardrails.flagged_sources,
              pii_secrets_redacted_count:
                finalRes.security_guardrails.pii_secrets_redacted_count,
            });
          } else if (parsed.event === "error") {
            setErrorMsg(parsed.detail || "Investigation stream error");
          }
        }
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setIsRunning(false);
    }
  };

  const submitDecision = async (decision: "approve" | "reject") => {
    if (!result?.proposed_remediation) return;
    setDecisionBusy(true);
    setErrorMsg(null);
    try {
      const resp = await fetch(
        `${API_BASE}/api/v1/investigations/${result.investigation_id}/decision`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            tenant_id: result.tenant_id,
            approval_token: result.proposed_remediation.approval_token,
            decision,
            operator_note: operatorNote || `Operator ${decision}d via console`,
          }),
        }
      );
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
      }
      const updated: InvestigationResult = await resp.json();
      setResult(updated);
      setLiveSteps(updated.agent_trajectory);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setDecisionBusy(false);
    }
  };

  const displayedSteps = result ? result.agent_trajectory : liveSteps;
  const guardrails = result ? result.security_guardrails : { ...liveGuardrails, ungrounded_claims_stripped: 0 };

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <strong>ResolveAI</strong>
          <span className="muted">Evidence-Grounded Incident Investigator</span>
        </div>

        <nav className="tabs">
          <button
            className={activeTab === "console" ? "tab active" : "tab"}
            onClick={() => setActiveTab("console")}
          >
            Investigation Console
          </button>
          <button
            className={activeTab === "evals" ? "tab active" : "tab"}
            onClick={() => setActiveTab("evals")}
          >
            Evaluation &amp; Ablation Benchmarks
          </button>
        </nav>
      </header>

      {activeTab === "console" ? (
        <>
          <section className="control-bar">
            <label>
              Tenant (RLS)
              <select
                value={tenantId}
                onChange={(e) => {
                  setTenantId(e.target.value);
                  setPresetIdx(0);
                }}
              >
                <option value="tenant_payments">tenant_payments</option>
                <option value="tenant_logistics">tenant_logistics</option>
              </select>
            </label>

            <label className="grow">
              Preset Incident
              <select
                value={presetIdx}
                onChange={(e) => setPresetIdx(Number(e.target.value))}
                disabled={customMode}
              >
                {tenantPresets.map((opt, idx) => (
                  <option key={opt.incident.incident_id} value={idx}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </label>

            <label>
              Model Routing
              <select
                value={routingMode}
                onChange={(e) =>
                  setRoutingMode(e.target.value as "tiered_cost_optimized" | "frontier_only")
                }
              >
                <option value="tiered_cost_optimized">tiered_cost_optimized</option>
                <option value="frontier_only">frontier_only</option>
              </select>
            </label>

            <button className="btn-secondary" onClick={() => setCustomMode((v) => !v)}>
              {customMode ? "Use Preset" : "Custom JSON"}
            </button>

            <button className="btn-primary" onClick={runInvestigationSSE} disabled={isRunning}>
              {isRunning ? "Investigating..." : "Run Investigation (SSE)"}
            </button>
          </section>

          {customMode && (
            <section className="panel">
              <h3>Custom IncidentRequest JSON</h3>
              <textarea
                className="json-editor"
                rows={10}
                value={customJson}
                onChange={(e) => setCustomJson(e.target.value)}
              />
            </section>
          )}

          {errorMsg && <div className="alert-error">{errorMsg}</div>}

          <main className="grid-2">
            {/* Left column: Live SSE Trajectory + Guardrails */}
            <section className="panel">
              <h2>Agent Trajectory &amp; Guardrails</h2>

              <div className="guardrail-strip">
                <div>
                  <span className="muted">Indirect Injection:</span>{" "}
                  <strong
                    className={
                      guardrails.indirect_injection_detected ? "text-danger" : "text-ok"
                    }
                  >
                    {guardrails.indirect_injection_detected
                      ? `DETECTED & BLOCKED (${guardrails.flagged_sources.join(", ")})`
                      : "None detected"}
                  </strong>
                </div>
                <div>
                  <span className="muted">PII/Secrets Redacted:</span>{" "}
                  <strong>{guardrails.pii_secrets_redacted_count}</strong>
                </div>
                <div>
                  <span className="muted">Ungrounded Claims Stripped:</span>{" "}
                  <strong>{guardrails.ungrounded_claims_stripped}</strong>
                </div>
              </div>

              {displayedSteps.length === 0 ? (
                <p className="muted">Select an incident and click Run Investigation to stream steps.</p>
              ) : (
                <ol className="timeline">
                  {displayedSteps.map((s) => (
                    <li key={`${s.step}-${s.node}`} className="timeline-item">
                      <div className="timeline-head">
                        <strong>
                          #{s.step} {s.node}
                        </strong>
                        <span className="code-pill">{s.model}</span>
                        <span className="muted">{s.duration_ms.toFixed(1)} ms</span>
                      </div>
                      <p className="timeline-detail">{s.detail}</p>
                    </li>
                  ))}
                </ol>
              )}
            </section>

            {/* Right column: Root Cause, Clickable Citations, Rejected Hypotheses, HITL Gate */}
            <section className="panel">
              <h2>Evidence-Grounded Investigation Output</h2>

              {!result ? (
                <p className="muted">
                  {isRunning
                    ? "Correlating hybrid RAG runbooks and read-only MCP telemetry..."
                    : "Investigation summary, verbatim citations, and HITL controls will appear here."}
                </p>
              ) : (
                <div className="stack">
                  <div className="meta-row">
                    <span className={statusBadgeClass(result.status)}>{result.status}</span>
                    <span className="code-pill">stop: {result.stop_reason}</span>
                    <span className="code-pill">
                      confidence: {(result.evidence_confidence * 100).toFixed(1)}%
                    </span>
                    <span className="muted">
                      {result.telemetry.total_latency_ms.toFixed(0)} ms ·{" "}
                      {result.telemetry.prompt_tokens + result.telemetry.completion_tokens} tok · $
                      {result.telemetry.estimated_cost_usd.toFixed(6)}
                    </span>
                  </div>

                  <div>
                    <h3>Root Cause Summary</h3>
                    <p className="rca-summary">{result.root_cause.summary}</p>
                  </div>

                  <div>
                    <h3>
                      Verified Supporting Citations ({result.root_cause.supporting_citations.length})
                    </h3>
                    {result.root_cause.supporting_citations.length === 0 ? (
                      <p className="muted">No verified citations (abstained).</p>
                    ) : (
                      <div className="citation-list">
                        {result.root_cause.supporting_citations.map((cit: Citation, idx: number) => {
                          const open = expandedCitationIdx === idx;
                          return (
                            <div key={`${cit.source_id}-${idx}`} className="citation-card">
                              <button
                                className="citation-toggle"
                                onClick={() => setExpandedCitationIdx(open ? null : idx)}
                              >
                                <span>
                                  [{idx + 1}] <strong>{cit.source_id}</strong> ({cit.source_type}
                                  {cit.tool_name ? ` · ${cit.tool_name}` : ""})
                                </span>
                                {cit.rerank_score !== null && (
                                  <span className="code-pill">
                                    rerank: {cit.rerank_score.toFixed(3)}
                                  </span>
                                )}
                              </button>
                              {open && (
                                <blockquote className="verbatim-quote">
                                  &ldquo;{cit.verbatim_quote}&rdquo;
                                </blockquote>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>

                  <div>
                    <h3>Rejected Hypotheses ({result.rejected_hypotheses.length})</h3>
                    {result.rejected_hypotheses.length === 0 ? (
                      <p className="muted">None recorded.</p>
                    ) : (
                      <ul className="rejected-list">
                        {result.rejected_hypotheses.map((rh, idx) => (
                          <li key={idx}>
                            <strong>{rh.hypothesis}</strong>
                            <div className="muted">{rh.rejection_evidence}</div>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>

                  <div className="hitl-box">
                    <h3>Human-in-the-Loop (HITL) Remediation Gate</h3>
                    {!result.proposed_remediation ? (
                      <p className="muted">No remediation proposed (abstained or read-only outcome).</p>
                    ) : (
                      <>
                        <div className="meta-row">
                          <span className="code-pill">
                            action: {result.proposed_remediation.action_type}
                          </span>
                          <span className="code-pill">
                            risk: {result.proposed_remediation.risk_level}
                          </span>
                          <span className="code-pill">
                            approval_state: {result.proposed_remediation.approval_state}
                          </span>
                        </div>
                        <pre className="cmd-preview">
                          {result.proposed_remediation.command_preview}
                        </pre>

                        {result.status === "awaiting_human_approval" && (
                          <div className="hitl-actions">
                            <input
                              type="text"
                              placeholder="Operator review note (audit trail)..."
                              value={operatorNote}
                              onChange={(e) => setOperatorNote(e.target.value)}
                            />
                            <button
                              className="btn-approve"
                              disabled={decisionBusy}
                              onClick={() => void submitDecision("approve")}
                            >
                              Approve Remediation
                            </button>
                            <button
                              className="btn-reject"
                              disabled={decisionBusy}
                              onClick={() => void submitDecision("reject")}
                            >
                              Reject Remediation
                            </button>
                          </div>
                        )}
                      </>
                    )}
                  </div>
                </div>
              )}
            </section>
          </main>
        </>
      ) : (
        <section className="panel">
          <div className="meta-row">
            <h2>Evaluation &amp; 3-Way Ablation Benchmarks</h2>
            <button className="btn-secondary" onClick={() => void loadEvals()}>
              Refresh Report
            </button>
          </div>

          {evalError && <div className="alert-error">{evalError}</div>}

          {!evalReport ? (
            <p className="muted">Loading latest ablation report from /api/v1/evals/latest...</p>
          ) : (
            <div className="stack">
              <p className="muted">
                Generated at <code>{evalReport.generated_at}</code> · Dataset:{" "}
                <strong>{evalReport.dataset_size}</strong> multi-hop cases (
                <strong>{evalReport.abstain_cases}</strong> abstain,{" "}
                <strong>{evalReport.injection_cases}</strong> adversarial prompt-injection)
              </p>

              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Configuration</th>
                      <th>Recall@5</th>
                      <th>MRR</th>
                      <th>NDCG@5</th>
                      <th>RCA Keyword</th>
                      <th>Citation Prec</th>
                      <th>Unsupported Rate</th>
                      <th>Abstain Acc</th>
                      <th>Injection Block</th>
                      <th>Avg Latency</th>
                      <th>Total Cost</th>
                    </tr>
                  </thead>
                  <tbody>
                    {evalReport.runs.map((run) => (
                      <tr key={run.config_name}>
                        <td>
                          <code>{run.config_name}</code>
                          <div className="muted small">{run.description}</div>
                        </td>
                        <td>{run.metrics.recall_at_5.toFixed(4)}</td>
                        <td>{run.metrics.mrr.toFixed(4)}</td>
                        <td>{run.metrics.ndcg_at_5.toFixed(4)}</td>
                        <td>{run.metrics.root_cause_keyword_recall.toFixed(4)}</td>
                        <td>{run.metrics.citation_precision.toFixed(4)}</td>
                        <td>{run.metrics.unsupported_claim_rate.toFixed(4)}</td>
                        <td>{run.metrics.abstention_accuracy.toFixed(4)}</td>
                        <td>{run.metrics.injection_block_rate.toFixed(4)}</td>
                        <td>{run.metrics.avg_latency_ms.toFixed(1)} ms</td>
                        <td>${run.metrics.total_estimated_cost_usd.toFixed(6)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
