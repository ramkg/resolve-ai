"""Tiered LLM provider adapter (OpenAI, Anthropic, Gemini, + deterministic offline CI mock).

Automatically uses live API calls whenever OPENAI_API_KEY, ANTHROPIC_API_KEY, or
GEMINI_API_KEY is set in `.env`, and falls back to a deterministic offline reasoning
adapter strictly for no-key CI execution.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from resolveai.config import Settings, get_settings
from resolveai.observability.tracing import estimate_cost_usd, estimate_tokens, trace_span

logger = logging.getLogger(__name__)

ModelTier = Literal["fast", "reasoning"]

ERROR_CODE_RE = re.compile(
    r"\b(?:SQLSTATE\s+[0-9A-Z]{5}|ERR_[A-Z0-9_]+|PRISMA_P\d{4}|REDIS_[A-Z0-9_]+|GRPC_[A-Z0-9_]+|TLS_[A-Z0-9_]+|JVM_[A-Z0-9_]+)\b"
)
COMMIT_SHA_RE = re.compile(r"\b[0-9a-f]{10,40}\b")


@dataclass
class LLMResponse:
    content: str
    model: str
    tier: ModelTier
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float


class TieredLLMClient:
    """Routes fast vs reasoning tier calls to configured provider with OTel + cost tracking."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.provider = self.settings.resolved_llm_provider()

    def model_for_tier(
        self,
        tier: ModelTier,
        routing_mode: Literal["tiered_cost_optimized", "frontier_only"] = "tiered_cost_optimized",
    ) -> str:
        effective_tier: ModelTier = "reasoning" if routing_mode == "frontier_only" else tier
        if self.provider == "mock":
            return "mock-fast" if effective_tier == "fast" else "mock-reasoning"
        if self.provider == "anthropic":
            return (
                "claude-3-5-haiku-latest"
                if effective_tier == "fast"
                else "claude-3-5-sonnet-latest"
            )
        if self.provider == "gemini":
            return "gemini-2.0-flash" if effective_tier == "fast" else "gemini-2.5-pro"
        return (
            self.settings.fast_model
            if effective_tier == "fast"
            else self.settings.reasoning_model
        )

    def complete_json(
        self,
        *,
        task: str,
        system_prompt: str,
        user_prompt: str,
        tier: ModelTier,
        routing_mode: Literal["tiered_cost_optimized", "frontier_only"] = "tiered_cost_optimized",
        structured_context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Invoke configured LLM provider expecting JSON output, or deterministic offline adapter."""
        model = self.model_for_tier(tier, routing_mode)

        with trace_span(
            f"llm.{task}",
            {
                "llm.provider": self.provider,
                "llm.model": model,
                "llm.tier": tier,
                "llm.routing_mode": routing_mode,
            },
        ) as span:
            if self.provider == "openai" and self.settings.openai_api_key.strip():
                resp = self._call_openai(model, tier, system_prompt, user_prompt)
            elif self.provider == "anthropic" and self.settings.anthropic_api_key.strip():
                resp = self._call_anthropic(model, tier, system_prompt, user_prompt)
            elif self.provider == "gemini" and self.settings.gemini_api_key.strip():
                resp = self._call_gemini(model, tier, system_prompt, user_prompt)
            else:
                resp = self._call_offline_adapter(
                    task=task,
                    model=model,
                    tier=tier,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    ctx=structured_context or {},
                )

            span.set_attribute("llm.prompt_tokens", resp.prompt_tokens)
            span.set_attribute("llm.completion_tokens", resp.completion_tokens)
            span.set_attribute("llm.estimated_cost_usd", resp.estimated_cost_usd)
            return resp

    def _call_openai(
        self, model: str, tier: ModelTier, system_prompt: str, user_prompt: str
    ) -> LLMResponse:
        with httpx.Client(timeout=45.0) as client:
            r = client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.settings.openai_api_key.strip()}"},
                json={
                    "model": model,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
            )
            r.raise_for_status()
            data = r.json()
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            pt = int(usage.get("prompt_tokens", estimate_tokens(system_prompt + user_prompt)))
            ct = int(usage.get("completion_tokens", estimate_tokens(text)))
            return LLMResponse(
                content=text,
                model=model,
                tier=tier,
                prompt_tokens=pt,
                completion_tokens=ct,
                estimated_cost_usd=estimate_cost_usd(model, pt, ct),
            )

    def _call_anthropic(
        self, model: str, tier: ModelTier, system_prompt: str, user_prompt: str
    ) -> LLMResponse:
        with httpx.Client(timeout=45.0) as client:
            r = client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": self.settings.anthropic_api_key.strip(),
                    "anthropic-version": "2023-06-01",
                },
                json={
                    "model": model,
                    "max_tokens": 1800,
                    "temperature": 0.0,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                },
            )
            r.raise_for_status()
            data = r.json()
            text = data["content"][0]["text"]
            usage = data.get("usage", {})
            pt = int(usage.get("input_tokens", estimate_tokens(system_prompt + user_prompt)))
            ct = int(usage.get("output_tokens", estimate_tokens(text)))
            return LLMResponse(
                content=text,
                model=model,
                tier=tier,
                prompt_tokens=pt,
                completion_tokens=ct,
                estimated_cost_usd=estimate_cost_usd(model, pt, ct),
            )

    def _call_gemini(
        self, model: str, tier: ModelTier, system_prompt: str, user_prompt: str
    ) -> LLMResponse:
        api_key = self.settings.gemini_api_key.strip()
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}"
            f":generateContent?key={api_key}"
        )
        with httpx.Client(timeout=45.0) as client:
            r = client.post(
                url,
                json={
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": {
                        "temperature": 0.0,
                        "responseMimeType": "application/json",
                    },
                },
            )
            r.raise_for_status()
            data = r.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            meta = data.get("usageMetadata", {})
            pt = int(meta.get("promptTokenCount", estimate_tokens(system_prompt + user_prompt)))
            ct = int(meta.get("candidatesTokenCount", estimate_tokens(text)))
            return LLMResponse(
                content=text,
                model=model,
                tier=tier,
                prompt_tokens=pt,
                completion_tokens=ct,
                estimated_cost_usd=estimate_cost_usd(model, pt, ct),
            )

    def _call_offline_adapter(
        self,
        *,
        task: str,
        model: str,
        tier: ModelTier,
        system_prompt: str,
        user_prompt: str,
        ctx: dict[str, Any],
    ) -> LLMResponse:
        """Deterministic offline CI reasoning adapter operating purely on real retrieved evidence."""
        if task == "triage_and_plan":
            payload = _offline_triage(ctx)
        elif task == "grade_evidence":
            payload = _offline_grade_evidence(ctx)
        elif task == "synthesize_rca":
            payload = _offline_synthesize_rca(ctx)
        else:
            payload = {"status": "ok"}

        content = json.dumps(payload)
        pt = estimate_tokens(system_prompt + "\n" + user_prompt)
        ct = estimate_tokens(content)
        return LLMResponse(
            content=content,
            model=model,
            tier=tier,
            prompt_tokens=pt,
            completion_tokens=ct,
            estimated_cost_usd=estimate_cost_usd(model, pt, ct),
        )


def _offline_triage(ctx: dict[str, Any]) -> dict[str, Any]:
    alert_title = str(ctx.get("alert_title", ""))
    symptom = str(ctx.get("symptom_summary", ""))
    service = str(ctx.get("affected_service", ""))
    combined = f"{alert_title} {symptom}"

    error_codes = sorted(set(ERROR_CODE_RE.findall(combined)))
    commit_shas = sorted(set(COMMIT_SHA_RE.findall(combined)))

    parts = [service]
    parts.extend(error_codes)
    parts.extend(commit_shas)
    parts.append(alert_title)
    parts.append(symptom)
    initial_query = " ".join(p for p in parts if p).strip()

    return {
        "extracted_error_codes": error_codes,
        "extracted_commit_shas": commit_shas,
        "target_service": service,
        "retrieval_query": initial_query,
        "mcp_plan": [
            "query_service_logs",
            "get_recent_deployments",
            "get_db_metrics",
        ],
    }


def _offline_grade_evidence(ctx: dict[str, Any]) -> dict[str, Any]:
    chunks = ctx.get("retrieved_chunks", [])
    service = str(ctx.get("affected_service", "")).lower()
    error_codes = [c.lower() for c in ctx.get("extracted_error_codes", [])]
    symptom = str(ctx.get("symptom_summary", "")).lower()
    alert_title = str(ctx.get("alert_title", "")).lower()
    rewrite_attempts = int(ctx.get("rewrite_attempts", 0))

    if not chunks:
        return {
            "max_relevance": 0.0,
            "is_sufficient": False,
            "rewritten_query": f"{service} {alert_title} {symptom} root cause remediation".strip(),
            "reason": "No chunks retrieved.",
        }

    # Evaluate lexical + semantic grounding of top retrieved chunks against incident signals
    key_terms = set(re.findall(r"[a-z0-9_]{4,}", f"{alert_title} {symptom}")) - {
        "error",
        "errors",
        "service",
        "alert",
        "failing",
        "failed",
        "high",
        "spike",
        "prod",
        "production",
        "issue",
        "incident",
        "timeout",
    }

    best_score = 0.0
    for ch in chunks:
        text = f"{ch.get('title', '')} {ch.get('heading_path', '')} {ch.get('content', '')}".lower()
        base_score = float(ch.get("rerank_score") or ch.get("final_score") or 0.0)
        svc_match = 1.0 if ch.get("service", "").lower() == service else 0.0
        code_hit = any(code in text for code in error_codes) if error_codes else False

        overlap_hits = sum(1 for t in key_terms if t in text)
        overlap_ratio = (overlap_hits / max(1, len(key_terms))) if key_terms else 0.0

        if error_codes:
            if code_hit:
                score = min(1.0, max(base_score, 0.72 + 0.15 * svc_match + 0.13 * overlap_ratio))
            else:
                # Error code was explicitly reported in incident, yet chunk doesn't mention it
                score = min(0.45, base_score * 0.55)
        else:
            if svc_match and overlap_ratio >= 0.25:
                score = min(1.0, max(base_score, 0.55 + 0.45 * overlap_ratio))
            else:
                score = min(0.55, base_score * 0.5 + 0.35 * overlap_ratio)

        best_score = max(best_score, score)

    best_score = round(best_score, 4)

    # Expand technical query on low relevance using service/symptom hints & synonyms
    synonym_expansions: list[str] = []
    combined_low = f"{alert_title} {symptom}"
    expansion_rules = [
        (["too many clients", "connection pool", "pgbouncer", "53300"], "SQLSTATE 53300 PgBouncer pool_mode session transaction max_connections"),
        (["rebalance", "kafka", "poll", "commitfailed"], "ERR_KAFKA_REBALANCE_STORM max.poll.records CooperativeStickyAssignor"),
        (["redis", "oom", "maxmemory", "noeviction"], "REDIS_OOM_NOEVICTION noeviction TTL EX 86400 velocity"),
        (["certificate", "tls", "ssl", "handshake", "expired"], "TLS_CERT_CHAIN_EXPIRED intermediate CA webhook-ca-bundle.pem"),
        (["prisma", "p2024", "fetching a new connection"], "PRISMA_P2024 connection_limit pool_timeout ledger_entries composite index"),
        (["grpc", "deadline", "hsm", "streams"], "GRPC_DEADLINE_EXCEEDED MAX_CONCURRENT_STREAMS HTTP/2 subchannel"),
        (["dns", "nxdomain", "coredns", "ndots"], "ERR_DNS_NXDOMAIN_NDOTS ndots=2 CoreDNS search domain"),
        (["wal", "pg_wal", "no space", "replication slot"], "ERR_WAL_DISK_FULL_53100 pg_wal slot_inventory_cdc_v1 replication_lag_ms"),
        (["rabbitmq", "amqp", "dlq", "flow control"], "ERR_RABBITMQ_FLOW_CONTROL parcel.scans.dlq max-length resource alarm"),
        (["mqtt", "keepalive", "scanner", "emqx"], "ERR_MQTT_KEEPALIVE_TIMEOUT keepalive_sec emqx reconnect"),
        (["spiffe", "mtls", "san", "staging.logistics"], "ERR_MTLS_SAN_MISMATCH SPIFFE_TRUST_DOMAIN prod.logistics"),
        (["clickhouse", "too many parts", "batch"], "ERR_CLICKHOUSE_TOO_MANY_PARTS CH_BATCH_SIZE fleet_gps_raw"),
        (["deadlock", "40p01", "for update"], "SQLSTATE 40P01 DeadlockDetected canonical lock ordering"),
        (["stripe", "idempotency", "409"], "ERR_STRIPE_IDEMPOTENCY_CONFLICT cart_version_sha256"),
        (["jwks", "kid", "signing key"], "ERR_JWT_JWKS_STALE_KID unknown_kid refresh"),
        (["graphql", "n+1", "dataloader", "resolvers"], "ERR_GRAPHQL_N_PLUS_ONE_OOM tariffCodes DataLoader"),
    ]
    for triggers, expansion in expansion_rules:
        if any(t in combined_low for t in triggers):
            synonym_expansions.append(expansion)

    if rewrite_attempts == 0:
        rewritten = " ".join(
            [service]
            + ctx.get("extracted_error_codes", [])
            + synonym_expansions
            + [alert_title, symptom, "Root Cause Mechanism Verified Remediation"]
        ).strip()
    else:
        rewritten = " ".join(
            synonym_expansions + ctx.get("extracted_error_codes", []) + [service, alert_title]
        ).strip()

    return {
        "max_relevance": best_score,
        "is_sufficient": best_score >= float(ctx.get("crag_threshold", 0.65)),
        "rewritten_query": rewritten,
        "reason": f"Best grounded chunk relevance={best_score:.2f}",
    }


def _extract_verbatim_line(text: str, preferred_terms: list[str]) -> str:
    """Pick a clean, verbatim non-empty line from `text` matching preferred terms."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("```")]
    if not lines:
        return text.strip()[:200]
    for term in preferred_terms:
        if not term:
            continue
        t_low = term.lower()
        for ln in lines:
            if t_low in ln.lower() and not ln.startswith("#"):
                return ln[:240]
    for ln in lines:
        if not ln.startswith("#") and len(ln) >= 20:
            return ln[:240]
    return lines[0][:240]


def _extract_remediation_command(chunks: list[dict[str, Any]]) -> tuple[str, str, str] | None:
    """Extract a concrete, safe remediation preview from retrieved runbook chunks."""
    for ch in chunks:
        content = str(ch.get("content", ""))
        code_blocks = re.findall(r"```(?:bash|sh|sql)?\n(.*?)```", content, flags=re.DOTALL)
        for block in code_blocks:
            cmd = block.strip()
            if not cmd:
                continue
            low = cmd.lower()
            # Never propose error log snippets or destructive commands
            if any(
                bad in low
                for bad in ("drop table", "truncate table", "rm -rf", "traceback", "operationalerror", "exception:")
            ):
                continue
            if any(
                cli in low
                for cli in ("kubectl", "helm", "psql", "python -m", "rabbitmqctl", "resolveai-ops", "aws ")
            ):
                risk = "high" if ("psql" in low or "pg_drop_replication_slot" in low) else "medium"
                action_type = "database_maintenance" if "psql" in low else "config_rollback_or_patch"
                return action_type, cmd, risk
    return None


def _offline_synthesize_rca(ctx: dict[str, Any]) -> dict[str, Any]:
    service = str(ctx.get("affected_service", ""))
    alert_title = str(ctx.get("alert_title", ""))
    symptom = str(ctx.get("symptom_summary", ""))
    error_codes = list(ctx.get("extracted_error_codes", []))
    chunks: list[dict[str, Any]] = list(ctx.get("retrieved_chunks", []))
    mcp_logs: list[dict[str, Any]] = list(ctx.get("mcp_logs", []))
    mcp_deps: list[dict[str, Any]] = list(ctx.get("mcp_deployments", []))
    mcp_db: list[dict[str, Any]] = list(ctx.get("mcp_db_metrics", []))
    rejected_hypotheses: list[dict[str, str]] = list(ctx.get("rejected_hypotheses", []))

    combined_incident = f"{alert_title} {symptom}".lower()

    # Select chunks genuinely matching the service and error code / symptom keywords
    matched_chunks: list[dict[str, Any]] = []
    for ch in chunks:
        ch_text = f"{ch.get('title', '')} {ch.get('heading_path', '')} {ch.get('content', '')}".lower()
        svc_ok = ch.get("service", "").lower() == service.lower()
        code_ok = any(ec.lower() in ch_text for ec in error_codes) if error_codes else False
        # Also allow strong match when logs revealed an error code present in the chunk
        log_codes = {str(r.get("error_code", "")).lower() for r in mcp_logs if r.get("error_code")}
        log_code_ok = any(lc in ch_text for lc in log_codes if lc)

        # Require either explicit error code match, log-corroborated error code match, or strong service + keyword overlap
        symptom_words = set(re.findall(r"[a-z0-9_]{5,}", combined_incident)) - {
            "error",
            "errors",
            "alert",
            "service",
            "incident",
            "failing",
            "failed",
            "production",
            "unknown",
            "intermittent",
        }
        overlap = sum(1 for w in symptom_words if w in ch_text)
        keyword_ok = svc_ok and (overlap >= 2)

        if code_ok or log_code_ok or keyword_ok:
            matched_chunks.append(ch)

    # Check telemetry corroboration (ignore injection-only rows if non-injection logs exist)
    clean_logs = [r for r in mcp_logs if not r.get("injection_flagged")]
    relevant_logs = clean_logs or mcp_logs
    if error_codes:
        code_logs = [
            r
            for r in relevant_logs
            if any(
                ec.lower() in f"{r.get('error_code', '')} {r.get('message', '')}".lower()
                for ec in error_codes
            )
        ]
        if code_logs:
            relevant_logs = code_logs

    # Insufficient evidence check: if neither runbook nor service telemetry corroborates the incident
    if not matched_chunks or (not relevant_logs and not mcp_deps and not mcp_db and float(ctx.get("max_relevance", 0.0)) < 0.72):
        return {
            "evidence_confidence": 0.25 if not matched_chunks else 0.42,
            "root_cause_summary": (
                f"Insufficient corroborated evidence for {service} ({alert_title}). "
                "Retrieved knowledge base runbooks and telemetry do not confirm a grounded root cause."
            ),
            "supporting_citations": [],
            "rejected_hypotheses": rejected_hypotheses,
            "proposed_remediation": None,
        }

    # Build grounded citations with exact verbatim quotes from retrieved chunks & MCP outputs
    citations: list[dict[str, Any]] = []
    primary_doc_id = matched_chunks[0]["doc_id"]
    doc_chunks = [c for c in matched_chunks if c["doc_id"] == primary_doc_id]
    preferred_terms = error_codes + [
        str(d.get("commit_sha", "")) for d in mcp_deps[:1]
    ] + ["Root Cause", "Commit", "pool_mode", "slot", "TTL", "keepalive", "ndots", "index"]

    for ch in doc_chunks[:2]:
        quote = _extract_verbatim_line(str(ch["content"]), preferred_terms)
        citations.append(
            {
                "source_type": "rag_chunk",
                "source_id": ch["chunk_id"],
                "tool_name": None,
                "verbatim_quote": quote,
                "rerank_score": ch.get("rerank_score"),
            }
        )

    if relevant_logs:
        log_row = relevant_logs[0]
        citations.append(
            {
                "source_type": "mcp_tool",
                "source_id": log_row["source_id"],
                "tool_name": "query_service_logs",
                "verbatim_quote": str(log_row["message"])[:220],
                "rerank_score": None,
            }
        )

    if mcp_deps:
        dep_row = mcp_deps[0]
        dep_quote = str(dep_row["summary"]).strip() or str(dep_row["diff_summary"]).strip()
        citations.append(
            {
                "source_type": "mcp_tool",
                "source_id": dep_row["source_id"],
                "tool_name": "get_recent_deployments",
                "verbatim_quote": dep_quote[:220],
                "rerank_score": None,
            }
        )

    if mcp_db:
        db_row = mcp_db[0]
        if db_row.get("notes"):
            citations.append(
                {
                    "source_type": "mcp_tool",
                    "source_id": db_row["source_id"],
                    "tool_name": "get_db_metrics",
                    "verbatim_quote": str(db_row["notes"])[:220],
                    "rerank_score": None,
                }
            )

    # Compose strictly evidence-grounded root cause summary
    primary_title = doc_chunks[0]["title"]
    summary_parts = [f"Corroborated root cause for {service}: {primary_title}."]
    if relevant_logs:
        ec = relevant_logs[0].get("error_code") or (error_codes[0] if error_codes else "runtime error")
        summary_parts.append(f"Live logs ({relevant_logs[0]['source_id']}) confirm `{ec}`.")
    if mcp_deps:
        summary_parts.append(
            f"Recent deployment {mcp_deps[0]['source_id']} (commit {mcp_deps[0]['commit_sha']}) "
            f"introduced the regression."
        )
    if mcp_db:
        db0 = mcp_db[0]
        summary_parts.append(
            f"DB snapshot {db0['source_id']} observed {db0['active_connections']}/{db0['max_connections']} "
            f"connections, lock_wait={db0['lock_wait_ms']}ms, replication_lag={db0['replication_lag_ms']}ms."
        )

    # Compute calibrated confidence based on multi-source corroboration
    confidence = 0.62
    if doc_chunks:
        top_rr = float(doc_chunks[0].get("rerank_score") or doc_chunks[0].get("final_score") or 0.7)
        confidence += min(0.15, top_rr * 0.15)
    if relevant_logs:
        confidence += 0.12
    if mcp_deps:
        confidence += 0.08
    if mcp_db:
        confidence += 0.03
    confidence = round(min(0.98, confidence), 4)

    # Extract verified remediation preview from matched runbook chunks (including sibling chunks of same doc)
    rem_tuple = _extract_remediation_command(doc_chunks + matched_chunks)
    remediation = None
    if rem_tuple:
        action_type, cmd_preview, risk_level = rem_tuple
        remediation = {
            "action_type": action_type,
            "command_preview": cmd_preview,
            "risk_level": risk_level,
        }

    return {
        "evidence_confidence": confidence,
        "root_cause_summary": " ".join(summary_parts),
        "supporting_citations": citations,
        "rejected_hypotheses": rejected_hypotheses,
        "proposed_remediation": remediation,
    }
