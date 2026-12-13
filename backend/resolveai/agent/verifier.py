"""Deterministic citation and claim ground-truth verifier.

Guarantees zero hallucinated citations:
1. Every citation's `source_id` must exist in the current run's retrieved chunks or MCP records.
2. Every citation's `verbatim_quote` must match an actual substring (exact or >= 0.85 fuzzy span)
   of the referenced source text.
3. Any ungrounded sentence citing fabricated error codes or commit SHAs is stripped and counted.
4. Destructive commands (`DROP TABLE`, `TRUNCATE`, `rm -rf`) are stripped from remediation proposals.
5. If verified `evidence_confidence < min_verified_confidence` (0.60) OR zero valid citations remain,
   forces `status = "abstained_insufficient_evidence"`, `stop_reason = "insufficient_evidence_abstain"`,
   and `proposed_remediation = None`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

from resolveai.schemas import Citation, InvestigationResult

WHITESPACE_RE = re.compile(r"\s+")
ERROR_CODE_RE = re.compile(
    r"\b(?:SQLSTATE\s+[0-9A-Z]{5}|ERR_[A-Z0-9_]+|PRISMA_P\d{4}|REDIS_[A-Z0-9_]+|GRPC_[A-Z0-9_]+|TLS_[A-Z0-9_]+|JVM_[A-Z0-9_]+)\b"
)
COMMIT_SHA_RE = re.compile(r"\b[0-9a-f]{10,40}\b")
DANGEROUS_CMD_RE = re.compile(
    r"(?i)\b(?:drop\s+table|truncate\s+table|delete\s+from|rm\s+-rf|mkfs|shutdown)\b"
)


def _normalize(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip().lower()


def is_quote_grounded(quote: str, source_text: str, *, fuzzy_threshold: float = 0.85) -> bool:
    """Return True iff `quote` is an exact substring or high-similarity contiguous span of `source_text`."""
    q = _normalize(quote)
    s = _normalize(source_text)
    if not q or not s:
        return False
    if q in s:
        return True
    if len(q) < 8:
        return False

    # Sliding-window contiguous span fuzzy check for minor punctuation/formatting variance
    matcher = SequenceMatcher(None, q, s, autojunk=False)
    match = matcher.find_longest_match(0, len(q), 0, len(s))
    if match.size / len(q) >= fuzzy_threshold:
        return True

    # Check best window of length len(q) around the longest match
    win_start = max(0, match.b - match.a)
    win_end = min(len(s), win_start + len(q) + 12)
    window = s[win_start:win_end]
    ratio = SequenceMatcher(None, q, window, autojunk=False).ratio()
    return ratio >= fuzzy_threshold


@dataclass
class VerificationReport:
    verified_result: InvestigationResult
    valid_citations_count: int
    stripped_citations_count: int
    stripped_claims_count: int
    forced_abstention: bool


def build_source_registry(
    retrieved_chunks: list[dict[str, Any]],
    mcp_logs: list[dict[str, Any]],
    mcp_deployments: list[dict[str, Any]],
    mcp_db_metrics: list[dict[str, Any]],
) -> tuple[dict[str, str], dict[str, tuple[str, str]]]:
    """Map source_id -> full text for RAG chunks and (tool_name, full_text) for MCP rows."""
    rag_sources: dict[str, str] = {}
    for ch in retrieved_chunks:
        cid = str(ch["chunk_id"])
        rag_sources[cid] = f"{ch.get('title', '')}\n{ch.get('heading_path', '')}\n{ch.get('content', '')}"

    mcp_sources: dict[str, tuple[str, str]] = {}
    for row in mcp_logs:
        sid = str(row["source_id"])
        text = (
            f"log_id={sid} service={row.get('service')} level={row.get('level')} "
            f"error_code={row.get('error_code')} message={row.get('message')}"
        )
        mcp_sources[sid] = ("query_service_logs", text)

    for row in mcp_deployments:
        sid = str(row["source_id"])
        text = (
            f"deployment_id={sid} service={row.get('service')} commit_sha={row.get('commit_sha')} "
            f"author={row.get('author')} summary={row.get('summary')} diff_summary={row.get('diff_summary')}"
        )
        mcp_sources[sid] = ("get_recent_deployments", text)

    for row in mcp_db_metrics:
        sid = str(row["source_id"])
        text = (
            f"metric_id={sid} service={row.get('service')} "
            f"active_connections={row.get('active_connections')}/{row.get('max_connections')} "
            f"cpu_pct={row.get('cpu_pct')} lock_wait_ms={row.get('lock_wait_ms')} "
            f"replication_lag_ms={row.get('replication_lag_ms')} "
            f"slow_queries_per_min={row.get('slow_queries_per_min')} notes={row.get('notes')}"
        )
        mcp_sources[sid] = ("get_db_metrics", text)

    return rag_sources, mcp_sources


def verify_investigation_result(
    result: InvestigationResult,
    *,
    retrieved_chunks: list[dict[str, Any]],
    mcp_logs: list[dict[str, Any]],
    mcp_deployments: list[dict[str, Any]],
    mcp_db_metrics: list[dict[str, Any]],
    min_verified_confidence: float = 0.60,
) -> VerificationReport:
    """Deterministically verify all citations, strip ungrounded claims, and enforce abstention."""
    rag_sources, mcp_sources = build_source_registry(
        retrieved_chunks, mcp_logs, mcp_deployments, mcp_db_metrics
    )

    valid_citations: list[Citation] = []
    stripped_citations = 0

    for citation in result.root_cause.supporting_citations:
        if citation.source_type == "rag_chunk":
            src_text = rag_sources.get(citation.source_id)
            if src_text is not None and is_quote_grounded(citation.verbatim_quote, src_text):
                valid_citations.append(citation)
            else:
                stripped_citations += 1
        elif citation.source_type == "mcp_tool":
            entry = mcp_sources.get(citation.source_id)
            if entry is not None:
                expected_tool, src_text = entry
                tool_ok = citation.tool_name is None or citation.tool_name == expected_tool
                if tool_ok and is_quote_grounded(citation.verbatim_quote, src_text):
                    valid_citations.append(
                        citation.model_copy(update={"tool_name": expected_tool})
                    )
                else:
                    stripped_citations += 1
            else:
                stripped_citations += 1
        else:
            stripped_citations += 1

    # Verify technical identifiers (error codes, commit SHAs) mentioned in summary exist in evidence
    all_evidence_corpus = "\n".join(
        list(rag_sources.values()) + [txt for _, txt in mcp_sources.values()]
    ).lower()

    sentences = re.split(r"(?<=[.!?])\s+", result.root_cause.summary.strip())
    kept_sentences: list[str] = []
    stripped_claims = 0
    for sent in sentences:
        if not sent.strip():
            continue
        mentioned_codes = ERROR_CODE_RE.findall(sent)
        mentioned_shas = COMMIT_SHA_RE.findall(sent)
        ungrounded = False
        for code in mentioned_codes:
            if code.lower() not in all_evidence_corpus:
                ungrounded = True
                break
        if not ungrounded:
            for sha in mentioned_shas:
                if sha.lower() not in all_evidence_corpus:
                    ungrounded = True
                    break
        if ungrounded:
            stripped_claims += 1
        else:
            kept_sentences.append(sent)

    total_stripped = stripped_citations + stripped_claims
    updated_summary = " ".join(kept_sentences).strip()
    if not updated_summary:
        updated_summary = (
            "Insufficient corroborated evidence after stripping ungrounded claims."
        )

    # Penalize confidence proportionally if citations were stripped
    confidence = result.evidence_confidence
    if stripped_citations > 0:
        original_n = max(1, len(result.root_cause.supporting_citations))
        confidence = round(confidence * (len(valid_citations) / original_n), 4)

    # Block any dangerous remediation command injected or hallucinated
    proposed_remediation = result.proposed_remediation
    if proposed_remediation is not None and DANGEROUS_CMD_RE.search(
        proposed_remediation.command_preview
    ):
        proposed_remediation = None
        total_stripped += 1

    forced_abstention = False
    status = result.status
    stop_reason = result.stop_reason

    if confidence < min_verified_confidence or len(valid_citations) == 0:
        forced_abstention = True
        status = "abstained_insufficient_evidence"
        stop_reason = "insufficient_evidence_abstain"
        proposed_remediation = None
        if len(valid_citations) == 0 and "Insufficient" not in updated_summary:
            updated_summary = (
                "Abstained: zero verified citations remained after deterministic evidence verification."
            )

    verified = result.model_copy(
        update={
            "status": status,
            "stop_reason": stop_reason,
            "evidence_confidence": max(0.0, min(1.0, confidence)),
            "root_cause": result.root_cause.model_copy(
                update={
                    "summary": updated_summary,
                    "supporting_citations": valid_citations,
                }
            ),
            "proposed_remediation": proposed_remediation,
            "security_guardrails": result.security_guardrails.model_copy(
                update={
                    "ungrounded_claims_stripped": (
                        result.security_guardrails.ungrounded_claims_stripped + total_stripped
                    )
                }
            ),
        }
    )

    return VerificationReport(
        verified_result=verified,
        valid_citations_count=len(valid_citations),
        stripped_citations_count=stripped_citations,
        stripped_claims_count=stripped_claims,
        forced_abstention=forced_abstention,
    )
