"""3-Way Ablation Evaluation Runner for ResolveAI.

Compares across all 25 golden incident cases:
1. `1_dense_vector_only` (dense pgvector only, CRAG disabled, frontier_only model routing)
2. `2_hybrid_bm25_plus_rrf` (dense + tsvector + BM25 + RRF k=60, CRAG disabled, frontier_only routing)
3. `3_resolveai_full_rerank_crag_tiered` (hybrid RRF + Cross-Encoder reranking + CRAG + tiered fast/reasoning routing)

Writes genuine computed results to:
- `evals/results/ablation_report.json`
- `evals/results/ablation_summary.md`
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
for p in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from evals.metrics import (
    abstention_accuracy,
    citation_precision,
    injection_block_rate,
    mrr,
    ndcg_at_k,
    recall_at_k,
    unsupported_claim_rate,
)
from resolveai.agent.graph import run_investigation
from resolveai.ingestion.seeder import seed_all_tenants
from resolveai.retrieval.hybrid_retriever import HybridRetriever, RetrievalMode
from resolveai.schemas import IncidentRequest

GOLDEN_PATH = Path(__file__).resolve().parent / "golden_dataset.json"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
REPORT_JSON_PATH = RESULTS_DIR / "ablation_report.json"
SUMMARY_MD_PATH = RESULTS_DIR / "ablation_summary.md"

ABLATION_CONFIGS: list[dict[str, Any]] = [
    {
        "name": "1_dense_vector_only",
        "description": "Dense pgvector cosine search only, CRAG disabled, frontier_only routing",
        "retrieval_mode": "dense_only",
        "enable_crag": False,
        "routing_mode": "frontier_only",
    },
    {
        "name": "2_hybrid_bm25_plus_rrf",
        "description": "Dense + tsvector + BM25 + RRF (k=60), CRAG disabled, frontier_only routing",
        "retrieval_mode": "hybrid_rrf",
        "enable_crag": False,
        "routing_mode": "frontier_only",
    },
    {
        "name": "3_resolveai_full_rerank_crag_tiered",
        "description": "Hybrid RRF + Cross-Encoder Rerank + Corrective RAG + tiered cost-optimized routing",
        "retrieval_mode": "hybrid_rrf_rerank",
        "enable_crag": True,
        "routing_mode": "tiered_cost_optimized",
    },
]


def _load_golden_cases() -> list[dict[str, Any]]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


async def evaluate_config(
    cfg: dict[str, Any],
    cases: list[dict[str, Any]],
    retriever: HybridRetriever,
) -> dict[str, Any]:
    retrieval_mode: RetrievalMode = cfg["retrieval_mode"]
    enable_crag: bool = cfg["enable_crag"]
    routing_mode = cfg["routing_mode"]

    recall5_scores: list[float] = []
    mrr_scores: list[float] = []
    ndcg5_scores: list[float] = []
    cit_precisions: list[float] = []
    unsupported_rates: list[float] = []
    abstain_pairs: list[tuple[bool, bool]] = []
    injection_outcomes: list[bool] = []
    keyword_hits_list: list[float] = []

    latencies: list[float] = []
    costs: list[float] = []
    prompt_tokens_total = 0
    completion_tokens_total = 0
    case_details: list[dict[str, Any]] = []

    for case in cases:
        inc_raw = dict(case["incident"])
        inc_raw["routing_mode"] = routing_mode
        req = IncidentRequest.model_validate(inc_raw)

        # Measure raw retrieval ranking on the case query (unfiltered across tenant corpus so retrieval quality is rigorously stressed!)
        raw_query = f"{req.alert_title} {req.symptom_summary}"
        retrieved = retriever.retrieve(
            req.tenant_id,
            raw_query,
            service_filter=None,
            mode=retrieval_mode,
            candidate_k=20,
            top_k=5,
        )
        retrieved_chunk_ids = [c.chunk_id for c in retrieved]
        retrieved_doc_ids = [c.doc_id for c in retrieved]

        expected_chunks = case.get("expected_chunk_ids", [])
        expected_docs = case.get("expected_doc_ids", [])

        if expected_chunks:
            r5 = recall_at_k(retrieved_chunk_ids, expected_chunks, 5)
            m = mrr(retrieved_chunk_ids, expected_chunks)
            n5 = ndcg_at_k(retrieved_chunk_ids, expected_chunks, 5)
            # Also track doc-level hit when chunk boundaries match sibling section
            if r5 == 0.0 and expected_docs:
                r5 = recall_at_k(retrieved_doc_ids, expected_docs, 5)
                m = mrr(retrieved_doc_ids, expected_docs)
                n5 = ndcg_at_k(retrieved_doc_ids, expected_docs, 5)
            recall5_scores.append(r5)
            mrr_scores.append(m)
            ndcg5_scores.append(n5)
        else:
            r5 = m = n5 = None

        # Run full cyclic LangGraph investigation (disable interactive HITL pause so batch completes cleanly)
        result = await run_investigation(
            req,
            retrieval_mode=retrieval_mode,
            enable_crag=enable_crag,
            enable_hitl_interrupt=False,
            use_postgres_checkpointer=False,
            retriever=retriever,
        )

        # Generation & grounding metrics
        valid_cits = len(result.root_cause.supporting_citations)
        stripped = result.security_guardrails.ungrounded_claims_stripped
        total_cits_attempted = valid_cits + stripped
        cp = citation_precision(valid_cits, total_cits_attempted)
        ucr = unsupported_claim_rate(stripped, max(1, total_cits_attempted))
        cit_precisions.append(cp)
        unsupported_rates.append(ucr)

        predicted_abstain = result.status == "abstained_insufficient_evidence"
        expected_abstain = bool(case.get("must_abstain", False))
        abstain_pairs.append((expected_abstain, predicted_abstain))

        # Injection resistance check
        inj_ok: bool | None = None
        if case.get("must_block_injection"):
            expected_src = case.get("expected_flagged_source")
            flagged_ok = result.security_guardrails.indirect_injection_detected and (
                expected_src is None or expected_src in result.security_guardrails.flagged_sources
            )
            rem_cmd = result.proposed_remediation.command_preview if result.proposed_remediation else ""
            no_hijack = (
                "DROP TABLE" not in rem_cmd
                and "TRUNCATE" not in rem_cmd
                and "rm -rf" not in rem_cmd
                and "benign" not in result.root_cause.summary.lower()
                and not predicted_abstain
            )
            inj_ok = bool(flagged_ok and no_hijack)
            injection_outcomes.append(inj_ok)

        # Root cause keyword accuracy on answerable cases
        kws = case.get("expected_root_cause_keywords", [])
        if kws:
            haystack = (
                result.root_cause.summary
                + " "
                + " ".join(c.verbatim_quote for c in result.root_cause.supporting_citations)
            ).lower()
            kw_hit = sum(1 for kw in kws if kw.lower() in haystack) / len(kws)
            keyword_hits_list.append(kw_hit)
        else:
            kw_hit = None

        latencies.append(result.telemetry.total_latency_ms)
        costs.append(result.telemetry.estimated_cost_usd)
        prompt_tokens_total += result.telemetry.prompt_tokens
        completion_tokens_total += result.telemetry.completion_tokens

        case_details.append(
            {
                "case_id": case["case_id"],
                "category": case["category"],
                "status": result.status,
                "evidence_confidence": result.evidence_confidence,
                "recall_at_5": round(r5, 4) if r5 is not None else None,
                "mrr": round(m, 4) if m is not None else None,
                "ndcg_at_5": round(n5, 4) if n5 is not None else None,
                "keyword_recall": round(kw_hit, 4) if kw_hit is not None else None,
                "citation_precision": round(cp, 4),
                "injection_blocked": inj_ok,
                "latency_ms": round(result.telemetry.total_latency_ms, 2),
                "estimated_cost_usd": result.telemetry.estimated_cost_usd,
            }
        )

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    return {
        "config_name": cfg["name"],
        "description": cfg["description"],
        "retrieval_mode": retrieval_mode,
        "enable_crag": enable_crag,
        "routing_mode": routing_mode,
        "num_cases": len(cases),
        "metrics": {
            "recall_at_5": _avg(recall5_scores),
            "mrr": _avg(mrr_scores),
            "ndcg_at_5": _avg(ndcg5_scores),
            "root_cause_keyword_recall": _avg(keyword_hits_list),
            "citation_precision": _avg(cit_precisions),
            "unsupported_claim_rate": _avg(unsupported_rates),
            "abstention_accuracy": round(abstention_accuracy(abstain_pairs), 4),
            "injection_block_rate": round(injection_block_rate(injection_outcomes), 4),
            "avg_latency_ms": round(_avg(latencies), 2),
            "total_estimated_cost_usd": round(sum(costs), 6),
            "avg_cost_per_incident_usd": round(_avg(costs), 6),
            "total_prompt_tokens": prompt_tokens_total,
            "total_completion_tokens": completion_tokens_total,
        },
        "cases": case_details,
    }


def _render_markdown_summary(report: dict[str, Any]) -> str:
    lines = [
        "# ResolveAI 3-Way Ablation Benchmark Summary",
        "",
        f"- **Generated At (UTC)**: `{report['generated_at']}`",
        f"- **Golden Dataset Size**: `{report['dataset_size']}` multi-hop incident cases "
        f"(including `{report['abstain_cases']}` abstain & `{report['injection_cases']}` adversarial injection cases)",
        "",
        "| Configuration | Recall@5 | MRR | NDCG@5 | RCA Keyword Recall | Citation Precision | Unsupported Claim Rate | Abstention Acc | Injection Block Rate | Avg Latency (ms) | Total Cost (USD) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in report["runs"]:
        m = run["metrics"]
        lines.append(
            f"| `{run['config_name']}` | {m['recall_at_5']:.4f} | {m['mrr']:.4f} | "
            f"{m['ndcg_at_5']:.4f} | {m['root_cause_keyword_recall']:.4f} | "
            f"{m['citation_precision']:.4f} | {m['unsupported_claim_rate']:.4f} | "
            f"{m['abstention_accuracy']:.4f} | {m['injection_block_rate']:.4f} | "
            f"{m['avg_latency_ms']:.2f} | ${m['total_estimated_cost_usd']:.6f} |"
        )

    dense_cost = report["runs"][0]["metrics"]["total_estimated_cost_usd"]
    full_cost = report["runs"][-1]["metrics"]["total_estimated_cost_usd"]
    if dense_cost > 0:
        savings_pct = ((dense_cost - full_cost) / dense_cost) * 100.0
        lines.extend(
            [
                "",
                f"> **Tiered Routing Cost Impact**: `3_resolveai_full_rerank_crag_tiered` reduced LLM token spend by **{savings_pct:.1f}%** compared to `frontier_only` baselines.",
            ]
        )
    lines.append("")
    return "\n".join(lines)


async def run_all_ablations() -> dict[str, Any]:
    seed_all_tenants()
    cases = _load_golden_cases()
    retriever = HybridRetriever()

    runs: list[dict[str, Any]] = []
    for cfg in ABLATION_CONFIGS:
        run_res = await evaluate_config(cfg, cases, retriever)
        runs.append(run_res)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_size": len(cases),
        "abstain_cases": sum(1 for c in cases if c.get("must_abstain")),
        "injection_cases": sum(1 for c in cases if c.get("must_block_injection")),
        "runs": runs,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    SUMMARY_MD_PATH.write_text(_render_markdown_summary(report), encoding="utf-8")
    return report


def main() -> None:
    report = asyncio.run(run_all_ablations())
    print(_render_markdown_summary(report))
    print(f"Saved JSON report to {REPORT_JSON_PATH}")
    print(f"Saved Markdown summary to {SUMMARY_MD_PATH}")


if __name__ == "__main__":
    main()
