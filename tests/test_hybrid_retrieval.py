"""Gate 2 Verification: Chunking, exact BM25, explicit RRF (k=60), Cross-Encoder reranking,
and proof that Hybrid+RRF+Rerank outperforms Dense-only on exact error-code & commit-SHA queries.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

from resolveai.ingestion.chunker import chunk_markdown_document
from resolveai.retrieval.bm25_rrf import BM25Document, BM25Index, reciprocal_rank_fusion
from resolveai.retrieval.hybrid_retriever import HybridRetriever
from resolveai.schemas import DocumentInput


def test_markdown_chunker_preserves_headings_and_code_blocks():
    doc = DocumentInput(
        doc_id="test-doc-1",
        doc_type="runbook",
        service="checkout-api",
        title="Pool Exhaustion",
        updated_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        content_markdown=(
            "# Pool Exhaustion\n\n"
            "## Symptoms\n"
            "Error occurs:\n"
            "```bash\n"
            "# Not a markdown heading inside code fence\n"
            "echo SQLSTATE 53300\n"
            "```\n\n"
            "### SQLSTATE 53300\n"
            "Too many connections.\n"
        ),
    )
    chunks = chunk_markdown_document("tenant_payments", doc)
    assert len(chunks) >= 2
    # Heading inside fenced code block must NOT split into a new section
    symptoms_chunk = next(c for c in chunks if "Symptoms" in c.heading_path and "SQLSTATE 53300" not in c.heading_path)
    assert "# Not a markdown heading inside code fence" in symptoms_chunk.content
    assert "```bash" in symptoms_chunk.content and symptoms_chunk.content.count("```") == 2

    nested_chunk = next(c for c in chunks if "SQLSTATE 53300" in c.heading_path)
    assert nested_chunk.heading_path == "checkout-api > Pool Exhaustion > Symptoms > SQLSTATE 53300"


def test_bm25_and_rrf_exact_math():
    docs = [
        BM25Document("d1", "checkout-api SQLSTATE 53300 too many clients commit 7f3c91a4e2b1"),
        BM25Document("d2", "settlement-worker ERR_KAFKA_REBALANCE_STORM max.poll.records"),
        BM25Document("d3", "generic database latency timeout warning"),
    ]
    idx = BM25Index(docs, k1=1.5, b=0.75)
    res = idx.search("SQLSTATE 53300 7f3c91a4e2b1", top_k=3)
    assert res[0].doc_id == "d1"
    assert res[0].score > 0

    # Exact RRF math verification: k=60
    fused = reciprocal_rank_fusion(
        {
            "dense": ["d3", "d1", "d2"],
            "bm25": ["d1", "d2"],
        },
        k=60,
        top_k=3,
    )
    scores = {item.doc_id: item.rrf_score for item in fused}
    assert math.isclose(scores["d1"], 1.0 / (60 + 2) + 1.0 / (60 + 1), rel_tol=1e-9)
    assert math.isclose(scores["d2"], 1.0 / (60 + 3) + 1.0 / (60 + 2), rel_tol=1e-9)
    assert math.isclose(scores["d3"], 1.0 / (60 + 1), rel_tol=1e-9)
    assert fused[0].doc_id == "d1"


def test_hybrid_rrf_rerank_beats_dense_only_on_exact_identifiers(seeded_database):
    """Prove Hybrid+RRF+Rerank achieves higher MRR / Top-1 accuracy than Dense-only
    on exact error-code and commit-SHA queries under tenant RLS."""
    retriever = HybridRetriever()

    exact_identifier_queries = [
        # (tenant_id, query, expected_doc_id)
        ("tenant_payments", "7f3c91a4e2b1", "pay-rb-001"),
        ("tenant_payments", "c91d44b8f012", "pay-pm-002"),
        ("tenant_payments", "e4a8021d9f33", "pay-rb-003"),
        ("tenant_payments", "5b7e209a11c4", "pay-rb-004"),
        ("tenant_payments", "a19f004c7e88", "pay-pm-005"),
        ("tenant_payments", "3d81ab6c209f", "pay-rb-006"),
        ("tenant_payments", "SQLSTATE 53300", "pay-rb-001"),
        ("tenant_payments", "PRISMA_P2024", "pay-pm-005"),
        ("tenant_logistics", "92bc41e0a7d5", "log-rb-013"),
        ("tenant_logistics", "61fe88c3d20a", "log-pm-014"),
        ("tenant_logistics", "44a9e1f08b72", "log-rb-015"),
        ("tenant_logistics", "88d0c72b5e11", "log-rb-016"),
    ]

    dense_rr_sum = 0.0
    hybrid_rr_sum = 0.0
    rerank_rr_sum = 0.0

    for tenant_id, query, expected_doc in exact_identifier_queries:
        dense_res = retriever.retrieve(tenant_id, query, mode="dense_only", top_k=5)
        hybrid_res = retriever.retrieve(tenant_id, query, mode="hybrid_rrf", top_k=5)
        rerank_res = retriever.retrieve(tenant_id, query, mode="hybrid_rrf_rerank", top_k=5)

        # Ensure strict tenant isolation in all retrieval modes
        for bundle in (dense_res, hybrid_res, rerank_res):
            assert all(c.tenant_id == tenant_id for c in bundle)

        def rr(items) -> float:
            for i, c in enumerate(items, start=1):
                if c.doc_id == expected_doc:
                    return 1.0 / i
            return 0.0

        dense_rr_sum += rr(dense_res)
        hybrid_rr_sum += rr(hybrid_res)
        rerank_rr_sum += rr(rerank_res)

    n = len(exact_identifier_queries)
    dense_mrr = dense_rr_sum / n
    hybrid_mrr = hybrid_rr_sum / n
    rerank_mrr = rerank_rr_sum / n

    assert rerank_mrr > dense_mrr, (
        f"Expected Hybrid+RRF+Rerank MRR ({rerank_mrr:.3f}) > Dense-only MRR ({dense_mrr:.3f})"
    )
    assert hybrid_mrr > dense_mrr, (
        f"Expected Hybrid+RRF MRR ({hybrid_mrr:.3f}) > Dense-only MRR ({dense_mrr:.3f})"
    )
    assert rerank_mrr >= 0.85, f"Expected strong rerank MRR >= 0.85, got {rerank_mrr:.3f}"


def test_rerank_scores_are_calibrated_in_unit_interval(seeded_database):
    retriever = HybridRetriever()
    results = retriever.retrieve(
        "tenant_payments",
        "checkout-api SQLSTATE 53300 too many clients pgbouncer pool_mode",
        service_filter="checkout-api",
        mode="hybrid_rrf_rerank",
        top_k=5,
    )
    assert len(results) >= 1
    assert results[0].doc_id == "pay-rb-001"
    for item in results:
        assert item.rerank_score is not None
        assert 0.0 <= item.rerank_score <= 1.0
