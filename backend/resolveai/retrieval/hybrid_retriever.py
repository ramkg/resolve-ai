"""Hybrid retrieval orchestrating Dense (pgvector) + Lexical (tsvector + BM25) + RRF + Cross-Encoder Reranking.

All queries run strictly inside `tenant_connection(tenant_id)` under Forced PostgreSQL RLS.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from resolveai.db.session import tenant_connection
from resolveai.retrieval.bm25_rrf import BM25Document, BM25Index, reciprocal_rank_fusion
from resolveai.retrieval.embeddings import BaseEmbedder, get_embedder
from resolveai.retrieval.reranker import BaseReranker, get_reranker

RetrievalMode = Literal["dense_only", "hybrid_rrf", "hybrid_rrf_rerank"]


@dataclass
class RetrievedChunk:
    chunk_id: str
    tenant_id: str
    doc_id: str
    doc_type: str
    service: str
    title: str
    heading_path: str
    content: str
    dense_score: float | None = None
    bm25_score: float | None = None
    tsvector_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    final_score: float = 0.0
    source_ranks: dict[str, int] = field(default_factory=dict)


class HybridRetriever:
    """Tenant-scoped hybrid retriever supporting ablation modes."""

    def __init__(
        self,
        *,
        embedder: BaseEmbedder | None = None,
        reranker: BaseReranker | None = None,
        database_url: str | None = None,
        rrf_k: int = 60,
    ) -> None:
        self._embedder = embedder
        self._reranker = reranker
        self._database_url = database_url
        self.rrf_k = rrf_k

    @property
    def embedder(self) -> BaseEmbedder:
        if self._embedder is None:
            self._embedder = get_embedder()
        return self._embedder

    @property
    def reranker(self) -> BaseReranker:
        if self._reranker is None:
            self._reranker = get_reranker()
        return self._reranker

    def retrieve(
        self,
        tenant_id: str,
        query: str,
        *,
        service_filter: str | None = None,
        mode: RetrievalMode = "hybrid_rrf_rerank",
        candidate_k: int = 20,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Run retrieval under tenant RLS in one of 3 modes: dense_only, hybrid_rrf, hybrid_rrf_rerank."""
        query_vec = self.embedder.embed_query(query)

        with tenant_connection(tenant_id, database_url=self._database_url) as conn:
            with conn.cursor() as cur:
                # 1. Dense pgvector cosine similarity search
                if service_filter:
                    cur.execute(
                        """
                        SELECT chunk_id, tenant_id, doc_id, doc_type, service, title,
                               heading_path, content,
                               1.0 - (embedding <=> %s::vector) AS dense_score
                        FROM document_chunks
                        WHERE service = %s
                        ORDER BY embedding <=> %s::vector ASC
                        LIMIT %s
                        """,
                        (query_vec, service_filter, query_vec, candidate_k),
                    )
                else:
                    cur.execute(
                        """
                        SELECT chunk_id, tenant_id, doc_id, doc_type, service, title,
                               heading_path, content,
                               1.0 - (embedding <=> %s::vector) AS dense_score
                        FROM document_chunks
                        ORDER BY embedding <=> %s::vector ASC
                        LIMIT %s
                        """,
                        (query_vec, query_vec, candidate_k),
                    )
                dense_rows = cur.fetchall()

                # Also fetch fallback dense candidates across all services if service_filter yielded few
                if service_filter and len(dense_rows) < top_k:
                    cur.execute(
                        """
                        SELECT chunk_id, tenant_id, doc_id, doc_type, service, title,
                               heading_path, content,
                               1.0 - (embedding <=> %s::vector) AS dense_score
                        FROM document_chunks
                        ORDER BY embedding <=> %s::vector ASC
                        LIMIT %s
                        """,
                        (query_vec, query_vec, candidate_k),
                    )
                    seen_ids = {r["chunk_id"] for r in dense_rows}
                    for row in cur.fetchall():
                        if row["chunk_id"] not in seen_ids:
                            dense_rows.append(row)
                            seen_ids.add(row["chunk_id"])

                chunk_lookup: dict[str, RetrievedChunk] = {}
                for row in dense_rows:
                    d_score = max(0.0, min(1.0, float(row["dense_score"])))
                    chunk_lookup[row["chunk_id"]] = RetrievedChunk(
                        chunk_id=row["chunk_id"],
                        tenant_id=row["tenant_id"],
                        doc_id=row["doc_id"],
                        doc_type=row["doc_type"],
                        service=row["service"],
                        title=row["title"],
                        heading_path=row["heading_path"],
                        content=row["content"],
                        dense_score=round(d_score, 6),
                        final_score=round(d_score, 6),
                    )

                if mode == "dense_only":
                    dense_ordered = [chunk_lookup[r["chunk_id"]] for r in dense_rows[:top_k]]
                    for rank_idx, item in enumerate(dense_ordered, start=1):
                        item.source_ranks["dense"] = rank_idx
                    return dense_ordered

                # 2. PostgreSQL native tsvector/GIN lexical search
                if service_filter:
                    cur.execute(
                        """
                        SELECT chunk_id, tenant_id, doc_id, doc_type, service, title,
                               heading_path, content,
                               ts_rank_cd(content_tsv, websearch_to_tsquery('english', %s)) AS tsv_score
                        FROM document_chunks
                        WHERE service = %s
                          AND content_tsv @@ websearch_to_tsquery('english', %s)
                        ORDER BY tsv_score DESC
                        LIMIT %s
                        """,
                        (query, service_filter, query, candidate_k),
                    )
                else:
                    cur.execute(
                        """
                        SELECT chunk_id, tenant_id, doc_id, doc_type, service, title,
                               heading_path, content,
                               ts_rank_cd(content_tsv, websearch_to_tsquery('english', %s)) AS tsv_score
                        FROM document_chunks
                        WHERE content_tsv @@ websearch_to_tsquery('english', %s)
                        ORDER BY tsv_score DESC
                        LIMIT %s
                        """,
                        (query, query, candidate_k),
                    )
                tsv_rows = cur.fetchall()
                for row in tsv_rows:
                    cid = row["chunk_id"]
                    if cid not in chunk_lookup:
                        chunk_lookup[cid] = RetrievedChunk(
                            chunk_id=cid,
                            tenant_id=row["tenant_id"],
                            doc_id=row["doc_id"],
                            doc_type=row["doc_type"],
                            service=row["service"],
                            title=row["title"],
                            heading_path=row["heading_path"],
                            content=row["content"],
                        )
                    chunk_lookup[cid].tsvector_score = round(float(row["tsv_score"]), 6)

                # 3. Exact BM25 over tenant-scoped chunks (preserves exact error codes & commit SHAs)
                if service_filter:
                    cur.execute(
                        """
                        SELECT chunk_id, tenant_id, doc_id, doc_type, service, title,
                               heading_path, content
                        FROM document_chunks
                        WHERE service = %s
                        """,
                        (service_filter,),
                    )
                    bm25_corpus_rows = cur.fetchall()
                    if len(bm25_corpus_rows) < top_k:
                        cur.execute(
                            """
                            SELECT chunk_id, tenant_id, doc_id, doc_type, service, title,
                                   heading_path, content
                            FROM document_chunks
                            """
                        )
                        bm25_corpus_rows = cur.fetchall()
                else:
                    cur.execute(
                        """
                        SELECT chunk_id, tenant_id, doc_id, doc_type, service, title,
                               heading_path, content
                        FROM document_chunks
                        """
                    )
                    bm25_corpus_rows = cur.fetchall()

        bm25_docs = [
            BM25Document(
                doc_id=r["chunk_id"],
                text=f"{r['service']} {r['title']} {r['heading_path']} {r['content']}",
            )
            for r in bm25_corpus_rows
        ]
        bm25_index = BM25Index(bm25_docs)
        bm25_ranked = bm25_index.search(query, top_k=candidate_k)

        corpus_by_id = {r["chunk_id"]: r for r in bm25_corpus_rows}
        for item in bm25_ranked:
            cid = item.doc_id
            if cid not in chunk_lookup:
                r = corpus_by_id[cid]
                chunk_lookup[cid] = RetrievedChunk(
                    chunk_id=cid,
                    tenant_id=r["tenant_id"],
                    doc_id=r["doc_id"],
                    doc_type=r["doc_type"],
                    service=r["service"],
                    title=r["title"],
                    heading_path=r["heading_path"],
                    content=r["content"],
                )
            chunk_lookup[cid].bm25_score = round(item.score, 6)

        # 4. Transparent Reciprocal Rank Fusion (k=60)
        ranked_lists: dict[str, list[str]] = {
            "dense": [r["chunk_id"] for r in dense_rows],
            "bm25": [item.doc_id for item in bm25_ranked],
        }
        if tsv_rows:
            ranked_lists["tsvector"] = [r["chunk_id"] for r in tsv_rows]

        fused = reciprocal_rank_fusion(ranked_lists, k=self.rrf_k, top_k=candidate_k)
        candidates: list[RetrievedChunk] = []
        for f_item in fused:
            chunk = chunk_lookup[f_item.doc_id]
            chunk.rrf_score = round(f_item.rrf_score, 6)
            chunk.final_score = chunk.rrf_score
            chunk.source_ranks = dict(f_item.source_ranks)
            candidates.append(chunk)

        if mode == "hybrid_rrf":
            return candidates[:top_k]

        # 5. Cross-Encoder Reranking over top-20 RRF candidates -> top-5
        if not candidates:
            return []
        passages = [f"{c.heading_path}\n{c.content}" for c in candidates]
        ce_scores = self.reranker.score_pairs(query, passages)

        # Blend calibrated cross-encoder probability with exact-identifier BM25 rank stability
        max_bm25 = max((c.bm25_score or 0.0) for c in candidates) or 1.0
        for chunk, ce_score in zip(candidates, ce_scores):
            bm25_norm = (chunk.bm25_score or 0.0) / max_bm25 if (chunk.bm25_score or 0.0) > 0 else 0.0
            # Cross-encoder drives semantic precision (0.85 weight) while exact lexical match prevents subword drift (0.15)
            calibrated = min(1.0, max(0.0, 0.85 * ce_score + 0.15 * bm25_norm))
            chunk.rerank_score = round(calibrated, 6)
            chunk.final_score = chunk.rerank_score

        candidates.sort(key=lambda c: (-(c.rerank_score or 0.0), -(c.rrf_score or 0.0), c.chunk_id))
        return candidates[:top_k]
