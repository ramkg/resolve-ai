"""First-principles Okapi BM25 and Reciprocal Rank Fusion (RRF, k=60).

No hidden framework wrappers: exact tokenization, IDF, BM25 scoring, and RRF math
are implemented transparently and unit-tested directly.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

EXACT_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.:/-]*")
SUBTOKEN_SPLIT_RE = re.compile(r"[_.:/-]+")


def tokenize_technical(text: str) -> list[str]:
    """Tokenize technical SRE text while preserving exact error codes & commit SHAs.

    Emits both full compound tokens (e.g. `err_kafka_rebalance_storm`, `7f3c91a4e2b1`,
    `sqlstate`, `53300`) and component subtokens so both exact identifiers and natural
    language queries score cleanly under BM25.
    """
    tokens: list[str] = []
    for raw in EXACT_TOKEN_RE.findall(text.lower()):
        cleaned = raw.strip(".:/-_")
        if not cleaned:
            continue
        tokens.append(cleaned)
        parts = [p for p in SUBTOKEN_SPLIT_RE.split(cleaned) if p and p != cleaned]
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


@dataclass(frozen=True)
class BM25Document:
    doc_id: str
    text: str


@dataclass(frozen=True)
class RankedItem:
    doc_id: str
    score: float
    rank: int


class BM25Index:
    """Exact Okapi BM25 scorer with smoothed Robertson-Sparck Jones IDF."""

    def __init__(
        self,
        documents: Sequence[BM25Document],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.doc_ids: list[str] = [d.doc_id for d in documents]
        self.n_docs = len(documents)

        self._tf: list[Counter[str]] = []
        self._doc_len: list[int] = []
        self._df: Counter[str] = Counter()

        for doc in documents:
            toks = tokenize_technical(doc.text)
            counts = Counter(toks)
            self._tf.append(counts)
            self._doc_len.append(len(toks))
            for term in counts:
                self._df[term] += 1

        self.avgdl = (sum(self._doc_len) / self.n_docs) if self.n_docs > 0 else 0.0

    def idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        if self.n_docs == 0:
            return 0.0
        return math.log(((self.n_docs - df + 0.5) / (df + 0.5)) + 1.0)

    def score_document(self, doc_idx: int, query_terms: Sequence[str]) -> float:
        if self.n_docs == 0 or self.avgdl == 0.0:
            return 0.0
        tf_map = self._tf[doc_idx]
        dl = self._doc_len[doc_idx]
        norm = 1.0 - self.b + self.b * (dl / self.avgdl)

        score = 0.0
        for term in query_terms:
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            term_idf = self.idf(term)
            numerator = tf * (self.k1 + 1.0)
            denominator = tf + self.k1 * norm
            score += term_idf * (numerator / denominator)
        return score

    def search(self, query: str, *, top_k: int = 20) -> list[RankedItem]:
        query_terms = tokenize_technical(query)
        if not query_terms or self.n_docs == 0:
            return []

        scored: list[tuple[float, str]] = []
        for idx, doc_id in enumerate(self.doc_ids):
            val = self.score_document(idx, query_terms)
            if val > 0.0:
                scored.append((val, doc_id))

        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [
            RankedItem(doc_id=doc_id, score=val, rank=i + 1)
            for i, (val, doc_id) in enumerate(scored[:top_k])
        ]


@dataclass(frozen=True)
class FusedItem:
    doc_id: str
    rrf_score: float
    rank: int
    source_ranks: dict[str, int] = field(default_factory=dict)


def reciprocal_rank_fusion(
    ranked_lists: dict[str, Sequence[str]],
    *,
    k: int = 60,
    top_k: int = 20,
) -> list[FusedItem]:
    """Compute Reciprocal Rank Fusion: score(d) = sum_i 1.0 / (k + rank_i).

    Ranks are 1-indexed. Duplicate doc_ids within a single input list keep their best rank.
    """
    if k < 0:
        raise ValueError("RRF constant k must be >= 0")

    scores: dict[str, float] = {}
    ranks_by_doc: dict[str, dict[str, int]] = {}

    for source_name, doc_ids in ranked_lists.items():
        seen_in_source: set[str] = set()
        for idx, doc_id in enumerate(doc_ids):
            if doc_id in seen_in_source:
                continue
            seen_in_source.add(doc_id)
            rank_1based = idx + 1
            scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank_1based))
            ranks_by_doc.setdefault(doc_id, {})[source_name] = rank_1based

    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [
        FusedItem(
            doc_id=doc_id,
            rrf_score=score,
            rank=i + 1,
            source_ranks=ranks_by_doc[doc_id],
        )
        for i, (doc_id, score) in enumerate(ordered[:top_k])
    ]
