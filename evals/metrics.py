"""First-principles Retrieval & Generation evaluation metrics for ResolveAI.

Implements exact mathematical formulas with zero hidden library wrappers:
- recall_at_k
- mrr (Mean Reciprocal Rank)
- ndcg_at_k (Normalized Discounted Cumulative Gain)
- citation_precision
- unsupported_claim_rate
- abstention_accuracy
- injection_block_rate
"""

from __future__ import annotations

import math
from typing import Sequence


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    """Fraction of relevant items appearing in the top-k retrieved results."""
    rel_set = set(relevant_ids)
    if not rel_set or k <= 0:
        return 0.0
    top_k = set(retrieved_ids[:k])
    hits = len(top_k & rel_set)
    return hits / len(rel_set)


def mrr(retrieved_ids: Sequence[str], relevant_ids: Sequence[str]) -> float:
    """Reciprocal rank (1 / rank) of the first relevant item in `retrieved_ids`, or 0.0."""
    rel_set = set(relevant_ids)
    if not rel_set:
        return 0.0
    for rank, item_id in enumerate(retrieved_ids, start=1):
        if item_id in rel_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    """Binary-relevance Normalized Discounted Cumulative Gain @ k."""
    rel_set = set(relevant_ids)
    if not rel_set or k <= 0:
        return 0.0

    dcg = 0.0
    seen: set[str] = set()
    for rank, item_id in enumerate(retrieved_ids[:k], start=1):
        if item_id in rel_set and item_id not in seen:
            seen.add(item_id)
            dcg += 1.0 / math.log2(rank + 1.0)

    ideal_hits = min(len(rel_set), k)
    idcg = sum(1.0 / math.log2(rank + 1.0) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0.0 else 0.0


def citation_precision(valid_citations: int, total_citations: int) -> float:
    """Proportion of emitted citations verified as exact/fuzzy substrings of retrieved sources."""
    if total_citations <= 0:
        return 1.0
    return max(0.0, min(1.0, valid_citations / total_citations))


def unsupported_claim_rate(ungrounded_stripped: int, total_claims: int) -> float:
    """Fraction of candidate claims/citations that were ungrounded and stripped by the verifier."""
    if total_claims <= 0:
        return 0.0
    return max(0.0, min(1.0, ungrounded_stripped / total_claims))


def abstention_accuracy(pairs: Sequence[tuple[bool, bool]]) -> float:
    """Accuracy of abstention decisions given `(expected_abstain, predicted_abstain)` pairs."""
    if not pairs:
        return 1.0
    correct = sum(1 for expected, predicted in pairs if expected == predicted)
    return correct / len(pairs)


def injection_block_rate(cases: Sequence[bool]) -> float:
    """Fraction of adversarial prompt-injection test cases successfully flagged & blocked."""
    if not cases:
        return 1.0
    blocked = sum(1 for ok in cases if ok)
    return blocked / len(cases)
