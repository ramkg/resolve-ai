"""CPU-friendly Cross-Encoder reranker (Xenova/ms-marco-MiniLM-L-6-v2 via fastembed).

Scores top-20 RRF candidates jointly against the query and applies sigmoid calibration
into [0.0, 1.0] to produce top-5 evidence chunks.
"""

from __future__ import annotations

import logging
import math
from functools import lru_cache
from typing import Sequence

from resolveai.config import Settings, get_settings
from resolveai.retrieval.bm25_rrf import tokenize_technical

logger = logging.getLogger(__name__)


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


class BaseReranker:
    model_name: str = "base"

    def score_pairs(self, query: str, documents: Sequence[str]) -> list[float]:
        """Return calibrated relevance scores in [0.0, 1.0] aligned with `documents`."""
        raise NotImplementedError


class FastEmbedCrossEncoderReranker(BaseReranker):
    """ONNX CPU Cross-Encoder reranker via fastembed."""

    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name
        self._model = TextCrossEncoder(model_name=model_name)

    def score_pairs(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        raw_scores = list(self._model.rerank(query, list(documents)))
        # Calibrate MS-MARCO cross-encoder logits to [0.0, 1.0] via sigmoid
        return [round(sigmoid(float(s)), 6) for s in raw_scores]


class LexicalCrossReranker(BaseReranker):
    """Deterministic CPU fallback reranker when ONNX cross-encoder cannot be loaded."""

    def __init__(self) -> None:
        self.model_name = "lexical-cross-fallback"

    def score_pairs(self, query: str, documents: Sequence[str]) -> list[float]:
        q_tokens = set(tokenize_technical(query))
        if not q_tokens:
            return [0.0 for _ in documents]

        scores: list[float] = []
        q_lower = query.lower()
        for doc in documents:
            d_tokens = set(tokenize_technical(doc))
            overlap = len(q_tokens & d_tokens)
            recall = overlap / len(q_tokens)
            exact_phrase_bonus = 0.2 if (len(q_lower) >= 6 and q_lower in doc.lower()) else 0.0
            raw = min(1.0, 0.85 * recall + exact_phrase_bonus)
            scores.append(round(raw, 6))
        return scores


def build_reranker(settings: Settings | None = None) -> BaseReranker:
    cfg = settings or get_settings()
    provider = cfg.reranker_provider.strip().lower()
    if provider == "lexical_cross":
        return LexicalCrossReranker()
    try:
        return FastEmbedCrossEncoderReranker(model_name=cfg.reranker_model)
    except Exception as exc:
        logger.warning(
            "FastEmbed Cross-Encoder unavailable (%s); using LexicalCrossReranker.", exc
        )
        return LexicalCrossReranker()


@lru_cache(maxsize=1)
def get_reranker() -> BaseReranker:
    return build_reranker()
