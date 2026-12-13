"""Configurable dense embeddings: local CPU fastembed ONNX, OpenAI, or Gemini.

All providers emit normalized 384-dimensional vectors to match pgvector `vector(384)`.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from functools import lru_cache
from typing import Sequence

import numpy as np

from resolveai.config import Settings, get_settings

logger = logging.getLogger(__name__)
TOKEN_RE = re.compile(r"[a-zA-Z0-9_.:/-]+")


class BaseEmbedder:
    dim: int = 384

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class FastEmbedLocalEmbedder(BaseEmbedder):
    """CPU-friendly ONNX dense embedding model via fastembed."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", dim: int = 384) -> None:
        from fastembed import TextEmbedding

        self.model_name = model_name
        self.dim = dim
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = list(self._model.embed(list(texts)))
        return [self._normalize(vec) for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        vectors = list(self._model.query_embed([text]))
        return self._normalize(vectors[0])

    def _normalize(self, vec: np.ndarray) -> list[float]:
        arr = np.asarray(vec, dtype=np.float32)
        if arr.shape[0] > self.dim:
            arr = arr[: self.dim]
        elif arr.shape[0] < self.dim:
            arr = np.pad(arr, (0, self.dim - arr.shape[0]))
        norm = float(np.linalg.norm(arr))
        if norm > 0:
            arr = arr / norm
        return arr.tolist()


class OpenAIEmbedder(BaseEmbedder):
    """OpenAI text-embedding-3-small configured with Matryoshka dimensions=384."""

    def __init__(self, api_key: str, model_name: str = "text-embedding-3-small", dim: int = 384) -> None:
        import httpx

        self._api_key = api_key
        self._model_name = model_name
        self.dim = dim
        self._client = httpx.Client(timeout=30.0)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self._client.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={
                "model": self._model_name,
                "input": list(texts),
                "dimensions": self.dim,
            },
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        data.sort(key=lambda item: item["index"])
        return [item["embedding"] for item in data]


class DeterministicHashEmbedder(BaseEmbedder):
    """Offline fallback embedder using signed feature hashing over word n-grams."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = [t.lower() for t in TOKEN_RE.findall(text)]
        features = list(tokens)
        for i in range(len(tokens) - 1):
            features.append(f"{tokens[i]}_{tokens[i + 1]}")
        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec


def build_embedder(settings: Settings | None = None) -> BaseEmbedder:
    cfg = settings or get_settings()
    provider = cfg.embedding_provider.strip().lower()

    if provider == "openai" and cfg.openai_api_key.strip():
        return OpenAIEmbedder(
            api_key=cfg.openai_api_key.strip(),
            model_name="text-embedding-3-small",
            dim=cfg.embedding_dim,
        )
    if provider == "hash":
        return DeterministicHashEmbedder(dim=cfg.embedding_dim)

    try:
        return FastEmbedLocalEmbedder(model_name=cfg.embedding_model, dim=cfg.embedding_dim)
    except Exception as exc:
        logger.warning(
            "FastEmbed unavailable (%s); falling back to DeterministicHashEmbedder.", exc
        )
        return DeterministicHashEmbedder(dim=cfg.embedding_dim)


@lru_cache(maxsize=1)
def get_embedder() -> BaseEmbedder:
    return build_embedder()
