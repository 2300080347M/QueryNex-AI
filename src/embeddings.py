"""Embedding backends. All return L2-normalised float32 vectors."""
from __future__ import annotations

import hashlib
import logging
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

logger = logging.getLogger(__name__)

STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how i if in is it its me my of on or "
    "our that the their there this to was we what when where which who will with you your am any "
    "about tell please get".split()
)


class EmbeddingError(RuntimeError):
    """The embedding model could not be loaded or used."""


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


class SentenceTransformerEmbedder:
    """all-MiniLM-L6-v2 (or another Sentence Transformers model), loaded on first use."""

    def __init__(self, model_name: str) -> None:
        self.name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.name)
            except Exception as exc:  # network, disk and library errors vary widely
                logger.exception("Embedding model load failed")
                raise EmbeddingError(
                    f"Could not load '{self.name}'. The first run needs internet access to "
                    "huggingface.co to download it. Set APP_MODE=offline for a keyword-only demo."
                ) from exc
        return self._model

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._load().encode(list(texts), show_progress_bar=False, convert_to_numpy=True)
        return normalize(vectors)


class HashingEmbedder:
    """Deterministic bag-of-words hashing. NOT semantic: for tests and offline demos only."""

    name = "offline-hashing-v1"

    def __init__(self, dimension: int = 1024) -> None:
        self.dimension = dimension

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                token = token[:-1] if len(token) > 3 and token.endswith("s") else token
                slot = int.from_bytes(hashlib.md5(token.encode()).digest()[:4], "big")
                vectors[row, slot % self.dimension] += 1.0
        return normalize(vectors)


class CachedEmbedder:
    """Caches corpus embeddings on disk and query embeddings in memory."""

    def __init__(self, backend: Embedder, cache_dir: Path) -> None:
        self.backend = backend
        self.name = backend.name
        self.cache_dir = cache_dir
        self._query = lru_cache(maxsize=256)(self._embed_one)

    def _embed_one(self, text: str) -> np.ndarray:
        return self.backend.embed([text])

    def embed_query(self, text: str) -> np.ndarray:
        return self._query(text.strip()).copy()

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        key = hashlib.sha256("\x1f".join([self.name, *texts]).encode()).hexdigest()
        path = self.cache_dir / f"{key}.npy"
        if path.exists():
            try:
                cached = np.load(path, allow_pickle=False)
                if len(cached) == len(texts):
                    logger.info("Embedding cache hit (%d vectors)", len(texts))
                    return cached
            except (OSError, ValueError):
                logger.warning("Ignoring corrupt embedding cache %s", path.name)
        vectors = self.backend.embed(texts)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(f".{os.getpid()}.tmp.npy")
        np.save(temp, vectors)
        temp.replace(path)
        return vectors
