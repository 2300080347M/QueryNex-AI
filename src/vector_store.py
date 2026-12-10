"""FAISS cosine-similarity index (inner product over normalised vectors) with safe persistence."""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from src.document_builder import Document

logger = logging.getLogger(__name__)


def corpus_fingerprint(documents: list[Document], model_name: str) -> str:
    """Changes whenever the model, any document text or any row mapping changes."""
    payload = json.dumps([model_name, [asdict(d) for d in documents]], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


class VectorStore:
    def __init__(self, index: faiss.Index, documents: list[Document], fingerprint: str) -> None:
        if index.ntotal != len(documents):
            raise ValueError("Index size does not match the number of documents")
        self.index = index
        self.documents = documents  # position i corresponds to FAISS vector i
        self.fingerprint = fingerprint

    @classmethod
    def build(cls, documents: list[Document], vectors: np.ndarray, fingerprint: str) -> "VectorStore":
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if not documents or vectors.ndim != 2 or len(vectors) != len(documents):
            raise ValueError("Need one vector per document and at least one document")
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(index, documents, fingerprint)

    def search(self, query: np.ndarray, top_k: int) -> list[tuple[Document, float]]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        query = np.ascontiguousarray(query, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self.index.d:
            raise ValueError("Query dimension does not match the index")
        scores, positions = self.index.search(query, min(top_k, self.index.ntotal))
        return [
            (self.documents[i], float(s)) for s, i in zip(scores[0], positions[0]) if i >= 0
        ]

    def save(self, root: Path) -> None:
        """Write to a temporary folder first so a crash never leaves a half-written index."""
        root.mkdir(parents=True, exist_ok=True)
        temp = Path(tempfile.mkdtemp(dir=root, prefix=".tmp-"))
        try:
            faiss.write_index(self.index, str(temp / "index.faiss"))
            (temp / "documents.json").write_text(
                json.dumps({"fingerprint": self.fingerprint,
                            "documents": [asdict(d) for d in self.documents]}),
                encoding="utf-8",
            )
            target = root / self.fingerprint
            shutil.rmtree(target, ignore_errors=True)
            temp.replace(target)
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    @classmethod
    def load(cls, root: Path, fingerprint: str) -> "VectorStore | None":
        """Return the stored index only if it matches the fingerprint and is intact."""
        folder = root / fingerprint
        if not folder.is_dir():
            return None
        try:
            payload = json.loads((folder / "documents.json").read_text(encoding="utf-8"))
            if payload["fingerprint"] != fingerprint:
                return None
            documents = [Document(**d) for d in payload["documents"]]
            return cls(faiss.read_index(str(folder / "index.faiss")), documents, fingerprint)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            logger.warning("Stored index %s is unreadable; rebuilding", fingerprint)
            return None
