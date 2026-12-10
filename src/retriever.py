"""Retrieve the top-k records and apply the relevance threshold."""
from __future__ import annotations

from dataclasses import dataclass

from src.document_builder import Document
from src.embeddings import CachedEmbedder
from src.vector_store import VectorStore


@dataclass(frozen=True)
class RetrievedDocument:
    document: Document
    score: float
    relevant: bool


class Retriever:
    def __init__(self, store: VectorStore, embedder: CachedEmbedder) -> None:
        self.store = store
        self.embedder = embedder

    def retrieve(self, question: str, top_k: int, threshold: float) -> list[RetrievedDocument]:
        """All top-k hits, each flagged with whether it clears the threshold."""
        if not question.strip():
            return []
        hits = self.store.search(self.embedder.embed_query(question), top_k)
        return [RetrievedDocument(doc, score, score >= threshold) for doc, score in hits]
