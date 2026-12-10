"""Question -> retrieval -> relevance gate -> LLM -> grounding checks -> cited answer."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from src.config import FALLBACK_ANSWER, Settings
from src.document_builder import build_documents
from src.embeddings import CachedEmbedder, Embedder, HashingEmbedder, SentenceTransformerEmbedder
from src.grounding import looks_like_injection, validate_response
from src.llm_service import LLM, ExtractiveLLM, GroqLLM
from src.retriever import RetrievedDocument, Retriever
from src.vector_store import VectorStore, corpus_fingerprint

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 1000


@dataclass(frozen=True)
class RAGResult:
    question: str
    answer: str
    grounded: bool
    reason: str
    retrieved: list[RetrievedDocument] = field(default_factory=list)
    citations: dict[str, RetrievedDocument] = field(default_factory=dict)


class RAGPipeline:
    """Bound to exactly one dataset: build a new pipeline when the data changes."""

    def __init__(self, retriever: Retriever, llm: LLM, top_k: int = 4, threshold: float = 0.3) -> None:
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.threshold = threshold

    @property
    def fingerprint(self) -> str:
        return self.retriever.store.fingerprint

    def ask(self, question: str) -> RAGResult:
        """May raise LLMError or EmbeddingError for service failures."""
        question = question.strip()[:MAX_QUESTION_CHARS]
        retrieved = self.retriever.retrieve(question, self.top_k, self.threshold)

        def fallback(reason: str) -> RAGResult:
            logger.info("Fallback: %s", reason)
            return RAGResult(question, FALLBACK_ANSWER, False, reason, retrieved)

        relevant = [hit for hit in retrieved if hit.relevant]
        if not relevant:
            return fallback("No record reached the similarity threshold")
        safe = [hit for hit in relevant if not looks_like_injection(hit.document.text)]
        if not safe:
            return fallback("Matching records contained instruction-like text and were withheld")

        by_label = {f"S{i}": hit for i, hit in enumerate(safe, start=1)}
        sources = {label: hit.document.text for label, hit in by_label.items()}
        verdict = validate_response(self.llm.generate(question, sources), question, sources)
        if not verdict.grounded:
            return fallback(verdict.reason)
        return RAGResult(
            question, verdict.answer, True, verdict.reason, retrieved,
            {label: by_label[label] for label in verdict.cited},
        )


def create_embedder(settings: Settings) -> CachedEmbedder:
    backend: Embedder = (
        HashingEmbedder() if settings.offline
        else SentenceTransformerEmbedder(settings.embedding_model)
    )
    return CachedEmbedder(backend, settings.storage_dir / "embeddings")


def create_llm(settings: Settings, model: str | None = None) -> LLM:
    if settings.offline:
        return ExtractiveLLM()
    return GroqLLM(settings.groq_api_key, model or settings.groq_model)


def build_pipeline(
    frame: pd.DataFrame, settings: Settings, embedder: CachedEmbedder, llm: LLM
) -> RAGPipeline:
    """Index a cleaned DataFrame, reusing a stored index only if it matches this exact data."""
    documents = build_documents(frame, settings.chunk_size, settings.chunk_overlap)
    fingerprint = corpus_fingerprint(documents, embedder.name)
    index_root = settings.storage_dir / "indexes"
    store = VectorStore.load(index_root, fingerprint)
    if store is None:
        vectors = embedder.embed([d.text for d in documents])
        store = VectorStore.build(documents, vectors, fingerprint)
        store.save(index_root)
        logger.info("Built index %s with %d documents", fingerprint, len(documents))
    return RAGPipeline(Retriever(store, embedder), llm, settings.top_k, settings.similarity_threshold)
