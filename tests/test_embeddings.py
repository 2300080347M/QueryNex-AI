import numpy as np
import pytest

from src.config import Settings
from src.embeddings import (CachedEmbedder, EmbeddingError, HashingEmbedder,
                            SentenceTransformerEmbedder)


def test_vectors_are_normalised_and_deterministic():
    embedder = HashingEmbedder()
    vectors = embedder.embed(["library timings", "hostel fee"])
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-6)
    np.testing.assert_array_equal(vectors, embedder.embed(["library timings", "hostel fee"]))


def test_cache_avoids_repeat_work(tmp_path):
    class Counting(HashingEmbedder):
        calls = 0

        def embed(self, texts):
            self.calls += 1
            return super().embed(texts)

    backend = Counting()
    cached = CachedEmbedder(backend, tmp_path)
    cached.embed(["a b"]), cached.embed(["a b"])
    cached.embed_query("hello"), cached.embed_query("hello")
    assert backend.calls == 2


def test_model_load_failure_is_reported(monkeypatch):
    import sentence_transformers

    def boom(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", boom)
    with pytest.raises(EmbeddingError):
        SentenceTransformerEmbedder("x").embed(["a"])


@pytest.mark.integration
def test_real_model_is_semantic():
    vectors = SentenceTransformerEmbedder(Settings.embedding_model).embed(
        ["cost of the dorms", "annual hostel fee", "library opening hours"])
    assert vectors.shape == (3, 384)
    assert vectors[0] @ vectors[1] > vectors[0] @ vectors[2]
