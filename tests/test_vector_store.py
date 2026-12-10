import numpy as np
import pytest

from src.document_builder import Document
from src.vector_store import VectorStore, corpus_fingerprint


def make_docs(*texts):
    return [Document(f"d{i}", i + 1, 0, 1, t) for i, t in enumerate(texts)]


def test_cosine_search_order_and_mapping():
    vectors = np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    store = VectorStore.build(make_docs("a", "b", "c"), vectors, "f")
    hits = store.search(np.array([0, 1], dtype=np.float32), 5)
    assert [d.text for d, _ in hits] == ["b", "c", "a"]
    assert [round(s, 2) for _, s in hits] == [1.0, 0.8, 0.0]


def test_persistence_roundtrip_and_stale_rejection(tmp_path):
    docs = make_docs("a")
    fingerprint = corpus_fingerprint(docs, "m")
    VectorStore.build(docs, np.ones((1, 2), dtype=np.float32), fingerprint).save(tmp_path)
    assert VectorStore.load(tmp_path, fingerprint).documents == docs
    assert corpus_fingerprint(make_docs("changed"), "m") != fingerprint
    assert corpus_fingerprint(docs, "other-model") != fingerprint
    assert VectorStore.load(tmp_path, "unknown") is None
    (tmp_path / fingerprint / "index.faiss").write_bytes(b"junk")
    assert VectorStore.load(tmp_path, fingerprint) is None


def test_invalid_input():
    with pytest.raises(ValueError):
        VectorStore.build([], np.empty((0, 2), dtype=np.float32), "f")
    store = VectorStore.build(make_docs("a"), np.ones((1, 2), dtype=np.float32), "f")
    with pytest.raises(ValueError):
        store.search(np.ones(3), 1)
    with pytest.raises(ValueError):
        store.search(np.ones(2), 0)
