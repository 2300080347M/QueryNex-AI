import pandas as pd
import pytest

from src.document_builder import build_documents, chunk_text


def test_documents_preserve_columns_ids_and_metadata(sample_frame):
    documents = build_documents(sample_frame)
    assert len({d.doc_id for d in documents}) == len(documents) == 31
    first = documents[0]
    assert first.row_id == 1 and "question:" in first.text and "answer:" in first.text
    assert first.metadata["category"] == "Admissions"
    assert not any("department: None" in d.text or "department: nan" in d.text for d in documents)


def test_long_records_are_chunked_without_loss():
    words = [f"w{i}" for i in range(600)]
    frame = pd.DataFrame({"body": [" ".join(words)]}, index=[7])
    documents = build_documents(frame, size=300, overlap=50)
    assert len(documents) > 1
    assert all(len(d.text) <= 300 and d.row_id == 7 and d.chunk_count == len(documents) for d in documents)
    assert set(words) <= set(" ".join(d.text for d in documents).split())


def test_bad_chunk_settings():
    with pytest.raises(ValueError):
        chunk_text("abc", size=10, overlap=10)
