from tests.conftest import FakeLLM


def test_retrieves_expected_record(make_pipeline):
    retriever = make_pipeline(FakeLLM()).retriever
    hits = retriever.retrieve("What are the library timings?", 3, 0.2)
    assert len(hits) == 3 and hits[0].document.row_id == 18 and hits[0].relevant
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_threshold_and_empty_question(make_pipeline):
    retriever = make_pipeline(FakeLLM()).retriever
    assert not any(h.relevant for h in retriever.retrieve("library timings", 3, 0.99))
    assert retriever.retrieve("   ", 3, 0.2) == []
