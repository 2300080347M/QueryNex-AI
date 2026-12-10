"""Chat with citations. Each question is answered independently of earlier turns."""
from __future__ import annotations

import streamlit as st

from src.config import Settings
from src.embeddings import EmbeddingError
from src.llm_service import LLMError
from src.rag_pipeline import RAGResult
from ui.state import current_dataset, plain


def _show(result: RAGResult) -> None:
    st.markdown(plain(result.answer))
    if not result.citations:
        st.caption(plain(result.reason))
        return
    with st.expander(f"Sources ({len(result.citations)})"):
        for label, hit in result.citations.items():
            st.markdown(f"**{label} · row {hit.document.row_id} · similarity {hit.score:.3f}**")
            st.text(hit.document.text)


def render(settings: Settings) -> None:
    st.title("AI Chat")
    dataset = current_dataset()
    if dataset is None:
        return
    left, right = st.columns([4, 1], vertical_alignment="bottom")
    left.caption(f"Answers come only from `{dataset.name}`. Ask complete questions; follow-ups are not linked.")
    if right.button("Clear conversation", width="stretch"):
        st.session_state.messages = []
        st.session_state.last_result = None

    for result in st.session_state.messages:
        st.chat_message("user").markdown(plain(result.question))
        with st.chat_message("assistant"):
            _show(result)

    question = st.chat_input("Ask about the dataset", max_chars=1000)
    if not question or not question.strip():
        return
    st.chat_message("user").markdown(plain(question))
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the dataset..."):
                result = dataset.pipeline.ask(question)
        except (LLMError, EmbeddingError) as exc:
            st.error(str(exc))
            return
        _show(result)
    st.session_state.messages.append(result)
    st.session_state.last_result = result
