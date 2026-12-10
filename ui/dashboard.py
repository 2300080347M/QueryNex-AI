"""Overview of the active dataset and system configuration."""
from __future__ import annotations

import streamlit as st

from src.config import Settings
from ui.state import current_dataset


def render(settings: Settings) -> None:
    st.title("DataMind AI")
    st.caption("Intelligent Dataset Question Answering System")
    dataset = current_dataset()
    if dataset is None:
        return
    report, store = dataset.report, dataset.pipeline.retriever.store
    columns = st.columns(4)
    columns[0].metric("Records", report.final_rows, border=True)
    columns[1].metric("Columns", len(dataset.frame.columns), border=True)
    columns[2].metric("Indexed chunks", len(store.documents), border=True)
    columns[3].metric("Duplicates removed", report.duplicates_removed, border=True)

    left, right = st.columns([3, 2])
    with left.container(border=True):
        st.subheader("How an answer is produced")
        st.markdown(
            "1. Your question is embedded and matched against the indexed records.\n"
            f"2. Records scoring below **{settings.similarity_threshold:.2f}** are discarded. "
            "If none remain, the model is not called.\n"
            "3. The model sees only the remaining records and your question.\n"
            "4. Quotes, numbers and wording in its answer are checked against those records.\n"
            "5. Anything unsupported is replaced by the fixed fallback sentence."
        )
    with right.container(border=True):
        st.subheader("Active configuration")
        st.markdown(f"**Dataset**  \n`{dataset.name}`")
        st.markdown(f"**Embeddings**  \n`{dataset.pipeline.retriever.embedder.name}`")
        st.markdown(f"**Answer model**  \n`{dataset.pipeline.llm.name}`")
        st.markdown(f"**Index**  \nFAISS cosine, `{dataset.pipeline.fingerprint[:10]}`")

    if "category" in dataset.frame.columns:
        st.subheader("Records by category")
        st.bar_chart(dataset.frame["category"].value_counts(), horizontal=True, height=320)
