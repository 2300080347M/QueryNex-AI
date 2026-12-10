"""Similarity scores and records behind the latest question."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.config import Settings
from ui.state import current_dataset, plain


def render(settings: Settings) -> None:
    st.title("Retrieval Insights")
    dataset = current_dataset()
    if dataset is None:
        return
    result = st.session_state.get("last_result")
    if result is None or not result.retrieved:
        st.info("Ask a question in AI Chat to see what was retrieved.")
        return
    threshold = dataset.pipeline.threshold
    st.markdown(f"**Question:** {plain(result.question)}")
    st.markdown(f"**Answer:** {plain(result.answer)}")
    st.caption(plain(result.reason))

    data = pd.DataFrame([{
        "record": f"row {h.document.row_id} / part {h.document.chunk_index + 1}",
        "similarity": h.score,
        "status": "Above threshold" if h.relevant else "Discarded",
    } for h in result.retrieved])
    bars = alt.Chart(data).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("similarity:Q", title="cosine similarity", scale=alt.Scale(domain=[min(0.0, data.similarity.min()), 1.0])),
        y=alt.Y("record:N", sort="-x", title=None),
        color=alt.Color("status:N", scale=alt.Scale(
            domain=["Above threshold", "Discarded"], range=["#4F46E5", "#9CA3AF"])),
        tooltip=["record", alt.Tooltip("similarity:Q", format=".3f"), "status"],
    )
    rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(
        color="#DC2626", strokeDash=[5, 4]).encode(x=alt.X("t:Q", title="cosine similarity"))
    st.altair_chart(bars + rule, width="stretch")
    st.caption(f"Dashed line: relevance threshold {threshold:.2f}")

    for hit in result.retrieved:
        with st.expander(f"Row {hit.document.row_id} · {hit.score:.3f} · {hit.document.doc_id}"):
            st.text(hit.document.text)
