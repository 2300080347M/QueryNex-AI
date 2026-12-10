
"""Dataset information page - no raw dataset exposure."""

import streamlit as st

from ui.state import current_dataset


def render(settings) -> None:
    st.title("📚 Dataset Information")

    dataset = current_dataset()

    if dataset is None:
        st.warning("No dataset is currently loaded.")
        return

    st.success("Your dataset is successfully connected to DataMind AI.")

    col1, col2 = st.columns(2)

    col1.metric("Total Records", dataset.report.final_rows)
    col2.metric(
        "Indexed Documents",
        len(dataset.pipeline.retriever.store.documents),
    )

    st.divider()

    st.subheader("Ready to Chat?")

    st.write(
        "Your dataset is processed and indexed internally. "
        "You can ask questions and receive AI-generated answers "
        "supported by relevant dataset sources."
    )

    st.info(
        "For data privacy, raw dataset records and dataset previews "
        "are not displayed to users."
    )
