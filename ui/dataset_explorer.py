"""Upload or replace the dataset and inspect it."""
from __future__ import annotations

import streamlit as st

from src.config import Settings
from src.preprocessing import describe_columns
from ui.state import activate_dataset, current_dataset


def render(settings: Settings) -> None:
    st.title("Dataset Explorer")
    uploaded = st.file_uploader(
        f"Upload a CSV or JSON file (max {settings.max_file_mb} MB). It replaces the current dataset.",
        type=["csv", "json"],
    )
    # Index each upload once, not on every rerun.
    if uploaded is not None and st.session_state.get("upload_id") != uploaded.file_id:
        st.session_state.upload_id = uploaded.file_id
        if activate_dataset(settings, uploaded.getvalue(), uploaded.name):
            st.success(f"Now using {uploaded.name}. Chat history was cleared.")
    if st.button("Restore sample dataset") and activate_dataset(settings):
        st.success("Sample college FAQ restored.")

    dataset = current_dataset()
    if dataset is None:
        return
    report = dataset.report
    st.subheader(dataset.name)
    st.write(
        f"{report.final_rows} rows × {len(dataset.frame.columns)} columns. "
        f"Cleaning removed {report.duplicates_removed} duplicate and "
        f"{report.empty_rows_removed} empty rows; {report.missing_values} values are missing."
    )
    if report.empty_columns_removed:
        st.info("Dropped empty columns: " + ", ".join(report.empty_columns_removed))
    preview, schema = st.tabs(["Preview", "Columns and types"])
    with preview:
        query = st.text_input("Filter rows containing")
        frame = dataset.frame
        if query:
            mask = frame.fillna("").apply(
                lambda col: col.str.contains(query, case=False, regex=False)
            ).any(axis=1)
            frame = frame[mask]
        st.dataframe(frame, width="stretch", height=420)
    with schema:
        st.dataframe(describe_columns(dataset.frame), width="stretch", hide_index=True)
