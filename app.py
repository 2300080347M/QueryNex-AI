"""DataMind AI entry point: streamlit run app.py"""
from __future__ import annotations

from dataclasses import replace
from functools import partial

import streamlit as st

from src.config import load_settings, setup_logging
from src.rag_pipeline import create_llm
from ui import chat_interface, dashboard, dataset_explorer, evaluation_page, retrieval_insights
from ui.state import activate_dataset

st.set_page_config(page_title="DataMind AI", page_icon="🧠", layout="wide")
setup_logging()

try:
    settings = load_settings()
except ValueError as exc:
    st.error(f"Configuration error: {exc}")
    st.stop()

with st.sidebar:
    st.markdown("### 🧠 DataMind AI")
    if settings.offline:
        st.warning("Offline demo mode: keyword matching, no language model.")
    else:
        model = st.selectbox("Answer model", settings.groq_model_options)
        settings = replace(settings, groq_model=model)
        if not settings.groq_api_key:
            st.error("GROQ_API_KEY is not set.")

pages = [
    st.Page(partial(module.render, settings), title=title, icon=icon, url_path=path, default=path == "dashboard")
    for module, title, icon, path in (
        (dashboard, "Dashboard", ":material/dashboard:", "dashboard"),
        (dataset_explorer, "Dataset Explorer", ":material/table:", "dataset"),
        (chat_interface, "AI Chat", ":material/forum:", "chat"),
        (retrieval_insights, "Retrieval Insights", ":material/query_stats:", "insights"),
        (evaluation_page, "Evaluation Center", ":material/fact_check:", "evaluation"),
    )
]
navigation = st.navigation(pages)

if "dataset" not in st.session_state:
    st.session_state.messages = []
    activate_dataset(settings)

dataset = st.session_state.get("dataset")
if dataset and not settings.offline and dataset.pipeline.llm.name != settings.groq_model:
    dataset.pipeline.llm = create_llm(settings)

navigation.run()
