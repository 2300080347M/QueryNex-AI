
"""QueryNex AI - Streamlit application entry point."""

from __future__ import annotations

import logging
from dataclasses import replace
from functools import partial

import streamlit as st

from src.config import load_settings, setup_logging
from src.rag_pipeline import create_llm

from ui import (
    chat_interface,
    dashboard,
    evaluation_page,
    retrieval_insights,
)

from ui.state import activate_dataset


# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="QueryNex AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

setup_logging()
logger = logging.getLogger(__name__)


# --------------------------------------------------
# LOAD SETTINGS
# --------------------------------------------------

try:
    settings = load_settings()

except Exception:
    logger.exception("Failed to load application settings.")

    st.error("Unable to load application configuration.")
    st.info(
        "Check your Streamlit Cloud secrets and environment variables."
    )
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 8px 0 16px 0;">
            <h2 style="margin-bottom: 4px;">🔍 QueryNex AI</h2>
            <p style="color: #9CA3AF; font-size: 13px;">
                Intelligent RAG-Based Question Answering System
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    if settings.offline:

        st.warning(
            "Offline demo mode is active. "
            "Answers use local keyword matching."
        )

    else:

        if not settings.groq_api_key:

            st.error("GROQ_API_KEY is not configured.")

            st.caption(
                "Add your API key under Streamlit Cloud → "
                "App settings → Secrets."
            )

            st.stop()

        selected_model = st.selectbox(
            "Answer Model",
            options=settings.groq_model_options,
            index=(
                settings.groq_model_options.index(settings.groq_model)
                if settings.groq_model in settings.groq_model_options
                else 0
            ),
            key="querynex_model",
        )

        settings = replace(
            settings,
            groq_model=selected_model,
        )


# --------------------------------------------------
# NAVIGATION
# Dataset Explorer intentionally excluded.
# --------------------------------------------------

pages = [
    st.Page(
        partial(dashboard.render, settings),
        title="Dashboard",
        icon=":material/dashboard:",
        url_path="dashboard",
        default=True,
    ),

    st.Page(
        partial(chat_interface.render, settings),
        title="AI Chat",
        icon=":material/forum:",
        url_path="chat",
    ),

    st.Page(
        partial(retrieval_insights.render, settings),
        title="Retrieval Insights",
        icon=":material/query_stats:",
        url_path="insights",
    ),

    st.Page(
        partial(evaluation_page.render, settings),
        title="Evaluation Center",
        icon=":material/fact_check:",
        url_path="evaluation",
    ),
]

navigation = st.navigation(pages)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# INITIALIZE DATASET
# --------------------------------------------------

if st.session_state.get("dataset") is None:

    try:
        with st.spinner("Initializing QueryNex AI..."):
            activate_dataset(settings)

    except Exception:
        logger.exception("Dataset initialization failed.")

        st.error(
            "QueryNex AI could not initialize its knowledge system."
        )

        st.warning(
            "Check the Streamlit Cloud logs for the exact error. "
            "Verify that your dataset and embedding dependencies "
            "are available."
        )

        st.stop()


# --------------------------------------------------
# UPDATE ANSWER MODEL
# --------------------------------------------------

dataset = st.session_state.get("dataset")

if (
    dataset is not None
    and not settings.offline
    and dataset.pipeline.llm.name != settings.groq_model
):

    try:
        with st.spinner("Updating answer model..."):
            dataset.pipeline.llm = create_llm(settings)

    except Exception:
        logger.exception("Failed to update the answer model.")

        st.error(
            "Unable to initialize the selected answer model. "
            "Check your Groq API configuration."
        )

        st.stop()


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

navigation.run()
