
"""QueryNex AI - Main dashboard."""

from __future__ import annotations

import streamlit as st


def render(settings) -> None:
    """Render the QueryNex AI landing dashboard."""

    # --------------------------------------------------
    # HEADER
    # --------------------------------------------------

    st.title("🔍 QueryNex AI")

    st.markdown(
        "**Intelligent RAG-Based Question Answering System**"
    )

    st.caption(
        "Ask Anything. Discover Knowledge. Verify Every Answer."
    )

    st.divider()

    # --------------------------------------------------
    # HERO SECTION
    # --------------------------------------------------

    st.markdown(
        """
        <div style="
            padding: 30px;
            border-radius: 14px;
            background: linear-gradient(120deg, #172554, #312e81);
            color: white;
            margin-bottom: 20px;
        ">
            <h1 style="color: white; margin-bottom: 12px;">
                Find Answers. Understand More.
            </h1>
            <p style="
                font-size: 16px;
                color: #e0e7ff;
                line-height: 1.7;
            ">
                Explore information through intelligent semantic search
                and AI-powered question answering. Ask questions naturally
                and receive relevant, context-aware responses.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------
    # WELCOME
    # --------------------------------------------------

    st.subheader("Welcome to QueryNex AI")

    st.write(
        """
        QueryNex AI is an intelligent question-answering application
        built using Retrieval-Augmented Generation (RAG).

        It combines semantic search with a language model to retrieve
        relevant context and generate meaningful answers to your questions.
        """
    )

    st.divider()

    # --------------------------------------------------
    # FEATURES
    # --------------------------------------------------

    st.subheader("Explore Features")

    col1, col2, col3 = st.columns(3)

    with col1:
        with st.container(border=True):
            st.markdown("### 💬 AI Chat")
            st.write(
                "Ask questions in natural language and receive "
                "context-aware AI-generated responses."
            )

    with col2:
        with st.container(border=True):
            st.markdown("### 🔎 Smart Retrieval")
            st.write(
                "Discover relevant information through semantic "
                "similarity and context retrieval."
            )

    with col3:
        with st.container(border=True):
            st.markdown("### 📊 Evaluation Center")
            st.write(
                "Explore question-answering evaluation results "
                "and review system performance."
            )

    st.divider()

    # --------------------------------------------------
    # WORKFLOW
    # --------------------------------------------------

    st.subheader("How It Works")

    workflow = [
        (
            "01",
            "Ask",
            "Enter a question using natural language.",
        ),
        (
            "02",
            "Retrieve",
            "Relevant context is identified using semantic search.",
        ),
        (
            "03",
            "Generate",
            "The language model generates an answer using retrieved context.",
        ),
        (
            "04",
            "Verify",
            "Review the response and its available source references.",
        ),
    ]

    for number, title, description in workflow:
        with st.container(border=True):
            col_number, col_content = st.columns([1, 8])

            with col_number:
                st.markdown(f"### {number}")

            with col_content:
                st.markdown(f"**{title}**")
                st.caption(description)

    st.divider()

    # --------------------------------------------------
    # TECHNOLOGY
    # --------------------------------------------------

    st.subheader("Powered By")

    technologies = [
        "Python",
        "Streamlit",
        "Sentence Transformers",
        "FAISS",
        "Groq LLM",
        "RAG Architecture",
    ]

    columns = st.columns(3)

    for index, technology in enumerate(technologies):
        with columns[index % 3]:
            st.markdown(f"✓ {technology}")

    st.divider()

    # --------------------------------------------------
    # GET STARTED
    # --------------------------------------------------

    st.subheader("Ready to Explore?")

    st.info(
        "Open **AI Chat** from the sidebar and enter your first question "
        "to experience intelligent question answering."
    )

    st.caption(
        "QueryNex AI | Ask Anything. Discover Knowledge. Verify Every Answer."
    )
