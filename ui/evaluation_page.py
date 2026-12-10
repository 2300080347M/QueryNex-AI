"""Run the bundled question set against the sample dataset."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import EVAL_QUESTIONS, SAMPLE_DATASET, Settings
from src.data_loader import DatasetError, load_dataset
from src.embeddings import EmbeddingError
from src.evaluation import load_cases, render_report, run_evaluation, summarize
from src.preprocessing import clean_dataset
from src.rag_pipeline import build_pipeline, create_llm
from ui.state import embedder_for


def render(settings: Settings) -> None:
    st.title("Evaluation Center")
    cases = load_cases(EVAL_QUESTIONS)
    st.write(
        f"{len(cases)} questions across factual, paraphrased, multi-record, missing, out-of-dataset "
        "and ambiguous categories. They always run against the bundled sample FAQ, not your upload."
    )
    if st.button("Run evaluation", type="primary"):
        bar = st.progress(0.0, "Evaluating...")
        try:
            frame, _ = clean_dataset(load_dataset(SAMPLE_DATASET))
            embedder, llm = embedder_for(settings), create_llm(settings)
            pipeline = build_pipeline(frame, settings, embedder, llm)
            records = run_evaluation(pipeline, cases, lambda i, n: bar.progress(i / n, f"{i}/{n}"))
        except (DatasetError, EmbeddingError) as exc:
            st.error(str(exc))
            return
        finally:
            bar.empty()
        st.session_state.evaluation = (records, render_report(
            records, embedder.name, llm.name, settings.similarity_threshold, settings.top_k))

    if not st.session_state.get("evaluation"):
        return
    records, report = st.session_state.evaluation
    summary = summarize(records)
    columns = st.columns(3)
    columns[0].metric("Passed", f"{summary['passed']}/{summary['total']}", border=True)
    columns[1].metric("Grounding correct", f"{summary['grounding_rate']:.0%}", border=True)
    columns[2].metric("Retrieval accuracy", f"{summary['retrieval_accuracy']:.0%}", border=True)
    st.dataframe(pd.DataFrame([{
        "result": "PASS" if r.passed else "FAIL",
        "category": r.case.category,
        "question": r.case.question,
        "expected": r.case.expected_answer,
        "actual": r.actual_answer,
        "grounded": r.grounding_correct,
        "retrieved (row: score)": ", ".join(f"{row}: {s:.2f}" for row, s in r.retrieved),
    } for r in records]), width="stretch", hide_index=True)
    st.download_button("Download report", report, "evaluation_report.md", "text/markdown")
