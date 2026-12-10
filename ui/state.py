"""Session state, dataset activation and small shared UI helpers."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from src.config import SAMPLE_DATASET, Settings
from src.data_loader import DatasetError, load_dataset
from src.embeddings import CachedEmbedder, EmbeddingError
from src.preprocessing import CleaningReport, clean_dataset
from src.rag_pipeline import RAGPipeline, build_pipeline, create_embedder, create_llm

logger = logging.getLogger(__name__)


@dataclass
class Dataset:
    name: str
    frame: pd.DataFrame
    report: CleaningReport
    pipeline: RAGPipeline


@st.cache_resource(show_spinner=False)
def get_embedder(_settings: Settings, key: str) -> CachedEmbedder:
    return create_embedder(_settings)


def embedder_for(settings: Settings) -> CachedEmbedder:
    return get_embedder(settings, f"{settings.app_mode}:{settings.embedding_model}")


def activate_dataset(settings: Settings, source: bytes | None = None, name: str | None = None) -> bool:
    """Load, clean and index a dataset. The previous one stays active if anything fails."""
    try:
        with st.spinner("Cleaning and indexing the dataset..."):
            if source is None:
                raw = load_dataset(SAMPLE_DATASET)
                name = SAMPLE_DATASET.name
            else:
                raw = load_dataset(source, name, settings.max_rows, settings.max_file_mb)
            frame, report = clean_dataset(raw)
            pipeline = build_pipeline(frame, settings, embedder_for(settings), create_llm(settings))
    except (DatasetError, EmbeddingError) as exc:
        st.error(str(exc))
        return False
    except Exception:
        logger.exception("Dataset activation failed")
        st.error("The dataset could not be indexed. See the terminal log for details.")
        return False
    st.session_state.dataset = Dataset(name or "dataset", frame, report, pipeline)
    st.session_state.messages = []
    st.session_state.last_result = None
    st.session_state.evaluation = None
    return True


def current_dataset() -> Dataset | None:
    dataset = st.session_state.get("dataset")
    if dataset is None:
        st.warning("No dataset is loaded. Upload one in Dataset Explorer.")
    return dataset


def plain(text: str) -> str:
    """Escape Markdown so dataset or model text cannot render links, images or formatting."""
    return re.sub(r"([\\`*_{}\[\]<>()#+\-.!|~$:])", r"\\\1", text).replace("\n", "  \n")
