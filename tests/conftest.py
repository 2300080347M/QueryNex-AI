"""Shared fixtures. Tests use the hashing embedder and fake LLMs: no network, no API key."""
from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
import pytest

from src.config import SAMPLE_DATASET, Settings
from src.data_loader import load_dataset
from src.embeddings import CachedEmbedder, HashingEmbedder
from src.preprocessing import clean_dataset
from src.rag_pipeline import build_pipeline


class FakeLLM:
    """Returns a scripted reply and records what it was sent."""

    name = "fake"

    def __init__(self, reply: object = None) -> None:
        self.reply = reply
        self.calls: list[tuple[str, dict[str, str]]] = []

    def generate(self, question: str, sources: dict[str, str]) -> str:
        self.calls.append((question, sources))
        return self.reply if isinstance(self.reply, str) else json.dumps(self.reply)


def reply(answer: str, quote: str, source: str = "S1", supported: bool = True) -> dict:
    return {"supported": supported, "answer": answer, "evidence": [{"source": source, "quote": quote}]}


@pytest.fixture
def settings(tmp_path) -> Settings:
    return replace(Settings(), app_mode="offline", similarity_threshold=0.2, storage_dir=tmp_path)


@pytest.fixture
def sample_frame() -> pd.DataFrame:
    return clean_dataset(load_dataset(SAMPLE_DATASET))[0]


@pytest.fixture
def embedder(tmp_path) -> CachedEmbedder:
    return CachedEmbedder(HashingEmbedder(), tmp_path / "emb")


@pytest.fixture
def make_pipeline(settings, embedder, sample_frame):
    def make(llm, frame=None):
        return build_pipeline(sample_frame if frame is None else frame, settings, embedder, llm)

    return make
