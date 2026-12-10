"""Environment-driven configuration and logging setup."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DATASET = ROOT_DIR / "data" / "sample_faq.csv"
EVAL_QUESTIONS = ROOT_DIR / "data" / "eval_questions.json"
REPORT_PATH = ROOT_DIR / "reports" / "evaluation_report.md"

FALLBACK_ANSWER = "I could not find this information in the provided dataset."
OFFLINE_THRESHOLD = 0.20


@dataclass(frozen=True)
class Settings:
    app_mode: str = "live"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_model_options: tuple[str, ...] = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k: int = 4
    similarity_threshold: float = 0.30
    chunk_size: int = 700
    chunk_overlap: int = 100
    max_rows: int = 20_000
    max_file_mb: int = 10
    storage_dir: Path = ROOT_DIR / "storage"

    @property
    def offline(self) -> bool:
        return self.app_mode == "offline"

    def __repr__(self) -> str:  # never leak the key into logs or tracebacks
        return f"Settings(app_mode={self.app_mode!r}, groq_model={self.groq_model!r})"


def _number(name: str, default: float, low: float, high: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def load_settings() -> Settings:
    """Build settings from the environment and an optional .env file."""
    load_dotenv(ROOT_DIR / ".env")
    mode = os.getenv("APP_MODE", "live").strip().lower() or "live"
    if mode not in {"live", "offline"}:
        raise ValueError("APP_MODE must be 'live' or 'offline'")
    model = os.getenv("GROQ_MODEL", "").strip() or Settings.groq_model
    options = [m.strip() for m in os.getenv("GROQ_MODEL_OPTIONS", "").split(",") if m.strip()]
    options = options or list(Settings.groq_model_options)
    threshold_default = OFFLINE_THRESHOLD if mode == "offline" else Settings.similarity_threshold
    # The hashing embedder scores on a different scale, so offline mode keeps its own threshold.
    threshold = (
        threshold_default if mode == "offline"
        else _number("SIMILARITY_THRESHOLD", threshold_default, 0.0, 1.0)
    )
    return Settings(
        app_mode=mode,
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=model,
        groq_model_options=tuple(dict.fromkeys([model, *options])),
        embedding_model=os.getenv("EMBEDDING_MODEL", "").strip() or Settings.embedding_model,
        top_k=int(_number("TOP_K", Settings.top_k, 1, 20)),
        similarity_threshold=threshold,
    )


def setup_logging() -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
