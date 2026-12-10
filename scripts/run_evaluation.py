"""Usage: python scripts/run_evaluation.py [--offline]"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import EVAL_QUESTIONS, REPORT_PATH, SAMPLE_DATASET, load_settings, setup_logging
from src.data_loader import load_dataset
from src.evaluation import load_cases, render_report, run_evaluation, summarize
from src.preprocessing import clean_dataset
from src.rag_pipeline import build_pipeline, create_embedder, create_llm


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="no model download or API key")
    if parser.parse_args().offline:
        os.environ["APP_MODE"] = "offline"
    setup_logging()
    settings = load_settings()
    if not settings.offline and not settings.groq_api_key:
        print("GROQ_API_KEY is not set. Add it to .env, or pass --offline.", file=sys.stderr)
        return 1
    frame, _ = clean_dataset(load_dataset(SAMPLE_DATASET))
    embedder, llm = create_embedder(settings), create_llm(settings)
    pipeline = build_pipeline(frame, settings, embedder, llm)
    records = run_evaluation(pipeline, load_cases(EVAL_QUESTIONS))
    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(
        render_report(records, embedder.name, llm.name, settings.similarity_threshold, settings.top_k),
        encoding="utf-8",
    )
    print(summarize(records))
    print(f"Report written to {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
