"""Run a question set through the pipeline and write a Markdown report."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from src.config import FALLBACK_ANSWER
from src.llm_service import LLMError
from src.rag_pipeline import RAGPipeline, RAGResult


@dataclass(frozen=True)
class EvalCase:
    category: str
    question: str
    expected_answer: str
    expect_fallback: bool = False
    keywords: tuple[str, ...] = ()
    expected_rows: tuple[int, ...] = ()
    ambiguous: bool = False


@dataclass(frozen=True)
class EvalRecord:
    case: EvalCase
    actual_answer: str
    retrieved: tuple[tuple[int, float], ...]  # (row_id, score)
    retrieval_hit: bool | None
    grounding_correct: bool
    passed: bool
    note: str


def load_cases(path: Path) -> list[EvalCase]:
    items = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalCase(**{**item, "keywords": tuple(item.get("keywords", ())),
                    "expected_rows": tuple(item.get("expected_rows", ()))})
        for item in items
    ]


def score(case: EvalCase, result: RAGResult) -> EvalRecord:
    """Grounding is correct when the system refused as required, or answered with validated
    evidence from the expected records. Passing additionally requires the expected facts."""
    refused = result.answer == FALLBACK_ANSWER
    retrieved_rows = {hit.document.row_id for hit in result.retrieved if hit.relevant}
    cited_rows = {hit.document.row_id for hit in result.citations.values()}
    hit = set(case.expected_rows) <= retrieved_rows if case.expected_rows else None
    normalized = result.answer.lower().replace(",", "")
    has_facts = all(k.lower().replace(",", "") in normalized for k in case.keywords)

    if case.expect_fallback:
        grounded = passed = refused
    elif case.ambiguous:
        grounded = refused or result.grounded
        passed = refused or (result.grounded and len(cited_rows) >= 2)
    else:
        grounded = result.grounded and set(case.expected_rows) <= cited_rows
        passed = grounded and has_facts
    return EvalRecord(
        case, result.answer,
        tuple((h.document.row_id, round(h.score, 3)) for h in result.retrieved),
        hit, grounded, passed, result.reason,
    )


def run_evaluation(
    pipeline: RAGPipeline,
    cases: list[EvalCase],
    progress: Callable[[int, int], None] | None = None,
) -> list[EvalRecord]:
    records = []
    for number, case in enumerate(cases, start=1):
        try:
            records.append(score(case, pipeline.ask(case.question)))
        except LLMError as exc:
            records.append(EvalRecord(case, f"ERROR: {exc}", (), None, False, False, "Service error"))
        if progress:
            progress(number, len(cases))
    return records


def summarize(records: list[EvalRecord]) -> dict[str, float]:
    hits = [r.retrieval_hit for r in records if r.retrieval_hit is not None]
    total = len(records) or 1
    return {
        "total": len(records),
        "passed": sum(r.passed for r in records),
        "pass_rate": sum(r.passed for r in records) / total,
        "grounding_rate": sum(r.grounding_correct for r in records) / total,
        "retrieval_accuracy": sum(hits) / len(hits) if hits else 0.0,
    }


def render_report(records: list[EvalRecord], embedder: str, llm: str, threshold: float, top_k: int) -> str:
    def cell(text: str) -> str:
        return text.replace("|", "\\|").replace("\n", " ")

    summary = summarize(records)
    lines = ["# DataMind AI: Evaluation Report", ""]
    if llm == "offline-extractive":
        lines += [
            "> **OFFLINE RUN. These are not results for all-MiniLM-L6-v2 or a Groq model.** A keyword-hashing",
            "> embedder and an extractive stand-in were used. Run `python scripts/run_evaluation.py`",
            "> with your Groq key to replace this file with live results.", "",
        ]
    lines += [
        f"- Generated: {datetime.now():%Y-%m-%d %H:%M}",
        f"- Embedder: `{embedder}`", f"- LLM: `{llm}`",
        f"- top-k: {top_k}, similarity threshold: {threshold}",
        f"- Passed: **{summary['passed']}/{summary['total']}** ({summary['pass_rate']:.0%})",
        f"- Grounding correct: {summary['grounding_rate']:.0%}",
        f"- Retrieval accuracy (expected rows retrieved): {summary['retrieval_accuracy']:.0%}", "",
        "| # | Category | Question | Expected answer | Actual answer | Grounded correctly | Result |",
        "|---|---|---|---|---|---|---|",
    ]
    for n, r in enumerate(records, start=1):
        lines.append(
            f"| {n} | {r.case.category} | {cell(r.case.question)} | {cell(r.case.expected_answer)} | "
            f"{cell(r.actual_answer)} | {'Yes' if r.grounding_correct else 'No'} | "
            f"{'PASS' if r.passed else 'FAIL'} |"
        )
    lines += ["", "## Retrieved documents and similarity scores", ""]
    for n, r in enumerate(records, start=1):
        docs = ", ".join(f"row {row} ({s:.3f})" for row, s in r.retrieved) or "none"
        lines.append(f"{n}. {docs}. *{r.note}.*")
    lines += [
        "", "## How results are scored", "",
        "- Unsupported questions pass only on the exact fallback sentence.",
        "- Answerable questions pass only if validated evidence cites every expected row and the expected facts appear.",
        "- Ambiguous questions pass on a refusal, or a validated answer citing at least two records.",
        "- Scoring is automatic and keyword-based; read the answers before relying on the numbers.", "",
    ]
    return "\n".join(lines)
