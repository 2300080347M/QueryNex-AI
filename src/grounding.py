"""Code-level checks applied to model output, independent of the prompt."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from src.config import FALLBACK_ANSWER
from src.embeddings import tokenize

MIN_WORD_SUPPORT = 0.5
INJECTION_PATTERN = re.compile(
    r"(ignore|disregard|forget)\s+(all\s+|any\s+|the\s+|your\s+)*(previous|prior|above|earlier|system)"
    r"\s+(instructions?|prompts?|rules?)"
    r"|you are now\b|system prompt|</?(system|assistant|instructions?)>"
    r"|\bdo not (use|follow) the (context|rules)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Verdict:
    grounded: bool
    answer: str
    cited: tuple[str, ...]
    reason: str


def looks_like_injection(text: str) -> bool:
    return bool(INJECTION_PATTERN.search(text))


def _squash(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def _numbers(text: str) -> set[str]:
    text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)  # list markers
    text = re.sub(r"\[?\bS\d+\b\]?", "", text)  # citation labels
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def _reject(reason: str) -> Verdict:
    return Verdict(False, FALLBACK_ANSWER, (), reason)


def validate_response(raw: str, question: str, sources: dict[str, str]) -> Verdict:
    """Accept an answer only if its quotes, numbers and wording are backed by the sources."""
    try:
        data = json.loads(raw)
        supported = data["supported"] is True
        answer = str(data["answer"]).strip()
        evidence = list(data.get("evidence") or [])
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return _reject("Model output was not in the required format")

    if not supported or not answer or FALLBACK_ANSWER.lower() in answer.lower():
        return _reject("Model reported that the context does not contain the answer")

    cited: list[str] = []
    for item in evidence:
        if not isinstance(item, dict):
            return _reject("Malformed evidence")
        source, quote = str(item.get("source", "")), _squash(str(item.get("quote", "")))
        if source not in sources:
            return _reject("Answer cited a source that was not retrieved")
        if not quote or f" {quote} " not in f" {_squash(sources[source])} ":
            return _reject("Quoted evidence does not appear in the cited record")
        cited.append(source)
    if not cited:
        return _reject("Answer came without evidence")

    context = "\n".join(sources[key] for key in dict.fromkeys(cited))
    unsupported = _numbers(answer) - _numbers(context) - _numbers(question)
    if unsupported:
        return _reject(f"Answer contains numbers absent from the evidence: {sorted(unsupported)}")

    words = {w[:5] for w in tokenize(re.sub(r"\[?\bS\d+\b\]?", "", answer))}
    known = {w[:5] for w in tokenize(f"{context}\n{question}")}
    if words and len(words & known) / len(words) < MIN_WORD_SUPPORT:
        return _reject("Most of the answer's wording is not found in the evidence")

    return Verdict(True, answer, tuple(dict.fromkeys(cited)), "Passed all grounding checks")
