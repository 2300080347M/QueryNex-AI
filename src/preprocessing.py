"""Cleaning: whitespace, missing values, empty rows/columns and duplicates."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from src.data_loader import MISSING_MARKERS, DatasetError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CleaningReport:
    original_rows: int
    final_rows: int
    missing_values: int
    duplicates_removed: int
    empty_rows_removed: int
    empty_columns_removed: tuple[str, ...]


def _clean_value(value: object) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    return None if text.lower() in MISSING_MARKERS else text


def clean_dataset(frame: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Return a cleaned copy. The index holds each record's 1-based position in the source.

    Missing values stay missing (they are never filled with invented content).
    """
    cleaned = pd.DataFrame(
        {column: [_clean_value(v) for v in frame[column]] for column in frame.columns},
        dtype=object,
    )
    cleaned.index = pd.RangeIndex(1, len(cleaned) + 1, name="row_id")

    empty_columns = tuple(c for c in cleaned.columns if cleaned[c].isna().all())
    cleaned = cleaned.drop(columns=list(empty_columns))
    if not len(cleaned.columns):
        raise DatasetError("The dataset contains no values.")

    before = len(cleaned)
    cleaned = cleaned.dropna(how="all")
    empty_rows = before - len(cleaned)

    before = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    duplicates = before - len(cleaned)
    if cleaned.empty:
        raise DatasetError("No records remain after cleaning.")

    report = CleaningReport(
        original_rows=len(frame),
        final_rows=len(cleaned),
        missing_values=int(cleaned.isna().sum().sum()),
        duplicates_removed=duplicates,
        empty_rows_removed=empty_rows,
        empty_columns_removed=empty_columns,
    )
    logger.info("Cleaning: %s", report)
    return cleaned, report


def describe_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Column name, inferred type, and fill statistics for display."""
    rows = []
    for column in frame.columns:
        values = frame[column].dropna()
        numbers = pd.to_numeric(values, errors="coerce")
        if len(values) and numbers.notna().all():
            kind = "integer" if (numbers % 1 == 0).all() else "decimal"
        elif len(values) and values.str.lower().isin({"true", "false"}).all():
            kind = "boolean"
        else:
            kind = "text"
        rows.append({
            "column": column,
            "type": kind,
            "missing": int(frame[column].isna().sum()),
            "unique": int(values.nunique()),
        })
    return pd.DataFrame(rows)
