"""Read and validate CSV/JSON datasets. Values are kept as text so nothing is reformatted."""
from __future__ import annotations

import csv
import io
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

MISSING_MARKERS = {"", "nan", "null", "n/a"}


class DatasetError(ValueError):
    """The supplied file cannot be used as a dataset."""


def load_dataset(
    source: str | Path | bytes,
    filename: str | None = None,
    max_rows: int = 20_000,
    max_file_mb: int = 10,
) -> pd.DataFrame:
    """Load a CSV or JSON file (path or raw bytes) into a DataFrame of strings."""
    if isinstance(source, bytes):
        if not filename:
            raise DatasetError("A filename is required to detect the file type.")
        data = source
    else:
        path = Path(source)
        filename = filename or path.name
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise DatasetError(f"Could not read {path.name}: {exc.strerror}") from exc

    suffix = Path(filename).suffix.lower()
    if suffix not in {".csv", ".json"}:
        raise DatasetError("Unsupported file type. Upload a .csv or .json file.")
    if len(data) > max_file_mb * 1024 * 1024:
        raise DatasetError(f"File is larger than {max_file_mb} MB.")
    if not data.strip():
        raise DatasetError("The file is empty.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetError("The file is not valid UTF-8 text.") from exc
    if "\x00" in text:
        raise DatasetError("The file looks binary, not text.")

    frame = _read_csv(text) if suffix == ".csv" else _read_json(text)
    if frame.empty or not len(frame.columns):
        raise DatasetError("The dataset has no records.")
    if len(frame) > max_rows:
        raise DatasetError(f"The dataset has more than {max_rows:,} rows.")
    logger.info("Loaded %s: %d rows, %d columns", filename, *frame.shape)
    return frame


def _read_csv(text: str) -> pd.DataFrame:
    try:
        rows = [row for row in csv.reader(io.StringIO(text), strict=True) if row]
    except csv.Error as exc:
        raise DatasetError(f"Invalid CSV: {exc}") from exc
    if not rows:
        raise DatasetError("The file is empty.")
    header = [name.strip() for name in rows[0]]
    if any(not name for name in header):
        raise DatasetError("Every CSV column needs a header name.")
    if len(set(header)) != len(header):
        raise DatasetError("CSV column names must be unique.")
    for number, row in enumerate(rows[1:], start=1):
        if len(row) > len(header):
            raise DatasetError(f"CSV record {number} has more values than there are columns.")
    padded = [row + [""] * (len(header) - len(row)) for row in rows[1:]]
    return pd.DataFrame(padded, columns=header, dtype=object)


def _read_json(text: str) -> pd.DataFrame:
    try:
        payload = json.loads(text, parse_int=str, parse_float=str, parse_constant=str)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise DatasetError(f"Invalid JSON: {exc}") from exc
    if isinstance(payload, dict):
        lists = [value for value in payload.values() if isinstance(value, list)]
        if len(lists) != 1:
            raise DatasetError("JSON must be a list of objects, or an object holding one such list.")
        payload = lists[0]
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise DatasetError("JSON must be a list of objects.")
    records = [_flatten(item) for item in payload]
    return pd.DataFrame(records, dtype=object)


def _flatten(record: dict[str, Any], prefix: str = "") -> dict[str, str | None]:
    flat: dict[str, str | None] = {}
    for key, value in record.items():
        name = f"{prefix}{str(key).strip()}"
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{name}."))
        elif isinstance(value, list):
            simple = all(not isinstance(v, (dict, list)) for v in value)
            flat[name] = "; ".join(map(str, value)) if simple else json.dumps(value, ensure_ascii=False)
        elif isinstance(value, bool):
            flat[name] = "true" if value else "false"
        else:
            flat[name] = value
    return flat
