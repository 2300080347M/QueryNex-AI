import pandas as pd
import pytest

from src.data_loader import DatasetError
from src.preprocessing import clean_dataset, describe_columns


def test_missing_values_stay_missing():
    frame, report = clean_dataset(pd.DataFrame({"a": ["x", "N/A"], "b": ["  ", "y"]}))
    assert report.missing_values == 2
    assert frame.loc[1, "a"] == "x" and pd.isna(frame.loc[1, "b"])


def test_duplicates_and_empty_rows_removed_and_row_ids_kept():
    raw = pd.DataFrame({"a": ["x", "x ", "", "z"], "empty": ["", "", "", ""]})
    frame, report = clean_dataset(raw)
    assert list(frame.index) == [1, 4]
    assert (report.duplicates_removed, report.empty_rows_removed) == (1, 1)
    assert report.empty_columns_removed == ("empty",)


def test_all_empty_raises():
    with pytest.raises(DatasetError):
        clean_dataset(pd.DataFrame({"a": ["", None]}))


def test_column_types(sample_frame):
    types = describe_columns(pd.DataFrame({"i": ["1"], "d": ["1.5"], "t": ["a"]}))["type"].tolist()
    assert types == ["integer", "decimal", "text"]
    assert len(describe_columns(sample_frame)) == 4
