import json

import pytest

from src.config import SAMPLE_DATASET
from src.data_loader import DatasetError, load_dataset


def test_sample_csv_and_json_match():
    csv_frame = load_dataset(SAMPLE_DATASET)
    json_frame = load_dataset(SAMPLE_DATASET.with_suffix(".json"))
    assert csv_frame.shape == json_frame.shape == (33, 4)


def test_values_are_not_reformatted():
    frame = load_dataset(b"code,fee\n007,1.50\n", "a.csv")
    assert frame.iloc[0].tolist() == ["007", "1.50"]


def test_nested_json_is_flattened():
    payload = json.dumps({"items": [{"a": {"b": 1}, "tags": ["x", "y"], "ok": True}]}).encode()
    assert load_dataset(payload, "a.json").iloc[0].to_dict() == {"a.b": "1", "tags": "x; y", "ok": "true"}


@pytest.mark.parametrize("data,name", [
    (b"", "a.csv"),
    (b"a,b\n", "a.csv"),
    (b"a,a\n1,2\n", "a.csv"),
    (b"a,b\n1,2,3\n", "a.csv"),
    (b'a,b\n"1,2\n', "a.csv"),
    (b"a,\n1,2\n", "a.csv"),
    (b"{not json", "a.json"),
    (b"[]", "a.json"),
    (b"[1, 2]", "a.json"),
    (b'{"a": 1}', "a.json"),
    (b"hello", "a.txt"),
    (b"\xff\xfe\x00", "a.csv"),
])
def test_invalid_files_raise(data, name):
    with pytest.raises(DatasetError):
        load_dataset(data, name)


def test_limits_and_missing_file(tmp_path):
    with pytest.raises(DatasetError):
        load_dataset(b"a\n1\n2\n", "a.csv", max_rows=1)
    with pytest.raises(DatasetError):
        load_dataset(tmp_path / "nope.csv")
