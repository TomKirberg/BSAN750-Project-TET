"""Unit tests for pure cleaning operations."""

import pandas as pd

from src.cleaning import (
    convert_column, drop_duplicate_rows, handle_missing, inspect_frame, one_hot_encode,
)


def test_numeric_type_conversion_counts_new_missing_values():
    frame = pd.DataFrame({"value": ["1.5", "not a number", None]})
    converted, newly_missing = convert_column(frame, "value", "numeric")
    assert newly_missing == 1
    assert pd.isna(converted.loc[1, "value"])
    assert pd.isna(converted.loc[2, "value"])
    assert frame.loc[0, "value"] == "1.5"


def test_missing_value_handling():
    frame = pd.DataFrame({"value": [1.0, None, 3.0], "label": ["a", None, "b"]})
    median_filled = handle_missing(frame, "value", "median")
    frequent_filled = handle_missing(frame, "label", "most frequent")
    dropped = handle_missing(frame, "label", "drop rows")
    assert median_filled.loc[1, "value"] == 2.0
    assert frequent_filled.loc[1, "label"] in {"a", "b"}
    assert len(dropped) == 2


def test_constant_fill_supports_categorical_columns():
    frame = pd.DataFrame({"label": pd.Series(["a", None], dtype="category")})
    filled = handle_missing(frame, "label", "constant", "other")
    assert filled.loc[1, "label"] == "other"


def test_one_hot_encoding_and_duplicate_removal():
    frame = pd.DataFrame({"group": ["a", "b", "a"], "value": [1, 2, 1]})
    encoded = one_hot_encode(frame, ["group"], drop_first=True)
    unique = drop_duplicate_rows(frame)
    assert "group_b" in encoded.columns
    assert "group" not in encoded.columns
    assert len(unique) == 2



def test_one_hot_encoding_multiple_features_preserves_categorical_target():
    frame = pd.DataFrame({
        "job": pd.Series(["admin", "services", "admin"], dtype="category"),
        "housing": pd.Series(["yes", "no", "yes"], dtype="category"),
        "y": pd.Series(["yes", "no", "yes"], dtype="category"),
    })
    encoded = one_hot_encode(frame, ["job", "housing"])
    assert "job_admin" in encoded.columns
    assert "housing_yes" in encoded.columns
    assert "y" in encoded.columns
    assert isinstance(encoded["y"].dtype, pd.CategoricalDtype)
    assert encoded["y"].tolist() == frame["y"].tolist()

def test_inspection_reports_missing_duplicates_and_constants():
    frame = pd.DataFrame({"number": [1, 1, None], "constant": ["x", "x", "x"]})
    report = inspect_frame(frame)
    assert report["duplicate_rows"] == 1
    assert report["constant_columns"] == ["constant"]
    assert report["columns"].loc[0, "Missing"] == 1
