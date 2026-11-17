"""Tests for data handling, shared state, results, splits, and page smoke runs."""

from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.data_loading import DataLoadError, read_dataset, sample_dataset
from src.results import ModelResult, get_results, register_result
from src.splitting import split_data
from src.state import set_dataset


def test_csv_semicolon_decimal_comma_and_encoding():
    frame, info = read_dataset("values.csv", "x;y\n1;3,50\n2;4,25\n".encode("utf-8"))
    assert info["delimiter"] == ";"
    assert info["encoding"] == "utf-8"
    assert frame.iloc[0, 1] == 3.5


def test_csv_comma():
    frame, info = read_dataset("values.csv", b"x,y\n1,3.5\n2,4.25\n")
    assert info["delimiter"] == ","
    assert frame.shape == (2, 2)


def test_excel():
    output = BytesIO()
    pd.DataFrame({"x": [1, 2]}).to_excel(output, index=False)
    frame, info = read_dataset("values.xlsx", output.getvalue())
    assert frame.shape == (2, 1)
    assert info["file_type"] == "Excel (.xlsx)"


@pytest.mark.parametrize("name", ["Iris", "Diabetes", "Breast Cancer Wisconsin"])
def test_sample_datasets(name):
    frame, label = sample_dataset(name)
    assert len(frame) > 0 and label.startswith("Sample:")


@pytest.mark.parametrize("name,data", [("bad.csv", b""), ("bad.txt", b"a")])
def test_broken_or_unsupported_file(name, data):
    with pytest.raises(DataLoadError):
        read_dataset(name, data)


def test_splits_sizes_stratification_and_reproducibility():
    frame = pd.DataFrame({"x": range(100), "target": [0, 1] * 50})
    one, _ = split_data(frame, ["x"], "target", "classification", .2, .2, 42, True)
    two, _ = split_data(frame, ["x"], "target", "classification", .2, .2, 42, True)
    assert [len(one[key]) for key in ("X_train", "X_validation", "X_test")] == [60, 20, 20]
    assert one["X_train"].equals(two["X_train"])
    assert one["y_train"].value_counts().to_dict() == {0: 30, 1: 30}


def test_clustering_has_no_split():
    split, params = split_data(pd.DataFrame({"x": [1]}), ["x"], None, "clustering")
    assert split is None and params["train_fraction"] == 1


def test_state_dataset_change_resets_downstream():
    set_dataset("first", pd.DataFrame({"x": [1]}))
    st.session_state.problem_type = "regression"
    st.session_state.target = "x"
    st.session_state.split = {"some": "split"}
    st.session_state.results = ["old"]
    set_dataset("second", pd.DataFrame({"x": [2]}))
    assert st.session_state.dataset_name == "second"
    assert st.session_state.problem_type is None and st.session_state.split is None
    assert st.session_state.results == []


def test_result_registration_replacement_and_filtering():
    st.session_state.results = []
    first = ModelResult("Model A", "regression", "y", ["x"], {}, {"train": {"rmse": 1}})
    register_result(first)
    register_result(ModelResult("Model A", "regression", "y", ["x"], {}, {"train": {"rmse": .5}}))
    register_result(ModelResult("Model B", "classification", "y", ["x"], {}, {}))
    assert len(get_results()) == 2
    assert len(get_results("regression")) == 1
    assert get_results("regression")[0].metrics["train"]["rmse"] == .5


@pytest.mark.parametrize("page", ["app_pages/home.py", "app_pages/data_upload.py", "app_pages/data_cleaning.py",
                                    "app_pages/exploratory_analysis.py", "app_pages/problem_split.py",
                                    "app_pages/linear_regression.py", "app_pages/logistic_regression.py",
                                    "app_pages/knn.py", "app_pages/kmeans.py", "app_pages/model_comparison.py"])
def test_page_smoke_without_data(page):
    page_path = Path(__file__).resolve().parents[1] / page
    app = AppTest.from_file(str(page_path), default_timeout=10).run()
    assert not app.exception
