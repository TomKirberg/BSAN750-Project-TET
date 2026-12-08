"""Tests for data handling, shared state, results, splits, and page smoke runs."""

from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.data_loading import DataLoadError, read_dataset, sample_dataset
from src.results import ModelResult, get_results, register_result
from src.registry import MODULES
from src.splitting import split_data
from src.state import add_cleaning_log, get_cleaning_log, set_dataset


def test_csv_semicolon_decimal_comma_and_encoding():
    frame, info = read_dataset("values.csv", "x;y\n1;3,50\n2;4,25\n".encode("utf-8"))
    assert info["delimiter"] == ";"
    assert info["encoding"] == "utf-8"
    assert frame.iloc[0, 1] == 3.5


def test_csv_comma():
    frame, info = read_dataset("values.csv", b"x,y\n1,3.5\n2,4.25\n")
    assert info["delimiter"] == ","
    assert frame.shape == (2, 2)



def test_csv_infers_low_cardinality_text_columns_as_categorical():
    frame, _ = read_dataset(
        "bank.csv",
        b"job;note;balance\nadmin;called back;12\nservices;called back;9\nadmin;left message;8\nservices;left message;7\n",
    )
    assert isinstance(frame["job"].dtype, pd.CategoricalDtype)
    assert isinstance(frame["note"].dtype, pd.CategoricalDtype)
    assert pd.api.types.is_numeric_dtype(frame["balance"])


def test_sample_iris_target_is_categorical():
    frame, _ = sample_dataset("Iris")
    assert isinstance(frame["species"].dtype, pd.CategoricalDtype)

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
    add_cleaning_log("A cleaning action")
    st.session_state.problem_type = "regression"
    st.session_state.target = "x"
    st.session_state.split = {"some": "split"}
    st.session_state.results = ["old"]
    set_dataset("second", pd.DataFrame({"x": [2]}))
    assert st.session_state.dataset_name == "second"
    assert st.session_state.problem_type is None and st.session_state.split is None
    assert st.session_state.results == []
    assert get_cleaning_log() == []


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
    project_root = Path(__file__).resolve().parents[1]
    problem_types = {
        "app_pages/linear_regression.py": "regression",
        "app_pages/logistic_regression.py": "classification",
        "app_pages/knn.py": "regression",
        "app_pages/kmeans.py": "clustering",
        "app_pages/model_comparison.py": "regression",
    }
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=10)
    app.session_state["problem_type"] = problem_types.get(page)
    app.run()
    app.switch_page(page).run()
    assert not app.exception


def test_app_navigation_smoke():
    project_root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=10).run()
    assert not app.exception


def test_registry_modules_have_groups_and_descriptions():
    assert all(module.group and module.description for module in MODULES)


@pytest.mark.parametrize("page", ["app_pages/data_cleaning.py", "app_pages/exploratory_analysis.py",
                                    "app_pages/linear_regression.py"])
def test_new_pages_smoke_with_dataset(page):
    project_root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=10)
    frame = pd.DataFrame({"feature": [1.0, 2.0, 3.0], "target": [2.0, 4.0, 6.0]})
    app.session_state["dataset_name"] = "Smoke data"
    app.session_state["raw_df"] = frame.copy()
    app.session_state["working_df"] = frame.copy()
    app.session_state["problem_type"] = "regression"
    app.session_state["target"] = "target"
    app.session_state["features"] = ["feature"]
    app.session_state["split"] = {
        "X_train": frame[["feature"]], "y_train": frame["target"],
        "X_validation": None, "y_validation": None,
        "X_test": frame[["feature"]], "y_test": frame["target"],
    }
    app.session_state["results"] = []
    app.run()
    app.switch_page(page).run()
    assert not app.exception
