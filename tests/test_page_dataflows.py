"""App-level smoke tests for page behavior when datasets are present."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.data_loading import sample_dataset
from src.results import ModelResult
from src.splitting import split_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_FILE = str(PROJECT_ROOT / "app.py")


def _app_with_dataset(frame: pd.DataFrame, problem_type: str | None = None,
                      target: str | None = None, features: list[str] | None = None) -> AppTest:
    """Seed shared state, run the real entrypoint, and return its AppTest."""
    app = AppTest.from_file(APP_FILE, default_timeout=15)
    app.session_state["dataset_name"] = "Test dataset"
    app.session_state["raw_df"] = frame.copy(deep=True)
    app.session_state["working_df"] = frame.copy(deep=True)
    app.session_state["problem_type"] = problem_type
    app.session_state["target"] = target
    app.session_state["features"] = list(features or [])
    app.session_state["split"] = None
    app.session_state["split_parameters"] = None
    app.session_state["results"] = []
    app.session_state["cleaning_log"] = []
    return app.run()


def _open_page(app: AppTest, page_path: str) -> AppTest:
    """Switch through the real st.navigation registry to one page."""
    return app.switch_page(page_path).run()


def test_navigation_filters_and_updates_after_problem_type_change():
    frame = pd.DataFrame({"feature": [1.0, 2.0, 3.0, 4.0],
                          "label": ["a", "a", "b", "b"]})
    app = _app_with_dataset(frame)
    assert any("Unlocked after you choose the problem type" in caption.value
               for caption in app.caption)
    with pytest.raises(ValueError):
        app.switch_page("app_pages/logistic_regression.py")

    app = _open_page(app, "app_pages/problem_split.py")
    app.selectbox[0].select("classification").run()
    assert not app.exception
    assert app.session_state["problem_type"] == "classification"
    app = _open_page(app, "app_pages/home.py")
    assert any("Workflow for: classification" in caption.value for caption in app.caption)
    assert any("Available for: Regression" in caption.value for caption in app.caption)
    with pytest.raises(ValueError):
        app.switch_page("app_pages/linear_regression.py")
    app = _open_page(app, "app_pages/logistic_regression.py")
    assert not app.exception

    app.session_state["split"] = {"old": "split"}
    app.session_state["results"] = [
        ModelResult("Logistic Regression", "classification", "label", ["feature"], {}, {})
    ]
    app = _open_page(app, "app_pages/problem_split.py")
    app.selectbox[0].select("regression").run()
    assert not app.exception
    assert app.session_state["problem_type"] == "regression"
    assert app.session_state["split"] is None
    assert app.session_state["results"] == []
    assert any("problem type changed" in message.value.lower() for message in app.warning)
    with pytest.raises(ValueError):
        app.switch_page("app_pages/logistic_regression.py")
    app = _open_page(app, "app_pages/home.py")
    assert any("Available for: Classification" in caption.value for caption in app.caption)
    assert any("Available for: Clustering" in caption.value for caption in app.caption)
    app = _open_page(app, "app_pages/linear_regression.py")
    assert not app.exception


@pytest.mark.parametrize("sample_name,problem_type,target,expected_sizes", [
    ("Iris", "classification", "species", (90, 30, 30)),
    ("Diabetes", "regression", "target", (264, 89, 89)),
])
def test_problem_split_widgets_accept_sample_target(sample_name, problem_type,
                                                    target, expected_sizes):
    app = AppTest.from_file(APP_FILE, default_timeout=15).run()
    app = _open_page(app, "app_pages/data_upload.py")
    app.selectbox[0].select(sample_name).run()
    app.button[0].click().run()
    assert not app.exception
    frame = app.session_state["working_df"]
    expected_features = [column for column in frame.columns if column != target]

    app = _open_page(app, "app_pages/problem_split.py")
    app.selectbox[0].select(problem_type).run()
    app.selectbox[1].select(target).run()
    app.multiselect[0].set_value(expected_features).run()
    app.button[0].click().run()

    assert not app.exception
    split = app.session_state["split"]
    assert split is not None
    assert [len(split[f"X_{part}"]) for part in ("train", "validation", "test")] == list(expected_sizes)
    assert list(app.session_state["features"]) == expected_features
    if problem_type == "classification":
        assert set(split["y_train"].unique()) == set(frame[target].unique())



def test_problem_split_automatically_encodes_categorical_features():
    frame = pd.DataFrame({
        "job": pd.Series(["admin", "services"] * 50, dtype="category"),
        "housing": pd.Series(["yes", "no"] * 50, dtype="category"),
        "age": list(range(100)),
        "y": pd.Series(["no", "yes"] * 50, dtype="category"),
    })
    app = _app_with_dataset(frame, "classification", "y")
    app = _open_page(app, "app_pages/problem_split.py")
    app.button[0].click().run()
    assert not app.exception
    split = app.session_state["split"]
    assert split is not None
    assert "job_admin" in split["X_train"].columns
    assert "housing_yes" in split["X_train"].columns
    assert set(split["y_train"].unique()) == {"no", "yes"}


def test_changing_target_adds_the_former_target_to_features():
    frame = pd.DataFrame({"first_target": [1.0, 2.0, 3.0, 4.0],
                          "second_target": [4.0, 3.0, 2.0, 1.0],
                          "feature": [1.0, 3.0, 2.0, 4.0]})
    app = _app_with_dataset(frame, "regression", "first_target", ["feature"])
    app = _open_page(app, "app_pages/problem_split.py")
    app.selectbox[1].select("second_target").run()
    assert not app.exception
    assert "first_target" in app.multiselect[0].value
    assert "second_target" not in app.multiselect[0].value

def test_problem_split_iris_classification_creates_split():
    frame, _ = sample_dataset("Iris")
    frame["species"] = frame["species"].astype("category").cat.codes
    app = _open_page(_app_with_dataset(frame, "classification"),
                     "app_pages/problem_split.py")
    app.selectbox[1].select("species").run()
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state["split"] is not None


def test_problem_split_diabetes_regression_creates_split():
    frame, _ = sample_dataset("Diabetes")
    app = _open_page(_app_with_dataset(frame, "regression"),
                     "app_pages/problem_split.py")
    app.selectbox[1].select("target").run()
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state["split"] is not None


def test_problem_split_clustering_saves_without_split():
    frame, _ = sample_dataset("Iris")
    app = _open_page(_app_with_dataset(frame, "clustering"),
                     "app_pages/problem_split.py")
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state["split"] is None


def test_cleaning_page_applies_missing_value_action():
    frame = pd.DataFrame({
        "measurement": [1.0, None, 3.0, 4.0],
        "note": ["first", "second", None, "fourth"],
    })
    app = _open_page(_app_with_dataset(frame), "app_pages/data_cleaning.py")
    app.selectbox[0].select("Handle missing values").run()
    app.button[0].click().run()
    assert not app.exception
    assert len(app.session_state["working_df"]) == 3
    assert app.session_state["cleaning_log"]


@pytest.mark.parametrize("sample_name,problem_type,target", [
    ("Iris", "classification", "species"),
    ("Diabetes", None, None),
])
def test_exploratory_analysis_runs_chart_paths(sample_name, problem_type, target):
    frame, _ = sample_dataset(sample_name)
    if sample_name == "Diabetes":
        frame["target band"] = pd.qcut(
            frame["target"].rank(method="first"), 3, labels=["low", "middle", "high"]
        )
    features = [column for column in frame.select_dtypes(include="number").columns
                if column != target]
    app = _open_page(_app_with_dataset(frame, problem_type, target, features),
                     "app_pages/exploratory_analysis.py")
    assert not app.exception


def test_linear_regression_fits_and_registers_model_result():
    frame, _ = sample_dataset("Diabetes")
    features = [column for column in frame.columns if column != "target"]
    split, _ = split_data(frame, features, "target", "regression", seed=42)
    app = _app_with_dataset(frame, "regression", "target", features)
    app.session_state["split"] = split
    app = _open_page(app, "app_pages/linear_regression.py")
    app.button[0].click().run()
    assert not app.exception
    assert any(isinstance(result, ModelResult)
               and result.method_name == "Linear Regression"
               for result in app.session_state["results"])


def test_linear_regression_is_not_registered_for_classification():
    frame, _ = sample_dataset("Iris")
    features = [column for column in frame.select_dtypes(include="number").columns]
    app = _app_with_dataset(frame, "classification", "species", features)
    assert not app.exception
    with pytest.raises(ValueError, match="Could not find a navigation page"):
        app.switch_page("app_pages/linear_regression.py")
