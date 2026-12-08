"""Known-answer and AppTest coverage for the remaining model modules."""

from pathlib import Path
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from streamlit.testing.v1 import AppTest

from src.comparison import (common_metrics, compare_results,
                            display_comparison_table, format_settings)
from src.data_loading import sample_dataset
from src.knn import fit_knn
from src.kmeans import fit_kmeans
from src.linear_regression import fit_ols
from src.logistic_regression import fit_logistic
from src.plots import confusion_table
from src.results import ModelResult
from src.splitting import split_data


ROOT = Path(__file__).resolve().parents[1]
APP_FILE = str(ROOT / "app.py")


def _prepared_app(frame, problem, target, features, split):
    app = AppTest.from_file(APP_FILE, default_timeout=20)
    app.session_state["dataset_name"] = "Method test data"
    app.session_state["raw_df"] = frame.copy()
    app.session_state["working_df"] = frame.copy()
    app.session_state["problem_type"] = problem
    app.session_state["target"] = target
    app.session_state["features"] = list(features)
    app.session_state["split"] = split
    app.session_state["split_parameters"] = {"validation_fraction": 0.2, "test_fraction": 0.2}
    app.session_state["results"] = []
    return app.run()


def _assert_display_values_have_at_most_four_decimals(app):
    decimal_pattern = re.compile(r"(?<![A-Za-z0-9])[-+]?\d+\.(\d+)(?![eE])")
    for element in app.dataframe:
        value = getattr(element, "value", None)
        if isinstance(value, pd.DataFrame):
            cells = value.astype(str).to_numpy().ravel()
        else:
            cells = [str(value)]
        for cell in cells:
            for match in decimal_pattern.finditer(cell):
                assert len(match.group(1)) <= 4, cell


def _split_for(frame, target, problem):
    features = [column for column in frame.select_dtypes(include="number").columns
                if column != target]
    split, _ = split_data(frame, features, target, problem, seed=42,
                          stratified=(problem == "classification"))
    return features, split


def test_logistic_coefficients_match_statsmodels_reference():
    rng = np.random.default_rng(17)
    x = pd.DataFrame({"x": rng.normal(size=400)})
    probability = 1 / (1 + np.exp(-(-0.25 + 0.8 * x["x"])))
    y = pd.Series(rng.binomial(1, probability), name="label")
    split = {"X_train": x, "y_train": y, "X_validation": None,
             "y_validation": None, "X_test": x, "y_test": y}
    outcome = fit_logistic(split, "label", ["x"], 1)
    reference = sm.Logit(y, sm.add_constant(x, has_constant="add")).fit(disp=False)
    assert not outcome.fallback
    assert np.allclose(outcome.coefficients.loc[["const", "x"], "Coefficient"],
                       reference.params, atol=1e-7)


def test_knn_prediction_matches_hand_computed_nearest_neighbor():
    split = {"X_train": pd.DataFrame({"x": [0.0, 2.0, 4.0]}),
             "y_train": pd.Series([0.0, 20.0, 40.0]),
             "X_validation": None, "y_validation": None,
             "X_test": pd.DataFrame({"x": [2.1, 3.9]}), "y_test": pd.Series([20.0, 40.0])}
    outcome = fit_knn(split, "regression", "y", ["x"], k=1, standardize=False)
    assert outcome.predictions["test"]["predicted"].tolist() == [20.0, 40.0]


def test_kmeans_recovers_well_separated_synthetic_blobs():
    values, labels = make_blobs(n_samples=90, centers=3,
                                cluster_std=0.25, random_state=3)
    frame = pd.DataFrame(values, columns=["x", "y"])
    outcome = fit_kmeans(frame, ["x", "y"], k=3, seed=3, n_init=10)
    predicted = outcome.estimator.labels_
    assert adjusted_rand_score(labels, predicted) == 1.0


def test_comparison_ranks_best_model_and_summarizes_cautiously():
    results = [
        ModelResult("Model A", "regression", "y", ["x"], {},
                    {"train": {"rmse": 2.0}, "validation": {"rmse": 3.0}, "test": {"rmse": 3.2}}),
        ModelResult("Model B", "regression", "y", ["x"], {},
                    {"train": {"rmse": 2.1}, "validation": {"rmse": 1.5}, "test": {"rmse": 1.6}}),
    ]
    table, summary = compare_results(results, "rmse", "validation")
    assert table.sort_values("Validation rmse").iloc[0]["Method"] == "Model B"
    assert "Model B" in summary and "Small metric differences may not be meaningful" in summary


def test_comparison_ties_clear_winner_and_single_model_summary():
    tied = [
        ModelResult("Logistic Regression", "classification", "species", ["x"], {},
                    {"validation": {"f1": 0.9333}, "test": {"f1": 0.91}}),
        ModelResult("k-Nearest Neighbors", "classification", "species", ["x"], {},
                    {"validation": {"f1": 0.9333}, "test": {"f1": 0.95}}),
    ]
    _, summary = compare_results(tied, "f1", "validation", "f1 (macro)", multiclass=True)
    assert "Logistic Regression, k-Nearest Neighbors are tied" in summary
    assert "test set is the final check" in summary
    assert "test ranking differs from validation" in summary
    assert "no reason to switch models" in summary

    winner = [tied[0], ModelResult("Other Model", "classification", "species", ["x"], {},
                                  {"validation": {"f1": 0.70}, "test": {"f1": 0.68}})]
    _, winner_summary = compare_results(winner, "f1", "validation")
    assert "Logistic Regression has the best validation f1" in winner_summary
    _, single_summary = compare_results([winner[0]], "f1", "validation")
    assert "Only one model" in single_summary


def test_comparison_settings_drop_none_and_format_multiclass_and_knn():
    binary = ModelResult("Logistic Regression", "classification", "label", ["x"],
                         {"positive_class": "yes", "cutoff": 0.5,
                          "false_positive_cost": None, "false_negative_cost": None}, {})
    assert format_settings(binary) == "positive class: yes, cutoff = 0.50"
    multiclass = ModelResult("Logistic Regression", "classification", "species", ["x"],
                             {"positive_class": None, "cutoff": 0.5,
                              "false_positive_cost": None},
                             {}, tables={"summary": {"classes": 3}})
    assert format_settings(multiclass) == "multiclass"
    knn = ModelResult("k-Nearest Neighbors", "classification", "species", ["x"],
                      {"k": 5, "metric": "euclidean", "weights": "uniform",
                       "standardize": True, "cutoff": None}, {})
    assert format_settings(knn) == "k = 5, distance: euclidean, weights: uniform, standardized: yes"


def test_comparison_handles_results_with_missing_metric_keys():
    old_result = ModelResult("Older Model", "classification", "label", ["x"], {},
                             {"train": {"accuracy": 0.8}})
    table, summary = compare_results([old_result], "f1", "test")
    assert pd.isna(table.loc[0, "Test f1"])
    assert display_comparison_table(table).loc[0, "Test f1"] == "n/a"
    assert "Only one model" in summary


def test_dropdown_metric_keys_are_intersection_and_values_round_to_four_decimals():
    results = [
        ModelResult("Model A", "classification", "label", ["x"], {},
                    {"validation": {"accuracy": 0.977777777777, "f1": 0.9}}),
        ModelResult("Model B", "classification", "label", ["x"], {},
                    {"validation": {"accuracy": 0.9}}),
    ]
    assert common_metrics(results) == ["accuracy"]
    table, _ = compare_results(results, "accuracy", "validation")
    display = display_comparison_table(table, "accuracy")
    assert display.loc[0, "Val"] == "0.9778"
    assert display.loc[0, "Train"] == "n/a"


def test_models_of_the_same_problem_type_store_identical_metric_keys_per_sample():
    for sample, target in (("Iris", "species"),
                           ("Breast Cancer Wisconsin", "diagnosis")):
        frame, _ = sample_dataset(sample)
        features, split = _split_for(frame, target, "classification")
        logistic = fit_logistic(split, target, features)
        knn = fit_knn(split, "classification", target, features)
        logistic_result = ModelResult("Logistic Regression", "classification", target,
                                      features, {}, logistic.metrics)
        knn_result = ModelResult("k-Nearest Neighbors", "classification", target,
                                 features, {}, knn.metrics)
        for sample_name in ("train", "validation", "test"):
            assert set(logistic_result.metrics[sample_name]) == set(knn_result.metrics[sample_name])
        expected = {"accuracy", "precision", "recall", "f1", "log_loss"}
        if sample == "Breast Cancer Wisconsin":
            expected.add("roc_auc")
        for values in logistic.metrics.values():
            if values:
                assert set(values) == expected

    frame, _ = sample_dataset("Diabetes")
    features, split = _split_for(frame, "target", "regression")
    linear = fit_ols(split, "regression", "target", features)
    knn = fit_knn(split, "regression", "target", features)
    linear_result = ModelResult("Linear Regression", "regression", "target",
                                features, {}, linear.metrics)
    knn_result = ModelResult("k-Nearest Neighbors", "regression", "target",
                             features, {}, knn.metrics)
    for sample_name in ("train", "validation", "test"):
        assert set(linear_result.metrics[sample_name]) == set(knn_result.metrics[sample_name]) == {
            "rmse", "mae", "r2"
        }



def test_iris_knn_scores_follow_neighbor_count_and_match_predictions():
    frame, _ = sample_dataset("Iris")
    features, split = _split_for(frame, "species", "classification")
    outcomes = {k: fit_knn(split, "classification", "species", features, k=k)
                for k in (1, 5, 10, 50)}
    for k, outcome in outcomes.items():
        for sample in ("train", "validation", "test"):
            predicted = outcome.predictions[sample]["predicted"]
            actual = outcome.predictions[sample]["actual"]
            assert outcome.metrics[sample]["accuracy"] == (predicted == actual).mean()
    assert outcomes[1].metrics["train"]["accuracy"] < 1.0
    assert len({outcome.metrics["test"]["accuracy"] for outcome in outcomes.values()}) > 1
    assert outcomes[10].metrics["test"]["accuracy"] == 1.0
    assert outcomes[50].metrics["test"]["accuracy"] < 1.0

    distance_weighted = fit_knn(split, "classification", "species", features,
                                k=2, weights="distance")
    training_rows = distance_weighted.predictions["train"]
    assert distance_weighted.metrics["train"]["accuracy"] == (
        training_rows["actual"] == training_rows["predicted"]
    ).mean()
    assert distance_weighted.metrics["train"]["accuracy"] < 1.0
    assert distance_weighted.metrics["validation"]["accuracy"] == 0.9
    assert distance_weighted.metrics["test"]["accuracy"] == 0.9333333333333333

def test_logistic_binary_and_multiclass_pages_fit_through_widgets():
    for sample, target in (("Breast Cancer Wisconsin", "diagnosis"), ("Iris", "species")):
        frame, _ = sample_dataset(sample)
        features, split = _split_for(frame, target, "classification")
        app = _prepared_app(frame, "classification", target, features, split)
        app = app.switch_page("app_pages/logistic_regression.py").run()
        assert not app.exception
        app.button[0].click().run()
        assert not app.exception
        _assert_display_values_have_at_most_four_decimals(app)
        assert any(result.method_name == "Logistic Regression"
                   for result in app.session_state["results"])


def test_linear_regression_diabetes_page_formats_display_values():
    frame, _ = sample_dataset("Diabetes")
    features, split = _split_for(frame, "target", "regression")
    app = _prepared_app(frame, "regression", "target", features, split)
    app = app.switch_page("app_pages/linear_regression.py").run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    _assert_display_values_have_at_most_four_decimals(app)


def test_knn_iris_classification_and_diabetes_regression_pages_fit():
    for sample, target, problem in (("Iris", "species", "classification"),
                                    ("Diabetes", "target", "regression")):
        frame, _ = sample_dataset(sample)
        features, split = _split_for(frame, target, problem)
        app = _prepared_app(frame, problem, target, features, split)
        app = app.switch_page("app_pages/knn.py").run()
        assert not app.exception
        app.button[0].click().run()
        assert not app.exception
        assert any(result.method_name == "k-Nearest Neighbors"
                   for result in app.session_state["results"])



def test_knn_page_hides_stale_result_until_new_neighbor_count_is_fit():
    frame, _ = sample_dataset("Iris")
    features, split = _split_for(frame, "species", "classification")
    app = _prepared_app(frame, "classification", "species", features, split)
    app = app.switch_page("app_pages/knn.py").run()
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state["results"][-1].parameters["k"] == 5

    app.number_input[0].set_value(50).run()
    assert not app.exception
    assert any("select Fit model" in element.value for element in app.info)
    app.button[0].click().run()
    assert not app.exception
    result = app.session_state["results"][-1]
    assert result.parameters["k"] == 50
    assert result.metrics["test"]["accuracy"] == 0.8

def test_kmeans_iris_and_comparison_pages_render_results():
    frame, _ = sample_dataset("Iris")
    features = list(frame.select_dtypes(include="number").columns)
    app = _prepared_app(frame, "clustering", None, features, None)
    app = app.switch_page("app_pages/kmeans.py").run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert any(result.method_name == "K-Means Clustering" for result in app.session_state["results"])

    frame, _ = sample_dataset("Diabetes")
    features, split = _split_for(frame, "target", "regression")
    app = _prepared_app(frame, "regression", "target", features, split)
    app.session_state["results"] = [
        ModelResult("Linear Regression", "regression", "target", features, {},
                    {"train": {"rmse": 1.0}, "validation": {"rmse": 1.2}, "test": {"rmse": 1.3}}),
        ModelResult("k-Nearest Neighbors", "regression", "target", features, {},
                    {"train": {"rmse": 1.4}, "validation": {"rmse": 1.1}, "test": {"rmse": 1.2}}),
    ]
    app = app.switch_page("app_pages/model_comparison.py").run()
    assert not app.exception
    assert any("k-Nearest Neighbors" in element.value for element in app.markdown)


def test_iris_classification_comparison_renders_two_labeled_model_matrices():
    frame, _ = sample_dataset("Iris")
    features, split = _split_for(frame, "species", "classification")
    classes = list(pd.unique(split["y_train"]))
    matrix = confusion_table(split["y_test"], split["y_test"], classes)
    app = _prepared_app(frame, "classification", "species", features, split)
    app.session_state["results"] = [
        ModelResult("Logistic Regression", "classification", "species", features,
                    {"positive_class": None, "cutoff": 0.5,
                     "false_positive_cost": None, "false_negative_cost": None},
                    {"train": {"f1": 0.92, "accuracy": 0.93},
                     "validation": {"f1": 0.9333, "accuracy": 0.94,
                                    "precision": 0.94, "recall": 0.93, "log_loss": 0.2},
                     "test": {"f1": 0.91, "accuracy": 0.92,
                              "precision": 0.92, "recall": 0.91, "log_loss": 0.3}},
                    tables={"summary": {"classes": 3}, "classes": classes,
                            "confusion": {"test": matrix}}),
        ModelResult("k-Nearest Neighbors", "classification", "species", features,
                    {"k": 5, "metric": "euclidean", "weights": "uniform",
                     "standardize": True},
                     {"train": {"f1": 0.93, "accuracy": 0.94,
                                "recall": 0.93, "log_loss": 0.2},
                     "validation": {"f1": 0.9333, "accuracy": 0.94,
                                     "recall": 0.93, "log_loss": 0.2},
                     "test": {"f1": 0.95, "accuracy": 0.96,
                               "recall": 0.95, "log_loss": 0.1, "roc_auc": 0.97}},
                    tables={"classes": classes, "confusion": {"test": matrix}}),
    ]
    app = app.switch_page("app_pages/model_comparison.py").run()
    assert not app.exception
    assert len(app.radio) == 2
    assert "F1 (macro)" in app.selectbox[0].options
    assert "precision (macro)" not in app.selectbox[0].options
    assert "ROC AUC" not in app.selectbox[0].options
    assert any("Metrics not recorded for every model" in caption.value
               for caption in app.caption)
    assert any("tied for the best validation F1 (macro)" in element.value
               for element in app.markdown)
