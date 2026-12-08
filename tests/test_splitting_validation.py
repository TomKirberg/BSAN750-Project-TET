"""Tests for problem-data validation before splitting."""

import pandas as pd

from src.data_loading import sample_dataset
from src.splitting import encode_categorical_features, validate_problem_data



def test_categorical_features_encode_automatically_and_preserve_target_labels():
    frame = pd.DataFrame({
        "job": pd.Series(["admin", "services", "admin", "retired"], dtype="category"),
        "housing": pd.Series(["yes", "no", "yes", "no"], dtype="category"),
        "y": pd.Series(["yes", "no", "no", "yes"], dtype="category"),
    })
    encoded = encode_categorical_features(frame, target="y")
    features = ["job_admin", "job_retired", "job_services", "housing_no", "housing_yes"]
    validation = validate_problem_data(encoded, features, "y", "classification")
    assert validation.is_valid
    assert encoded[features].select_dtypes(include="number").shape[1] == len(features)
    assert isinstance(encoded["y"].dtype, pd.CategoricalDtype)
    assert encoded["y"].tolist() == frame["y"].tolist()

    legacy_object_frame = pd.DataFrame({"city": ["Lawrence", "KC", "Lawrence", "KC"],
                                        "label": ["yes", "no", "no", "yes"]})
    legacy_encoded = encode_categorical_features(legacy_object_frame, target="label")
    assert "city_KC" in legacy_encoded.columns
    assert "city_Lawrence" in legacy_encoded.columns

def test_iris_classification_allows_text_target():
    frame, _ = sample_dataset("Iris")
    features = [column for column in frame.columns if column != "species"]
    validation = validate_problem_data(frame, features, "species", "classification")
    assert validation.is_valid
    assert validation.features == features


def test_text_feature_is_rejected_with_specific_message():
    frame = pd.DataFrame({"numeric": [1, 2], "text": ["a", "b"], "label": [0, 1]})
    validation = validate_problem_data(frame, ["numeric", "text"], "label", "classification")
    assert not validation.is_valid
    assert any("Feature column 'text' is not numeric" in error for error in validation.errors)


def test_numeric_target_with_missing_value_is_rejected():
    frame = pd.DataFrame({"feature": [1, 2, 3], "target": [1.0, None, 3.0]})
    validation = validate_problem_data(frame, ["feature"], "target", "regression")
    assert not validation.is_valid
    assert any("Target column 'target' contains missing values" in error
               for error in validation.errors)


def test_regression_rejects_text_target():
    frame = pd.DataFrame({"feature": [1, 2], "target": ["low", "high"]})
    validation = validate_problem_data(frame, ["feature"], "target", "regression")
    assert not validation.is_valid
    assert any("Regression target column 'target' is not numeric" in error
               for error in validation.errors)


def test_target_selected_as_feature_is_excluded_with_warning():
    frame = pd.DataFrame({"feature": [1, 2], "target": [3, 4]})
    validation = validate_problem_data(frame, ["feature", "target"], "target", "regression")
    assert validation.is_valid
    assert validation.features == ["feature"]
    assert any("has been excluded automatically" in warning
               for warning in validation.warnings)
