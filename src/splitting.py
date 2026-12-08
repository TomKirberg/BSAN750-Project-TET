"""Reproducible train, validation, and test splitting."""

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class ProblemValidation:
    """Validation outcome for selected features and target."""
    features: list[str]
    errors: list[str]
    warnings: list[str]

    @property
    def is_valid(self) -> bool:
        """Whether the selected data can be split for the chosen problem."""
        return not self.errors


def encode_categorical_features(frame: pd.DataFrame,
                                target: str | None = None) -> pd.DataFrame:
    """Add numeric indicator columns for categorical predictors, preserving labels."""
    result = frame.copy(deep=True)
    max_categories = min(50, max(2, int(max(len(result), 1) ** 0.5)))
    categorical_columns = result.select_dtypes(include=["category", "object", "string"]).columns
    for column in categorical_columns:
        if column == target:
            continue
        values = result[column]
        observed = values.dropna()
        if not isinstance(values.dtype, pd.CategoricalDtype):
            if observed.empty or observed.nunique() > max_categories:
                continue
            numeric_values = pd.to_numeric(observed, errors="coerce")
            if numeric_values.notna().mean() >= 0.95:
                continue
        indicators = pd.get_dummies(values, prefix=column, dtype=int)
        if values.isna().any():
            indicators.loc[values.isna(), :] = float("nan")
        result = pd.concat([result, indicators], axis=1)
    return result


def validate_problem_data(frame: pd.DataFrame, features: list[str],
                          target: str | None, problem_type: str) -> ProblemValidation:
    """Check feature and target requirements without changing the input data."""
    errors: list[str] = []
    warnings: list[str] = []
    selected_features = list(dict.fromkeys(features))
    if problem_type not in {"regression", "classification", "clustering"}:
        return ProblemValidation(selected_features, ["Choose regression, classification, or clustering."], warnings)

    if problem_type == "clustering":
        if target is not None:
            errors.append("Clustering does not use a target. Clear the target selection in step 4.")
    elif target is None:
        errors.append(f"Choose a target column for {problem_type} in step 4.")

    if target is not None and target in selected_features:
        selected_features.remove(target)
        warnings.append(f"Target column '{target}' was also selected as a feature and has been excluded automatically.")
    if not selected_features:
        errors.append("Choose at least one feature column in step 4.")

    for column in selected_features:
        if column not in frame.columns:
            errors.append(f"Feature column '{column}' was not found in the working data. Choose an existing column in step 4.")
            continue
        if frame[column].isna().any():
            errors.append(f"Feature column '{column}' contains missing values. Handle them in step 3 before splitting.")
        if not pd.api.types.is_numeric_dtype(frame[column]):
            errors.append(f"Feature column '{column}' is not numeric. Convert it to numeric or encode it in step 3 before splitting.")

    if target is not None:
        if target not in frame.columns:
            errors.append(f"Target column '{target}' was not found in the working data. Choose an existing column in step 4.")
        else:
            if frame[target].isna().any():
                errors.append(f"Target column '{target}' contains missing values. Handle them in step 3 before splitting.")
            if problem_type == "regression" and not pd.api.types.is_numeric_dtype(frame[target]):
                errors.append(f"Regression target column '{target}' is not numeric. Convert it to numeric in step 3 before splitting.")
    return ProblemValidation(selected_features, errors, warnings)


def split_data(frame: pd.DataFrame, features: list[str], target: str | None,
               problem_type: str, validation_fraction: float = 0.2,
               test_fraction: float = 0.2, seed: int = 42,
               stratified: bool = False) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Split selected columns, or return no split for clustering."""
    if problem_type == "clustering":
        return None, {"validation_fraction": 0.0, "test_fraction": 0.0, "train_fraction": 1.0, "seed": seed, "stratified": False}
    if target is None or not features:
        raise ValueError("Choose a target and at least one feature before splitting.")
    if validation_fraction < 0 or test_fraction <= 0 or validation_fraction + test_fraction >= 1:
        raise ValueError("Validation and test proportions must be non-negative and leave data for training.")
    x = frame[features].copy()
    y = frame[target].copy()
    test_size = test_fraction
    remaining_x, test_x, remaining_y, test_y = train_test_split(
        x, y, test_size=test_size, random_state=seed,
        stratify=y if stratified and problem_type == "classification" else None)
    actual_val = validation_fraction / (1 - test_fraction)
    if validation_fraction:
        stratify_remaining = remaining_y if stratified and problem_type == "classification" else None
        train_x, val_x, train_y, val_y = train_test_split(
            remaining_x, remaining_y, test_size=actual_val, random_state=seed,
            stratify=stratify_remaining)
    else:
        train_x, val_x, train_y, val_y = remaining_x, None, remaining_y, None
    bundle = {"X_train": train_x, "X_validation": val_x, "X_test": test_x,
              "y_train": train_y, "y_validation": val_y, "y_test": test_y}
    params = {"train_fraction": 1 - validation_fraction - test_fraction,
              "validation_fraction": validation_fraction, "test_fraction": test_fraction,
              "seed": seed, "stratified": stratified}
    return bundle, params
