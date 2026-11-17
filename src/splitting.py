"""Reproducible train, validation, and test splitting."""

from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split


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
