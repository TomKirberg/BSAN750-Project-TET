"""Dataset readers and bundled scikit-learn sample datasets."""

from io import BytesIO, StringIO
from typing import Any

import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris


class DataLoadError(ValueError):
    """Raised when an uploaded dataset cannot be read or is empty."""


def read_dataset(name: str, content: bytes) -> tuple[pd.DataFrame, dict[str, str]]:
    """Read a CSV or Excel upload, reporting detected format details."""
    suffix = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    if suffix == "csv":
        errors: list[str] = []
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                text = content.decode(encoding)
                try:
                    frame = pd.read_csv(StringIO(text), sep=None, engine="python", decimal=",")
                    delimiter = ";" if text.splitlines()[0].count(";") > text.splitlines()[0].count(",") else ","
                    if delimiter == "," and ";" in text.splitlines()[0]:
                        frame = pd.read_csv(StringIO(text), sep=";", decimal=",")
                        delimiter = ";"
                except Exception:
                    frame = pd.read_csv(StringIO(text), sep=";", decimal=",")
                    delimiter = ";"
                if frame.shape[1] == 1 and ";" in text.splitlines()[0]:
                    frame = pd.read_csv(StringIO(text), sep=";", decimal=",")
                    delimiter = ";"
                _validate_frame(frame)
                frame = infer_categorical_columns(frame)
                return frame, {"file_type": "CSV", "encoding": encoding, "delimiter": delimiter}
            except UnicodeDecodeError as exc:
                errors.append(str(exc))
            except Exception as exc:
                errors.append(str(exc))
        raise DataLoadError("We could not read this CSV. Check its encoding, separator, and contents.") from (ValueError(errors[-1]) if errors else None)
    if suffix == "xlsx":
        try:
            frame = pd.read_excel(BytesIO(content))
        except Exception as exc:
            raise DataLoadError("We could not read this Excel file. Please check that it is a valid .xlsx workbook.") from exc
        _validate_frame(frame)
        frame = infer_categorical_columns(frame)
        return frame, {"file_type": "Excel (.xlsx)", "encoding": "not applicable", "delimiter": "not applicable"}
    raise DataLoadError("Unsupported file type. Please upload a CSV or .xlsx file.")


def infer_categorical_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert low-cardinality text columns to pandas category dtype."""
    result = frame.copy()
    row_count = max(len(result), 1)
    max_categories = min(50, max(2, int(row_count ** 0.5)))
    text_columns = result.select_dtypes(include=["object", "string"]).columns
    for column in text_columns:
        values = result[column].dropna()
        if values.empty:
            continue
        numeric_values = pd.to_numeric(values, errors="coerce")
        if numeric_values.notna().mean() >= 0.95:
            continue
        if values.nunique() <= max_categories:
            result[column] = result[column].astype("category")
    return result


def _validate_frame(frame: pd.DataFrame) -> None:
    if frame.empty or len(frame.columns) == 0:
        raise DataLoadError("This file is empty or does not contain a data table.")


def sample_dataset(name: str) -> tuple[pd.DataFrame, str]:
    """Load a sample dataset included with scikit-learn."""
    loaders: dict[str, Any] = {
        "Iris": (load_iris, "species"),
        "Diabetes": (load_diabetes, "target"),
        "Breast Cancer Wisconsin": (load_breast_cancer, "diagnosis"),
    }
    if name not in loaders:
        raise DataLoadError("Please choose one of the available sample datasets.")
    loader, target_name = loaders[name]
    bunch = loader(as_frame=True)
    frame = bunch.data.copy()
    frame[target_name] = bunch.target
    if name == "Iris":
        frame[target_name] = frame[target_name].map(dict(enumerate(bunch.target_names)))
    elif name == "Breast Cancer Wisconsin":
        frame[target_name] = frame[target_name].map({0: "malignant", 1: "benign"})
    return infer_categorical_columns(frame), f"Sample: {name}"
