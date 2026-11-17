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
        return frame, {"file_type": "Excel (.xlsx)", "encoding": "not applicable", "delimiter": "not applicable"}
    raise DataLoadError("Unsupported file type. Please upload a CSV or .xlsx file.")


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
    return frame, f"Sample: {name}"
