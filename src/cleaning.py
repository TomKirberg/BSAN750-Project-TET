"""Pure data inspection and cleaning operations."""

from typing import Any

import pandas as pd


def inspect_frame(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarize columns, values, duplicates, constants, and type hints."""
    rows = len(frame)
    column_rows = []
    hints: list[str] = []
    for column in frame.columns:
        series = frame[column]
        missing = int(series.isna().sum())
        column_rows.append({
            "Column": column,
            "Dtype": str(series.dtype),
            "Missing": missing,
            "Missing %": (100 * missing / rows) if rows else 0.0,
            "Unique values": int(series.nunique(dropna=True)),
        })
        if not pd.api.types.is_numeric_dtype(series) and series.notna().any():
            converted = pd.to_numeric(series, errors="coerce")
            convertible = int((converted.notna() & series.notna()).sum())
            if convertible / max(int(series.notna().sum()), 1) >= 0.8:
                hints.append(f"{column} contains mostly numeric values stored as {series.dtype} text.")
        if pd.api.types.is_integer_dtype(series) and 1 < series.nunique(dropna=True) <= 10:
            hints.append(f"{column} is an integer column with few distinct values; it may be categorical.")
    numeric = frame.select_dtypes(include="number")
    categorical = frame.select_dtypes(exclude="number")
    categorical_summaries = {
        column: frame[column].value_counts(dropna=False).head(5)
        for column in categorical.columns
    }
    constants = [column for column in frame.columns if frame[column].nunique(dropna=False) <= 1]
    return {
        "shape": frame.shape,
        "columns": pd.DataFrame(column_rows),
        "numeric_summary": numeric.describe().T,
        "categorical_summary": categorical_summaries,
        "duplicate_rows": int(frame.duplicated().sum()),
        "constant_columns": constants,
        "hints": hints,
    }


def convert_column(frame: pd.DataFrame, column: str, target_type: str) -> tuple[pd.DataFrame, int]:
    """Convert one column and return the count of newly missing values."""
    result = frame.copy(deep=True)
    original = result[column]
    if target_type == "numeric":
        converted = pd.to_numeric(original, errors="coerce")
        newly_missing = int((original.notna() & converted.isna()).sum())
        result[column] = converted
    elif target_type == "category":
        result[column] = original.astype("category")
        newly_missing = 0
    elif target_type == "text":
        result[column] = original.astype("string")
        newly_missing = 0
    else:
        raise ValueError("Choose numeric, category, or text as the new column type.")
    return result, newly_missing


def drop_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Return a copy without the selected columns."""
    if len(columns) >= len(frame.columns):
        raise ValueError("Keep at least one column in the working dataset.")
    return frame.drop(columns=columns).copy(deep=True)


def drop_duplicate_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with duplicate rows removed."""
    return frame.drop_duplicates().copy(deep=True)


def handle_missing(frame: pd.DataFrame, column: str, method: str,
                   constant: Any = None) -> pd.DataFrame:
    """Handle missing values in one column using the requested method."""
    result = frame.copy(deep=True)
    series = result[column]
    if method == "drop rows":
        return result.dropna(subset=[column]).copy(deep=True)
    if method == "drop column":
        if len(result.columns) == 1:
            raise ValueError("Keep at least one column in the working dataset.")
        return result.drop(columns=[column]).copy(deep=True)
    if method == "mean":
        if not pd.api.types.is_numeric_dtype(series):
            raise ValueError("Mean filling is available only for numeric columns.")
        fill_value = series.mean()
        if pd.isna(fill_value):
            raise ValueError("This column has no observed value to use for mean filling.")
    elif method == "median":
        if not pd.api.types.is_numeric_dtype(series):
            raise ValueError("Median filling is available only for numeric columns.")
        fill_value = series.median()
        if pd.isna(fill_value):
            raise ValueError("This column has no observed value to use for median filling.")
    elif method == "most frequent":
        modes = series.mode(dropna=True)
        if modes.empty:
            raise ValueError("This column has no observed value to use for most-frequent filling.")
        fill_value = modes.iloc[0]
    elif method == "constant":
        if pd.api.types.is_numeric_dtype(series):
            try:
                fill_value = pd.to_numeric(constant, errors="raise")
            except (ValueError, TypeError) as exc:
                raise ValueError("Enter a numeric constant for this numeric column.") from exc
        else:
            fill_value = constant
    else:
        raise ValueError("Choose a supported missing-value action.")
    if isinstance(series.dtype, pd.CategoricalDtype) and fill_value not in series.cat.categories:
        series = series.cat.add_categories([fill_value])
    result[column] = series.fillna(fill_value)
    return result


def one_hot_encode(frame: pd.DataFrame, columns: list[str],
                   drop_first: bool = False) -> pd.DataFrame:
    """Return a copy with selected categorical columns one-hot encoded."""
    return pd.get_dummies(frame.copy(deep=True), columns=columns,
                          drop_first=drop_first, dtype=int)
