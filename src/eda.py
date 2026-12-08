"""Pure exploratory-analysis summaries."""

import pandas as pd


def correlation_matrix(frame: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Return correlations among numeric columns."""
    if method not in ("pearson", "spearman"):
        raise ValueError("Correlation method must be Pearson or Spearman.")
    return frame.select_dtypes(include="number").corr(method=method)


def filter_correlation_matrix(correlations: pd.DataFrame,
                              threshold: float) -> pd.DataFrame:
    """Hide matrix cells below an absolute correlation display threshold."""
    if not 0 <= threshold <= 1:
        raise ValueError("Correlation threshold must be between 0 and 1.")
    return correlations.where(correlations.abs() >= threshold)


def strong_correlation_pairs(frame: pd.DataFrame, threshold: float = 0.8,
                             method: str = "pearson") -> pd.DataFrame:
    """List unique numeric feature pairs whose absolute correlation meets threshold."""
    corr = correlation_matrix(frame, method)
    pairs = []
    for left_index, left in enumerate(corr.columns):
        for right in corr.columns[left_index + 1:]:
            value = corr.loc[left, right]
            if pd.notna(value) and abs(value) >= threshold:
                pairs.append({"Feature 1": left, "Feature 2": right, "Correlation": value})
    pairs.sort(key=lambda pair: abs(pair["Correlation"]), reverse=True)
    return pd.DataFrame(pairs, columns=["Feature 1", "Feature 2", "Correlation"])


def outlier_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Count numeric outliers by the 1.5-times-IQR rule."""
    rows = []
    for column in frame.select_dtypes(include="number").columns:
        values = frame[column].dropna()
        if values.empty:
            count = 0
            total = 0
        else:
            lower_quartile, upper_quartile = values.quantile([0.25, 0.75])
            spread = upper_quartile - lower_quartile
            count = int(((values < lower_quartile - 1.5 * spread) |
                         (values > upper_quartile + 1.5 * spread)).sum())
            total = len(values)
        rows.append({"Column": column, "Outliers": count,
                     "Outlier %": 100 * count / total if total else 0.0})
    return pd.DataFrame(rows, columns=["Column", "Outliers", "Outlier %"])


def target_correlations(frame: pd.DataFrame, target: str,
                        features: list[str] | None = None) -> pd.Series:
    """Return numeric feature correlations with a numeric target."""
    columns = features or [column for column in frame.columns if column != target]
    available = [column for column in [*columns, target] if column in frame.columns]
    numeric = frame[available].select_dtypes(include="number")
    if target not in numeric:
        return pd.Series(dtype=float, name="Correlation")
    return numeric.corr()[target].drop(labels=[target], errors="ignore").sort_values(
        key=lambda values: values.abs(), ascending=False
    ).rename("Correlation")
