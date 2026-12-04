"""Shared plotting helpers and labeled confusion matrices."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix

from src.formatting import format_number, format_percentage
from src.theme import DARK_BLUE, DARK_TEXT, GREY, KU_BLUE, WHITE


def confusion_table(y_true: Any, y_pred: Any,
                    class_order: list[Any]) -> pd.DataFrame:
    """Return counts with original class labels on actual rows and predicted columns."""
    labels = list(class_order)
    counts = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(counts, index=pd.Index(labels, name="Actual"),
                        columns=pd.Index(labels, name="Predicted"))


def render_confusion_matrix(matrix: Any, widget_key: str,
                            title: str | None = None,
                            class_names: list[Any] | None = None) -> None:
    """Render a labeled KU-blue confusion heatmap with a unique display toggle."""
    if not isinstance(matrix, pd.DataFrame):
        values = np.asarray(matrix)
        labels = list(class_names) if class_names is not None else []
        if len(labels) != values.shape[0]:
            labels = list(range(values.shape[0]))
        names = [str(value) for value in labels]
        matrix = pd.DataFrame(values, index=pd.Index(names, name="Actual"),
                              columns=pd.Index(names, name="Predicted"))
    if matrix.index.name != "Actual" or matrix.columns.name != "Predicted":
        matrix = matrix.copy()
        matrix.index = pd.Index([str(value) for value in matrix.index], name="Actual")
        matrix.columns = pd.Index([str(value) for value in matrix.columns], name="Predicted")
    mode = st.radio("Display", ("Counts", "Share of actual class (%)"),
                    horizontal=True, key=f"{widget_key}-display")
    counts = matrix.to_numpy(dtype=float)
    totals = counts.sum(axis=1)
    shares = np.divide(counts * 100, totals[:, None], out=np.zeros_like(counts),
                       where=totals[:, None] != 0)
    shown = counts if mode == "Counts" else shares
    plot = np.column_stack((shown, totals))
    figure, axis = plt.subplots(figsize=(max(5.2, len(matrix.columns) * 1.1),
                                         max(2.6, len(matrix.index) * .8)))
    color_map = LinearSegmentedColormap.from_list("ku-blue-confusion", [WHITE, KU_BLUE])
    axis.imshow(plot, cmap=color_map, aspect="auto", vmin=0,
                vmax=max(float(np.nanmax(plot)), 1.0))
    axis.set_xticks(range(len(matrix.columns) + 1),
                    [*map(str, matrix.columns), "Total actual"])
    axis.set_yticks(range(len(matrix.index)), list(map(str, matrix.index)))
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    if title:
        axis.set_title(title)
    midpoint = max(float(np.nanmax(plot)), 1.0) / 2
    for row in range(plot.shape[0]):
        for column in range(plot.shape[1]):
            value = plot[row, column]
            label = format_percentage(value / 100, 1) if mode != "Counts" and column < len(matrix.columns) else format_number(value, 0)
            axis.text(column, row, label, ha="center", va="center",
                      color=WHITE if value > midpoint else DARK_TEXT)
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)
    st.caption("Diagonal cells are correct predictions; off-diagonal cells are confusions.")


def comparison_bar_chart(table: pd.DataFrame, samples: list[str], metric_label: str,
                         bounded_score: bool = False) -> tuple[Any, Any]:
    """Create a grouped comparison chart with its legend below the axes."""
    figure, axis = plt.subplots(figsize=(max(8, min(14, len(table) * 1.4)), 3.0))
    positions = np.arange(len(table))
    width = 0.8 / max(len(samples), 1)
    palette = (KU_BLUE, DARK_BLUE, GREY)
    values_by_sample: dict[str, list[float | None]] = {}
    for index, sample in enumerate(samples):
        column = f"{sample.title()} {metric_label}"
        values = []
        for value in table[column]:
            try:
                number = float(value)
                values.append(number if np.isfinite(number) else None)
            except (TypeError, ValueError):
                values.append(None)
        values_by_sample[sample] = values
        centers = positions + (index - (len(samples) - 1) / 2) * width
        bars = axis.bar(centers, [np.nan if value is None else value for value in values],
                        width=width, label=sample.title(), color=palette[index % len(palette)])
        for bar, value, center in zip(bars, values, centers):
            if value is not None:
                axis.annotate(format_number(value),
                              (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                              xytext=(0, 2), textcoords="offset points", ha="center",
                              va="bottom", fontsize=8, clip_on=False)
    numeric_values = [value for values in values_by_sample.values()
                      for value in values if value is not None]
    maximum = max(numeric_values, default=0.0)
    upper = max(0.05, maximum * 1.18)
    if bounded_score and maximum <= 1:
        upper = min(1.1, upper)
    axis.set_ylim(0, upper)
    for index, sample in enumerate(samples):
        centers = positions + (index - (len(samples) - 1) / 2) * width
        for row, value in enumerate(values_by_sample[sample]):
            if value is None:
                axis.text(centers[row], upper * 0.025, "n/a", ha="center",
                          va="bottom", fontsize=7, rotation=90)
    import textwrap
    axis.set_xticks(positions, [textwrap.fill(str(name), 16) for name in table["Method"]])
    axis.set_ylabel(metric_label)
    axis.set_title(f"{metric_label} by method")
    handles, labels = axis.get_legend_handles_labels()
    if handles:
        figure.legend(handles, labels, loc="lower center", ncol=len(handles),
                      frameon=False, bbox_to_anchor=(0.5, 0.005))
    figure.subplots_adjust(bottom=0.28, top=0.86)
    return figure, axis
