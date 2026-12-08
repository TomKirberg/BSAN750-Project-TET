"""Unit tests for exploratory-analysis summaries."""

import pandas as pd
from pathlib import Path
from streamlit.testing.v1 import AppTest

from src.eda import (filter_correlation_matrix, outlier_summary,
                     strong_correlation_pairs)


def test_strong_correlation_pairs_are_unique_and_thresholded():
    frame = pd.DataFrame({"x": [1, 2, 3, 4, 5], "same": [2, 4, 6, 8, 10],
                          "other": [5, 1, 4, 2, 3]})
    pairs = strong_correlation_pairs(frame, threshold=0.99)
    assert len(pairs) == 1
    assert {pairs.iloc[0]["Feature 1"], pairs.iloc[0]["Feature 2"]} == {"x", "same"}



def test_correlation_threshold_mutes_cells_below_absolute_cutoff():
    matrix = pd.DataFrame([[1.0, 0.9, 0.2], [0.9, 1.0, -0.4], [0.2, -0.4, 1.0]])
    low = filter_correlation_matrix(matrix, 0.1)
    high = filter_correlation_matrix(matrix, 0.8)
    assert low.notna().sum().sum() > high.notna().sum().sum()
    assert pd.isna(high.iloc[0, 2])
    assert pd.notna(low.iloc[0, 2])

def test_outlier_counts_use_one_point_five_iqr_rule():
    frame = pd.DataFrame({"value": [0, 0, 0, 0, 0, 100]})
    summary = outlier_summary(frame)
    assert summary.loc[0, "Outliers"] == 1
    assert summary.loc[0, "Outlier %"] == 100 / 6


def test_eda_grouped_boxplot_page_path():
    project_root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=10)
    frame = pd.DataFrame({
        "measurement": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "group": ["A", "A", "A", "B", "B", "B"],
    })
    app.session_state["dataset_name"] = "EDA boxplot sample"
    app.session_state["raw_df"] = frame.copy()
    app.session_state["working_df"] = frame.copy()
    app.session_state["problem_type"] = None
    app.session_state["target"] = None
    app.session_state["features"] = []
    app.session_state["split"] = None
    app.session_state["results"] = []
    app.run()
    app.switch_page("app_pages/exploratory_analysis.py").run()
    assert not app.exception
