"""Tests for labeled confusion-matrix data and shared rendering."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.data_loading import sample_dataset
from src.plots import confusion_table


ROOT = Path(__file__).resolve().parents[1]


def test_confusion_table_rows_are_actual_and_columns_are_predicted():
    table = confusion_table([0, 0, 1, 1, 1], [0, 1, 1, 1, 0], [0, 1])
    assert table.loc[0, 0] == 1
    assert table.loc[0, 1] == 1
    assert table.loc[1, 0] == 1
    assert table.loc[1, 1] == 2
    assert table.index.name == "Actual"
    assert table.columns.name == "Predicted"


def test_iris_confusion_table_uses_original_class_names():
    frame, _ = sample_dataset("Iris")
    classes = list(frame["species"].drop_duplicates())
    table = confusion_table(frame["species"], frame["species"], classes)
    assert list(table.index) == ["setosa", "versicolor", "virginica"]
    assert list(table.columns) == ["setosa", "versicolor", "virginica"]


def test_two_confusion_matrices_render_on_one_page_with_unique_keys():
    page = ROOT / "tests" / "fixtures" / "confusion_matrices_page.py"
    app = AppTest.from_file(str(page), default_timeout=15).run()
    assert not app.exception
    assert len(app.radio) == 2
