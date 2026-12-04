"""Test page proving that several confusion displays have unique widget keys."""

import streamlit as st

from src.plots import confusion_table, render_confusion_matrix

class_order = ["setosa", "versicolor"]
matrix = confusion_table(["setosa", "setosa", "versicolor"],
                         ["setosa", "versicolor", "versicolor"], class_order)
st.title("Confusion matrix key test")
render_confusion_matrix(matrix, "model-a-train", "Model A · Train")
render_confusion_matrix(matrix, "model-b-test", "Model B · Test")
