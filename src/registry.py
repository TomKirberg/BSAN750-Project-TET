"""Single source of truth for the learning workflow."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Module:
    step: int
    title: str
    page_file: str
    problem_types: tuple[str, ...]
    status: str
    description: str
    owner: str = "TBD"

    @property
    def slug(self) -> str:
        return self.page_file.rsplit("/", 1)[-1].removesuffix(".py").replace("_", "-")


MODULES = (
    Module(1, "Data Upload", "app_pages/data_upload.py", ("regression", "classification", "clustering"), "Working", "Load a file or try a sample dataset."),
    Module(2, "Data Cleaning & Inspection", "app_pages/data_cleaning.py", ("regression", "classification", "clustering"), "Placeholder", "Inspect and prepare the working dataset."),
    Module(3, "Exploratory Analysis", "app_pages/exploratory_analysis.py", ("regression", "classification", "clustering"), "Placeholder", "Explore patterns and relationships in the data."),
    Module(4, "Problem Description & Split", "app_pages/problem_split.py", ("regression", "classification", "clustering"), "Working", "Choose the task, target, features, and data split."),
    Module(5, "Linear Regression", "app_pages/linear_regression.py", ("regression",), "Placeholder", "Model a numeric outcome."),
    Module(6, "Logistic Regression", "app_pages/logistic_regression.py", ("classification",), "Placeholder", "Model a categorical outcome."),
    Module(7, "k-Nearest Neighbors", "app_pages/knn.py", ("regression", "classification"), "Placeholder", "Predict from nearby observations."),
    Module(8, "K-Means Clustering", "app_pages/kmeans.py", ("clustering",), "Placeholder", "Group observations without a target."),
    Module(9, "Model Comparison & Results", "app_pages/model_comparison.py", ("regression", "classification", "clustering"), "Placeholder", "Compare model performance and interpretations."),
)
