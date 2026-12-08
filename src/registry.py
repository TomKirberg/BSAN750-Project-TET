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
    group: str
    owner: str = "TBD"

    @property
    def slug(self) -> str:
        return self.page_file.rsplit("/", 1)[-1].removesuffix(".py").replace("_", "-")


@dataclass(frozen=True)
class StepTarget:
    """A destination in the user-facing workflow navigation."""
    step: int | None
    title: str
    page_file: str

    @property
    def link_label(self) -> str:
        """Return the compact label used for a workflow link."""
        return "Home" if self.step is None else f"Step {self.step}: {self.title}"


MODULES = (
    Module(1, "Data Upload", "app_pages/data_upload.py", ("regression", "classification", "clustering"), "Working", "Load a file or try a sample dataset.", "Data"),
    Module(2, "Exploratory Analysis", "app_pages/exploratory_analysis.py", ("regression", "classification", "clustering"), "ready", "Explore patterns and relationships in the data.", "Data"),
    Module(3, "Data Cleaning & Inspection", "app_pages/data_cleaning.py", ("regression", "classification", "clustering"), "ready", "Inspect and prepare the working dataset.", "Data"),
    Module(4, "Problem Description & Split", "app_pages/problem_split.py", ("regression", "classification", "clustering"), "Working", "Choose the task, target, features, and data split.", "Data"),
    Module(5, "Linear Regression", "app_pages/linear_regression.py", ("regression",), "ready", "Model a numeric outcome.", "Methods"),
    Module(6, "Logistic Regression", "app_pages/logistic_regression.py", ("classification",), "ready", "Model a categorical outcome.", "Methods"),
    Module(7, "k-Nearest Neighbors", "app_pages/knn.py", ("regression", "classification"), "ready", "Predict from nearby observations.", "Methods"),
    Module(8, "K-Means Clustering", "app_pages/kmeans.py", ("clustering",), "ready", "Group observations without a target.", "Methods"),
    Module(9, "Model Comparison & Results", "app_pages/model_comparison.py", ("regression", "classification", "clustering"), "ready", "Compare model performance and interpretations.", "Results"),
)


HOME_TARGET = StepTarget(None, "Home", "app_pages/home.py")


def visible_modules(problem_type: str | None) -> list[Module]:
    """Return shared workflow steps and methods available for the selected task."""
    if problem_type is not None and problem_type not in {
        "regression", "classification", "clustering",
    }:
        raise ValueError(f"Unknown problem type: {problem_type}")
    return [
        module for module in sorted(MODULES, key=lambda item: item.step)
        if module.step <= 4 or (
            problem_type is not None and problem_type in module.problem_types
        )
    ]


def get_step_neighbors(
    current_step: int | None,
    problem_type: str | None = None,
) -> tuple[StepTarget | None, StepTarget | None]:
    """Return adjacent destinations in the workflow visible for this task."""
    ordered = [HOME_TARGET, *(
        StepTarget(module.step, module.title, module.page_file)
        for module in visible_modules(problem_type)
    )]
    for index, destination in enumerate(ordered):
        if destination.step == current_step:
            previous = ordered[index - 1] if index > 0 else None
            following = ordered[index + 1] if index + 1 < len(ordered) else None
            return previous, following
    raise ValueError(f"Unknown workflow step: {current_step}")
