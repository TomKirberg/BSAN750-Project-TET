"""Tests for workflow ordering helpers."""

from src.registry import get_step_neighbors, visible_modules


def test_visible_modules_without_a_problem_type_are_shared_steps_only():
    modules = visible_modules(None)
    assert [module.step for module in modules] == [1, 2, 3, 4]
    assert [module.title for module in modules[1:3]] == [
        "Exploratory Analysis", "Data Cleaning & Inspection"
    ]


def test_visible_modules_are_filtered_by_problem_type():
    assert [module.step for module in visible_modules("regression")] == [1, 2, 3, 4, 5, 7, 9]
    assert [module.step for module in visible_modules("classification")] == [1, 2, 3, 4, 6, 7, 9]
    assert [module.step for module in visible_modules("clustering")] == [1, 2, 3, 4, 8, 9]


def test_home_and_first_step_navigation_without_a_problem_type():
    previous, following = get_step_neighbors(None, None)
    assert previous is None
    assert following is not None and following.step == 1
    previous, following = get_step_neighbors(1, None)
    assert previous is not None and previous.title == "Home"
    assert following is not None and following.step == 2
    previous, following = get_step_neighbors(2, None)
    assert previous is not None and previous.title == "Data Upload"
    assert following is not None and following.title == "Data Cleaning & Inspection"
    previous, following = get_step_neighbors(3, None)
    assert previous is not None and previous.title == "Exploratory Analysis"
    assert following is not None and following.title == "Problem Description & Split"
    previous, following = get_step_neighbors(4, None)
    assert previous is not None and previous.step == 3
    assert following is None


def test_neighbors_follow_filtered_steps_for_each_problem_type():
    expected = {
        "regression": (5, 7),
        "classification": (6, 7),
        "clustering": (8, 8),
    }
    for problem_type, (first_method, previous_before_results) in expected.items():
        previous, following = get_step_neighbors(4, problem_type)
        assert previous is not None and previous.step == 3
        assert following is not None and following.step == first_method
        last_step = visible_modules(problem_type)[-1].step
        previous, following = get_step_neighbors(last_step, problem_type)
        assert previous is not None and previous.step == previous_before_results
        assert following is None
    previous, following = get_step_neighbors(9, "classification")
    assert previous is not None and previous.step == 7
    assert following is None
