"""Tests for workflow ordering helpers."""

from src.registry import MODULES, get_step_neighbors


def test_home_and_first_step_navigation():
    previous, following = get_step_neighbors(None)
    assert previous is None
    assert following is not None and following.step == 1
    previous, following = get_step_neighbors(1)
    assert previous is not None and previous.title == "Home"
    assert following is not None and following.step == 2


def test_last_step_has_previous_and_no_next():
    last_step = max(module.step for module in MODULES)
    previous, following = get_step_neighbors(last_step)
    assert previous is not None and previous.step == last_step - 1
    assert following is None
