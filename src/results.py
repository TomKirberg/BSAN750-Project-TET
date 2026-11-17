"""Common model result format and session registry."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import streamlit as st


@dataclass
class ModelResult:
    """Outcome from one method, ready for comparison and display."""
    method_name: str
    problem_type: str
    target: str | None
    features: list[str]
    parameters: dict[str, Any]
    metrics: dict[str, dict[str, Any]]
    tables: dict[str, Any] = field(default_factory=dict)
    figures: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def register_result(result: ModelResult) -> None:
    """Insert or replace the result with the same method name."""
    current = list(st.session_state.get("results", []))
    current = [item for item in current if item.method_name != result.method_name]
    current.append(result)
    st.session_state.results = current


def get_results(problem_type: str | None = None) -> list[ModelResult]:
    """Return results, optionally filtered by problem type."""
    results = list(st.session_state.get("results", []))
    return [item for item in results if problem_type is None or item.problem_type == problem_type]
