"""Static checks for undefined Python names."""

from io import StringIO
from pathlib import Path

from pyflakes.api import checkRecursive
from pyflakes.reporter import Reporter


def test_pyflakes_reports_no_undefined_names():
    project_root = Path(__file__).resolve().parents[1]
    output = StringIO()
    reporter = Reporter(output, output)
    checkRecursive(
        [str(project_root / path) for path in ("app.py", "app_pages", "src", "tests")],
        reporter,
    )
    undefined_findings = [line for line in output.getvalue().splitlines()
                          if "undefined name" in line]
    assert not undefined_findings, "\n".join(undefined_findings)
