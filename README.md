# ML Learning App

An educational Streamlit app for learning machine learning methods by applying them step by step to one dataset. The app is analytical only and makes no runtime network calls.

## Setup on Windows

1. Clone the repository and open PowerShell in its folder.
2. Create a virtual environment: `python -m venv .venv`
3. Install packages: `.venv\Scripts\python -m pip install -r requirements.txt`
4. Run the app: `.venv\Scripts\python -m streamlit run app.py`
5. Run tests: `.venv\Scripts\python -m pytest`

Before every commit, run `.venv\Scripts\python -m pyflakes app.py app_pages src tests` and `.venv\Scripts\python -m pytest`.

## Project structure

- `app.py`: grouped top navigation and current-dataset status bar.
- `app_pages/`: one page per workflow step.
- `src/`: shared state, result format, module registry, data loading, splitting, and UI helpers.
- `tests/`: data, state, results, split, and page smoke tests.

## Team workflow

Work on your own branch named `name/task`. Pull before starting, make small commits, and open a pull request. Never work directly on `main`. The team leader handles commits and pushes.

## How to build a module

1. Add its metadata to `src/registry.py`; navigation and the Home workflow table read from this registry.
2. Add one page file under `app_pages/`. Use the shared header and a short Learn box.
3. Follow the standard order: explanation, settings, train, results, interpretation and warnings.
4. Read data and task information through helpers in `src/state.py`; do not access raw session-state keys in pages.
5. Fit preprocessing only on training data. Evaluate with the shared train, validation, and test split.
6. Store outcomes using `ModelResult` and `register_result` from `src/results.py` so the comparison page can use them.
7. Add tests for the method, including page smoke coverage.

The current foundation includes working upload and problem/split steps. Other method pages are placeholders and are owned by TBD until assigned.

## Visual theme

The KU-inspired palette and shared page styling live in `src/theme.py`; Streamlit theme settings are mirrored in `.streamlit/config.toml`.
The interface uses KU Blue, dark blue, crimson accents, and light neutral cards, with Streamlit semantic colors reserved for status messages.
The design uses the default sans-serif font, no external assets, and no KU logos, marks, or mascot images.
