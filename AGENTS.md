# Agent conventions

- Write all app text, comments, and docstrings in English.
- Use helpers from `src/state.py` and store model outcomes as `ModelResult`.
- Fit scaling and other transformations on training data only to avoid leakage.
- Never add secrets, datasets, or `.venv` to Git; never push.
- Add tests for each method module and explain concepts clearly for students.
- Keep modules focused and follow the shared page layout: explanation, settings, train, results, interpretation and warnings.
- Use shared page styling from `src/ui.py` helpers.
- Source interface colors only from `src/theme.py` and `.streamlit/config.toml`; do not hard-code colors in pages.
- Do not use KU logos, marks, or mascot images.
- Before every commit, run `.venv\Scripts\python -m pyflakes app.py app_pages src tests` and `.venv\Scripts\python -m pytest`.
- The visible workflow depends on the selected problem type; add modules through `src/registry.py` with supported problem types.
- Fixed previous/next side navigation is provided by `src/ui.py` and styled in `src/theme.py`.
- Home keeps methods for other problem types visible as muted, non-clickable tiles; model logic belongs in Streamlit-free helpers under `src/`.
- Every method must use `classification_metrics` or `regression_metrics` from `src/metrics.py` for train, validation, and test so new methods remain comparable.
