# Agent conventions

- Write all app text, comments, and docstrings in English.
- Use helpers from `src/state.py` and store model outcomes as `ModelResult`.
- Fit scaling and other transformations on training data only to avoid leakage.
- Never add secrets, datasets, or `.venv` to Git; never push.
- Add tests for each method module and explain concepts clearly for students.
- Keep modules focused and follow the shared page layout: explanation, settings, train, results, interpretation and warnings.
