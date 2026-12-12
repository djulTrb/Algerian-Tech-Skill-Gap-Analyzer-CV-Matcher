# Repository Engineering Guardrails

## Non-Negotiable Engineering & Anti-Slop Rules

1. **No Monolithic Notebooks:** All application logic lives in modular Python modules under `src/dz_skill_gap/`. Notebooks are forbidden except a thin, <=6-cell Google Colab runner (`notebooks/colab_gpu_runner.ipynb`) that only clones the repository and invokes CLI entrypoints from `src/`.
2. **Zero AI Comment Slop:** Never write narration comments (such as `# Load the dataset` or `# Loop through rows`). Use clear function and variable names, strict Python 3.11+ type annotations, and concise Google-style docstrings only on public functions and classes.
3. **Small, Composable Units:** Functions must do one job (target <=40 lines). No god-files, no `Any` type shortcuts, no dead code, no swallowed exceptions (`except Exception: pass`), and no fake or hardcoded mock metrics.
4. **Reproducible Tooling:** Use `uv` + `pyproject.toml`, `ruff`, `mypy`, `pytest`, and `pre-commit` (including `anti-slop-python`). Every step must pass `uv run ruff check .`, `uv run mypy src/`, and `uv run pytest -q` before moving on.
5. **Never Commit Data or Secrets:** Keep `data/`, `artifacts/`, `.env`, `kaggle.json`, and model weights excluded via `.gitignore`.

## Human-in-the-Loop Protocol

Whenever a step requires credentials, manual downloads, Algerian domain review, or GPU compute, stop execution, list the required actions in a numbered checklist, and wait for explicit user confirmation before proceeding.
