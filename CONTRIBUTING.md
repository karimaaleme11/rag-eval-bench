# Contributing to rag-eval-bench

Thank you for contributing to `rag-eval-bench`! All pull requests are expected to pass the automated quality gates enforced in CI.

## Local Development Setup

```bash
git clone https://github.com/karimaaleme11/rag-eval-bench.git
cd rag-eval-bench
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Required Quality Gates

Before opening a pull request, run all checks locally:

```bash
ruff check src tests
mypy src
pytest --cov=rag_eval_bench --cov-fail-under=85
```

## Pull Request Expectations

- Keep API routes (`src/rag_eval_bench/api/`), database repositories (`src/rag_eval_bench/db/`), and domain logic (`ingestion/`, `retrieval/`, `evaluation/`) cleanly separated.
- Add unit or integration tests for every new feature or bug fix (tests must remain deterministic and offline-safe with zero live LLM calls in CI).
- Ensure strict `mypy` typing (`strict = true`) and `ruff` rules pass without suppression unless justified.
- Update `README.md` or `configs/` when changing CLI flags, environment variables, or API contracts.
