# Contributing

## AI assistance

Disclose any significant use of AI assistance in the merge request, along with
its extent, e.g. "This MR was written primarily by Claude Code".

## Local development

Install the dependencies and the git hooks, which run ruff on every commit.
ckzg (pulled in by web3) has no python 3.15 wheel yet, so `uv sync` builds it
from source and needs a C compiler and `make`:

```sh
uv sync
uv run pre-commit install
```

Create your `.env` and set at least `RPC_BASE_URL` and `IDENTITY_ADDRESS`:

```sh
cp .env.example .env
```

Run the observer, `main.py` loads `.env` via python-dotenv:

```sh
uv run python main.py
```

Everything is configured from environment variables, see `.env.example` and
the table in the [README](README.md#configuration).

## Workflow

Work on a short-lived branch off `main` and open a merge request.
[CODEOWNERS](CODEOWNERS) lists who reviews which paths. Commits follow
[conventional commits](https://www.conventionalcommits.org/en/v1.0.0/).

Before pushing:

```sh
uv run ruff check . && uv run ruff format --check .
uv run pytest
```

## Dependencies

Add dependencies with `uv add <package>` (or `uv add --dev`), which pins them
in `pyproject.toml` and updates `uv.lock`. Commit both files together.

## Code layout

- `main.py` is the entry point
- `configuration/` holds the env config and the contract artifacts in
  `configuration/artifacts/`
- `observer/` holds the observer loop and the validation
- `tests/` holds the tests

A new top-level directory the image needs has to be added to `.dockerignore`,
which only lets listed paths into the image.

## Tests

Tests are pytest functions under `tests/`, they run with `uv run pytest`. They
run offline.
