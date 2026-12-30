# Local development and validation

[Project README](../README.md)

Run all commands below from the repository root. The Dataiku runtime dependency
specification is `code-env/python/spec/requirements.txt`. Local development uses
`requirements-dev.txt`, which includes that runtime specification and adds test,
lint, type-checking, and coverage tools. Pytest is not a plugin runtime requirement.
The [dependency reference](DEPENDENCIES.md) explains the constraints and records
observed package versions.

## Create the local environment

Use Python **3.13.1** and the Git-ignored `.venv/`. On the reviewed machine,
`/usr/local/bin/python3.13` is that interpreter. On another machine select the
installed 3.13.1 interpreter explicitly; do not assume `python3` selects it.

```bash
python3.13 -c 'import sys; assert sys.version_info[:3] == (3, 13, 1), sys.version'
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-dev.txt
```

Activation is optional because the commands explicitly use `.venv/bin/python`.
Requirement ranges allow future compatible resolutions; they are not a lockfile
or a guarantee of identical package versions on another platform.

## Run validation

Run checks independently so an existing lint/type failure does not hide later
results:

```bash
.venv/bin/python -m pip check
.venv/bin/python scripts/check_environment.py
.venv/bin/python -m ruff check --output-format concise .
.venv/bin/python scripts/check_types.py
.venv/bin/python -m pytest --cov --cov-report=term-missing --cov-report=json -q --tb=short
```

Tests use installed Google/Requests libraries, DSS base-class doubles, and mocked
external I/O. No running Dataiku instance or Google credentials are needed.
Unexpected socket connections and ADC discovery fail tests. Coverage/cache
outputs and the local environment are ignored by Git.

The [compatibility report](COMPATIBILITY.md#regression-coverage-and-results) is
the current local validation record. It includes coverage, the existing Ruff/mypy
findings and their disposition, and focused embedding-test commands. Those
static checks currently return nonzero; no suppressions or skipped/expected-fail
tests were introduced to make them pass. The earlier dependency and PSC reports
are explicitly historical.

## Runtime parity and integration testing

**Customer-runtime parity: UNVERIFIED.** The existing Dataiku descriptor accepts
Python 3.11–3.14. Only Python 3.13.1 was executed locally; the customer's plugin
Python version and DSS-managed packages are unknown. Do not infer the plugin
Python version from a separate DSS RAG recipe environment.

Use the same plugin implementation for DSS 14 and DSS 15. Follow the
[live validation checklist](COMPATIBILITY.md#live-dss-validation-requirements)
before claiming compatibility with either actual runtime. Local SDK checks do
not establish Dataiku class discovery, callback contracts, UI behavior, deployed
model compatibility or cloud connectivity.

## Development guidelines

- Audit existing code before making changes.
- Prefer minimal, targeted modifications.
- Preserve Dataiku and Vertex AI integration contracts.
- Avoid unnecessary dependencies or refactoring.
- Add regression tests for compatibility fixes.
- Do not silently suppress errors.
- Do not expose credentials or sensitive request data in logs.

Keep conventional tool instruction files such as `AGENTS.md` at the repository
root if added locally. No such file is present in the reviewed checkout.

`AGENTS.md` and the historical `CODEX_HANDOFF.md` are ignored local files. The
handoff is retained as a private archive; current guides and open issues under
`docs/` supersede its obsolete branch, dependency and test instructions.
