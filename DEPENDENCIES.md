# Dependency management and local validation

This document records the dependency architecture and historical baseline.
See [COMPATIBILITY.md](COMPATIBILITY.md) for current shared DSS 14/15 validation;
the runtime and development requirements remain unchanged.

**Initial architecture assessment.** The version snapshot below is unchanged.
The subsequent [PSC timeout correction](PSC_TIMEOUT.md) supersedes the initial
two failing tests and SDK contract failure recorded here: that baseline has
**190 passing tests**, and real SDK imports/API checks pass. Current affected-file
lint/type findings and remaining customer validation limits are in that report.

Baseline reviewed on 2026-12-29, branch `v15-patch`, CPython **3.13.1**, macOS ARM64.
**Customer-runtime parity: UNVERIFIED.** The customer's plugin code-environment
Python version, operating system, and DSS-managed dependency versions are unknown.
This is a local validation record, not a customer deployment certification.

## Architecture

- `code-env/python/desc.json`: existing DSS configuration, preserved byte for byte.
  It accepts Python 3.11, 3.12, 3.13, and 3.14, uses `corePackagesSet: AUTO`, and
  installs DSS core packages. No schema fields were added or invented.
- `code-env/python/spec/requirements.txt`: authoritative plugin runtime requirements.
- `requirements-dev.txt`: includes the runtime file via `-r`, then development tools.
- `.venv/`: local development environment; ignored by Git and created without
  system site packages. It is not the Dataiku code environment.
- `pyproject.toml`: pytest discovery/import paths, coverage, Ruff, and mypy settings.
  Python syntax/type targets remain 3.11; this does not prove execution on every
  accepted Python minor.
- `scripts/check_environment.py`: offline interpreter, real SDK import, and SDK
  signature checks. It exits nonzero on a contract mismatch.
- `scripts/check_types.py`: runs mypy on shared code/scripts and then each Dataiku
  entrypoint separately. Dataiku's three unrelated files named `llm.py` otherwise
  cause mypy's duplicate-module error. Every invocation runs even after failures.

The pre-existing uncommitted removal of pytest from runtime requirements is
preserved. Production Python files, plugin descriptors, and provider functionality
were not changed. Existing `CODEX_HANDOFF.md` was left untouched. Nothing was
committed, pushed, deployed, or tested against customer/cloud services.

## Runtime requirements and rationale

Each runtime requirement retains `; python_version >= "3.11"`.

| Requirement | Why it is present |
| --- | --- |
| `google-cloud-aiplatform[endpoint]>=1.165.1,<2.0.0` | `vertexai_shared.client` imports `google.cloud.aiplatform` for initialization, endpoint construction and Gemma prediction. The endpoint extra supplies the SDK's optional `requests-toolbelt` adapter for long dedicated-endpoint timeouts. |
| `google-auth` | Service-account credentials, ADC discovery, token refresh, and Requests auth transport are directly used by `auth.py` and `gemini.py`. |
| `google-api-core` | `embeddings.py` directly imports Google API exceptions. Declared explicitly even though the SDK also requires it. |
| `anyio>=4.14.2` | No direct plugin usage. Retained security floor for the SDK → `google-genai` → AnyIO and HTTPX paths. |
| `requests>=2.33.0` | Direct REST transport for Gemini chat/embeddings and direct embedding exception imports; existing floor preserved. |
| `urllib3>=2.8.0` | No direct plugin usage. Retained security floor for Requests' HTTP stack. |

No Dataiku SDK package is installed from PyPI. DSS supplies its own SDK in
production; local tests supply only the two needed DSS base-class doubles.
Pytest, pytest-mock, Ruff, mypy, and coverage tooling are development-only.

The SDK lower bound is the release inspected and exercised locally, not a claim
that older releases cannot work. This release has the known PSC timeout defect
described below, so it is not a fully compatible production baseline.

The `<2.0.0` SDK bound follows Google's explicit recommendation in its
[published package documentation](https://pypi.org/project/google-cloud-aiplatform/).
Actual **1.165.1 wheel metadata** and installed source were inspected before
finalizing requirements. Upstream `main` can differ from released wheel metadata.
No blanket major-version caps or exact pins were added to transitive dependencies.
The resolver retains the SDK's own compatibility requirements, including:

- `google-auth>=2.47.0,<3.0.0`, `google-api-core[grpc]>=1.34.1,<3.0.0`
  with its documented excluded early 2.x releases;
- `protobuf>=3.20.2,<7.0.0` with excluded early 4.21 releases;
- `google-genai>=1.66.0,<3.0.0` for these Python versions;
- the resolved API Core's `protobuf>=6.33.5,<8.0.0`, which intersects the SDK's
  bound at `>=6.33.5,<7.0.0`;
- the resolved GenAI package's AnyIO `>=4.8.0,<5.0.0` and Requests `<3.0.0`,
  plus Requests' urllib3 `<3` requirement. Existing security floors fit these.

The SDK's `private-endpoints` extra was evaluated and deliberately excluded:
the **1.165.1 wheel** requires `urllib3>=1.21.1,<1.27` for that extra, and pip
reproduced a conflict with `urllib3>=2.8.0`. The floor was not lowered. PSC code
uses the SDK's `PrivateEndpoint` class and Requests, both importable without that
extra, but this does not establish live PSC compatibility.

## Development requirements

```text
-r code-env/python/spec/requirements.txt
pytest>=9.0.3
pytest-mock>=3.17.0
ruff>=0.17.8
mypy>=2.5.0
pytest-cov>=7.1.0
```

The existing pytest security floor was moved into the development specification.
Other development lower bounds identify the tools used for this baseline.
`pytest-cov` provides statement and branch coverage. These versions support Python
3.11 by package metadata; only Python 3.13.1 was executed. The runtime graph is
resolved separately to check development tools are not introduced into DSS.

## Reproduce the development setup

Run from the repository root. On the reviewed machine `/usr/local/bin/python3.13`
is the existing CPython 3.13.1 installation. On another machine select an installed
3.13.1 interpreter; do not assume `python3` selects that version.

```bash
/usr/local/bin/python3.13 -c 'import sys; assert sys.version_info[:3] == (3, 13, 1), sys.version'
/usr/local/bin/python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pip check
.venv/bin/python scripts/check_environment.py
.venv/bin/python -m ruff check .
.venv/bin/python scripts/check_types.py
.venv/bin/python -m pytest --cov --cov-report=term-missing --cov-report=json --tb=short
```

Run the checks as separate commands: SDK contract, lint, types, and pytest currently
have findings and return nonzero. Activation is optional; all commands explicitly
use `.venv/bin/python`. No credentials or DSS connection are needed.

For a runtime-only resolver report, independent of packages already installed:

```bash
.venv/bin/python -m pip install --dry-run --ignore-installed --report /tmp/schwab-runtime-resolution.json -r code-env/python/spec/requirements.txt
.venv/bin/python -m pip list --format=freeze
```

These commands reproduce the setup procedure. Requirement ranges deliberately
allow future compatible resolutions; the version snapshot below records the
observed installation, not a cross-platform lockfile or a guarantee of identical
future resolutions. No arbitrary transitive pins were introduced. Pip itself was
updated only in `.venv/` (resolved to 26.3.1).

Do not use Python below 3.11: the existing runtime markers skip packages instead
of rejecting an unsupported interpreter. The environment check compares the
running interpreter with `desc.json` and rejects an unlisted minor. Do not infer
the plugin Python version from a separate DSS RAG recipe's Python environment.

## Tests and validation limits

The original 140 tests pass with installed Google and Requests modules. The new
provider-boundary tests exercise real plugin authentication selection, token
refresh, chat payload construction, HTTP serialization, parsing, embedding task
selection, timeout/error translation, tool streaming, tool-result replay, and
Gemma endpoint routing. Only external I/O and SDK endpoint construction are mocked
in those tests. SDK endpoint mocks use `autospec=True` to enforce real signatures.

`tests/conftest.py` stubs DSS-owned `BaseLLM`/`BaseEmbeddingModel` only. It blocks
unexpected socket connections and ADC discovery. Requests is no longer replaced
by a default-success fake module; a missing transport mock fails the test.
No existing assertions were removed or relaxed. No failing tests were skipped,
marked `xfail`, or changed to assert that broken provider behavior is successful.

| Check | Local result |
| --- | --- |
| Python | 3.13.1, accepted by the unchanged 3.11–3.14 descriptor |
| Dependency resolution / `pip check` | See final results below |
| Real Google, Requests, and transport adapter imports | Pass, offline |
| SDK API contracts | **Fail:** `PrivateEndpoint.predict` has no `timeout` parameter |
| Full pytest suite | **155 passed, 2 failed**, no skips or expected failures |
| Coverage | 970/1,144 statements (**84.79%**), 404/574 branches (**70.38%**), combined **79.98%** |
| Ruff, whole repository | **16 existing findings**; new scripts, tests, and modified conftest pass |
| mypy | **9 existing errors** in shared production code; see final results below |

Coverage includes all production modules, including the currently unexercised
`prompts.py`; scripts/test scaffolding are outside the production coverage scope.
Coverage was measured on the run with two failures, not a fully passing run.
`coverage.json` and `.coverage` are ignored local artifacts.

The two failing tests are the `PRIVATE_PSC` cases for Gemma 4 and Gemma legacy in
`test_gemma_chat_and_embedding_use_sdk_boundary`. Chat reaches the SDK boundary,
but embedding calls pass `timeout=12.0` through `vertexai_shared.client.predict`
to `PrivateEndpoint.predict(instances, parameters=None, endpoint_override=None)`.
The real signature rejects `timeout` with `TypeError`. Dedicated embedding accepts
it. This is an existing plugin/SDK API incompatibility uncovered by stronger tests,
not a pip resolver conflict. A provider change needs separate functional scope;
no timeout was silently dropped and no working PSC embedding claim is made.

Ruff findings include existing import ordering, an unused Gemma prompt variable,
and simplification/exception recommendations. Mypy checks untyped function bodies;
existing errors concern inferred nested collection types, assignments, and optional
values in `tools.py`, `gemini.py`, and `embeddings.py`. They were not suppressed or
fixed by altering provider code. Only missing DSS SDK imports and the untyped
SDK-owned Requests Toolbelt adapter have scoped missing-import overrides.

## Required Dataiku/customer validation

**Customer-runtime parity remains UNVERIFIED** until all relevant evidence exists:

1. Identify the customer's actual **plugin** Python minor/patch, DSS version,
   operating system, architecture, and core package set.
2. Build the plugin code environment in that DSS installation using unchanged
   `desc.json`; record resolved versions and run its `pip check`. DSS AUTO core
   package constraints may differ from this isolated local environment.
3. Validate the corrected PSC embedding transport described in
   [PSC_TIMEOUT.md](PSC_TIMEOUT.md) against the actual customer endpoint. Do not
   infer endpoint compatibility from successful imports or local provider tests.
4. Validate real `BaseLLM`/`BaseEmbeddingModel` import, discovery, class lifecycle,
   connection configuration and worker invocation in DSS. Local inheritance tests
   only use doubles.
5. Confirm actual ADC/service-account token exchange, IAM, model access, regional
   REST calls, and dedicated/PSC DNS, certificates, routing and endpoint contracts.
6. Validate streaming chunks, finish reasons, usage metadata, tool calls and tool
   replay with DSS agents/Cobuild. Streaming remains completed-response chunking,
   not new incremental model streaming.
7. Validate embedding dataset and Knowledge Bank document/query-purpose context,
   dimensions, and the actual Gemma serving schema. Mocked request contracts do
   not verify the customer-deployed model/container.
8. Run a Python 3.11/3.12/3.14 and target-platform matrix before claiming those
   configurations tested. Their descriptor support was preserved without change.

No live Dataiku or Vertex validation was run in this task. No security scan is
claimed: dependency security floors are preserved, while `pip check` checks
dependency consistency rather than vulnerabilities.

## Final resolution and validation record

The following sections contain the observed local package versions and final
check output summaries. They are documentation only, not installation constraints.

### Observed resolved versions

Runtime-only resolution succeeded with **45 packages** and no
pytest, pytest-mock, pytest-cov, Ruff, mypy, or coverage. Its package versions
match the runtime portion of the installed development environment. Final
`pip check` reports **No broken requirements found**.

| Package | Version | Dependency scope |
| --- | --- | --- |
| `Pygments` | `2.21.1` | Local tooling only |
| `annotated-types` | `0.9.0` | Runtime (direct or transitive) |
| `anyio` | `4.16.0` | Runtime (direct or transitive) |
| `ast_serialize` | `0.13.1` | Local tooling only |
| `certifi` | `2026.11.20` | Runtime (direct or transitive) |
| `cffi` | `2.1.1` | Runtime (direct or transitive) |
| `charset-normalizer` | `3.5.3` | Runtime (direct or transitive) |
| `coverage` | `7.18.1` | Local tooling only |
| `cryptography` | `51.0.1` | Runtime (direct or transitive) |
| `distro` | `1.9.0` | Runtime (direct or transitive) |
| `docstring_parser` | `0.18.0` | Runtime (direct or transitive) |
| `google-api-core` | `2.46.2` | Runtime (direct or transitive) |
| `google-auth` | `2.63.7` | Runtime (direct or transitive) |
| `google-cloud-aiplatform` | `1.165.1` | Runtime (direct or transitive) |
| `google-cloud-bigquery` | `3.47.2` | Runtime (direct or transitive) |
| `google-cloud-core` | `2.9.2` | Runtime (direct or transitive) |
| `google-cloud-resource-manager` | `1.19.0` | Runtime (direct or transitive) |
| `google-cloud-storage` | `3.18.2` | Runtime (direct or transitive) |
| `google-crc32c` | `1.9.1` | Runtime (direct or transitive) |
| `google-genai` | `2.34.0` | Runtime (direct or transitive) |
| `google-resumable-media` | `2.11.1` | Runtime (direct or transitive) |
| `googleapis-common-protos` | `1.76.0` | Runtime (direct or transitive) |
| `grpc-google-iam-v1` | `0.14.6` | Runtime (direct or transitive) |
| `grpcio` | `1.86.1` | Runtime (direct or transitive) |
| `grpcio-status` | `1.86.1` | Runtime (direct or transitive) |
| `h11` | `0.16.0` | Runtime (direct or transitive) |
| `httpcore` | `1.0.9` | Runtime (direct or transitive) |
| `httpx` | `0.29.0` | Runtime (direct or transitive) |
| `idna` | `3.22` | Runtime (direct or transitive) |
| `iniconfig` | `2.3.1` | Local tooling only |
| `librt` | `0.17.0` | Local tooling only |
| `mypy` | `2.5.0` | Local tooling only |
| `mypy_extensions` | `1.2.0` | Local tooling only |
| `opentelemetry-api` | `1.46.2` | Runtime (direct or transitive) |
| `packaging` | `26.4` | Runtime (direct or transitive) |
| `pathspec` | `1.1.1` | Local tooling only |
| `pip` | `26.3.1` | Local tooling only |
| `pluggy` | `1.7.0` | Local tooling only |
| `proto-plus` | `1.29.0` | Runtime (direct or transitive) |
| `protobuf` | `6.33.6` | Runtime (direct or transitive) |
| `pyasn1` | `0.6.5` | Runtime (direct or transitive) |
| `pyasn1_modules` | `0.4.2` | Runtime (direct or transitive) |
| `pycparser` | `3.12` | Runtime (direct or transitive) |
| `pydantic` | `2.14.4` | Runtime (direct or transitive) |
| `pydantic_core` | `2.50.5` | Runtime (direct or transitive) |
| `pytest` | `9.2.0` | Local tooling only |
| `pytest-cov` | `7.1.0` | Local tooling only |
| `pytest-mock` | `3.17.0` | Local tooling only |
| `python-dateutil` | `4.0.0` | Runtime (direct or transitive) |
| `requests` | `2.34.2` | Runtime (direct or transitive) |
| `requests-toolbelt` | `1.0.0` | Runtime (direct or transitive) |
| `ruff` | `0.17.8` | Local tooling only |
| `sniffio` | `1.3.1` | Runtime (direct or transitive) |
| `tenacity` | `9.1.4` | Runtime (direct or transitive) |
| `typing-inspection` | `0.4.5` | Runtime (direct or transitive) |
| `typing_extensions` | `4.16.0` | Runtime (direct or transitive) |
| `tzdata` | `2026.6` | Runtime (direct or transitive) |
| `urllib3` | `2.8.1` | Runtime (direct or transitive) |
| `websockets` | `17.4` | Runtime (direct or transitive) |

### Final static diagnostics

Ruff reports 16 findings in pre-existing, unchanged production/test files.
The modified test scaffold and all new scripts/tests pass Ruff.

Mypy reports nine existing shared-code errors across 11 checked shared/script
files; all three separately checked `llm.py` entrypoints pass. Missing typing
metadata for Requests Toolbelt is handled by its scoped import override; no
production type diagnostics are suppressed.

| File | Lines | Existing diagnostics |
| --- | --- | --- |
| `python-lib/vertexai_shared/tools.py` | 34 | Indexed assignment into inferred collection |
| `python-lib/vertexai_shared/gemini.py` | 176, 246, 259, 286 (two), 632 | Nested collection assignments, optional `.strip()`, join item types, numeric assignment |
| `python-lib/vertexai_shared/embeddings.py` | 123, 147 | Optional `.get()` and nested collection assignment |

At this initial assessment, static checks ran without production source changes
and the complete test run was **155 passed / 2 failed**. The SDK contract
regressions were left visible as failures. The subsequent correction and current
**190 passed / 0 failed** results are documented in [PSC_TIMEOUT.md](PSC_TIMEOUT.md).

## Baseline commit preparation: validation and finding disposition

Checks were rerun on 2026-12-29 using the existing CPython 3.13.1 `.venv` before
staging the approved baseline. No production code, dependency versions, tests,
or checker configuration were changed during this preparation.

Version evidence: commit `55e761005df543f3a92ab237d2b3cb59e2f17cdb` changed
`plugin.json` from 1.1.0 to **1.2.0** on December 8, 2026. README history and
maintenance now match that metadata. No new release version was assigned.

| Check | Current result |
| --- | --- |
| Full pytest suite with coverage | **190 passed**, no skips or expected failures |
| Statement / branch coverage | **85.12% / 70.86%** |
| `scripts/check_environment.py` | Real SDK imports and actual API contracts pass |
| `python -m pip check` | No broken requirements found |
| Whole-repository Ruff | **14 existing findings**, exits 1 |
| `scripts/check_types.py` | **9 existing shared-code errors**, exits 1; all three independent `llm.py` checks pass |

### Ruff: retain and report, defer separate corrections

| Rule | Count and locations | Disposition |
| --- | --- | --- |
| `I001` | 7: `python-llms/gemini-flash/llm.py:3`, `python-llms/gemma-4/llm.py:2`, `python-llms/gemma-legacy/llm.py:2`, `tests/test_embeddings.py:1`, `tests/test_vertexai_shared_auth.py:1`, `tests/test_vertexai_shared_responses.py:1`, `tests/test_vertexai_shared_tools.py:1` | Import ordering; defer to a separately reviewed cleanup. |
| `TRY004` | 1: `python-lib/vertexai_shared/embeddings.py:111` | Changing `ValueError` to `TypeError` changes malformed-response behavior; defer to functional error-contract work. |
| `SIM102` | 1: `python-lib/vertexai_shared/gemini.py:381` | Conditional simplification; defer cleanup. |
| `SIM118` | 1: `python-lib/vertexai_shared/gemini.py:737` | Dictionary iteration simplification; defer cleanup. |
| `SIM117` | 1: `tests/test_gemini_flash_llm.py:336` | Test context-manager style; defer cleanup without relaxing assertions. |
| `F841` | 1: `python-llms/gemma-4/llm.py:219` | Unused prompt variable; do not blindly remove its `build_prompt()` call because it can affect validation/exception behavior. Review separately. |
| `UP041` | 1: `tests/test_embeddings.py:335` | Legacy `socket.timeout` alias; defer test cleanup. |
| `PLR0402` | 1: `tests/test_vertexai_shared_client.py:3` | Import alias style; defer cleanup. |

No `ruff --fix`, new rule exclusions, or per-file suppressions were used. The
earlier 16-finding count above is historical, before the PSC correction removed
an import-order finding and the redundant production timeout alias. The current
whole-repository count is 14. The new scripts/provider tests and modified test
scaffold pass Ruff; the affected embedding module retains the `TRY004` finding.

### Mypy: retain all nine diagnostics

| Location | Diagnostics | Disposition |
| --- | --- | --- |
| `python-lib/vertexai_shared/tools.py:34` | 1 indexed-assignment error on inferred collection type | Review nested dictionary typing separately; no cast/ignore added. |
| `python-lib/vertexai_shared/gemini.py:176` | 1 incompatible nested assignment | Review heterogeneous request-part typing separately. |
| `python-lib/vertexai_shared/gemini.py:246` and `:259` | 2 optional-value `.strip()` errors | Review message validation/type narrowing in functional follow-up. |
| `python-lib/vertexai_shared/gemini.py:286` | 2 errors: nested assignment and optional join items | Review system-message typing and validation separately. |
| `python-lib/vertexai_shared/gemini.py:632` | 1 float assignment into inferred integer-valued dictionary | Review generation-configuration typing separately. |
| `python-lib/vertexai_shared/embeddings.py:121` | 1 optional `.get()` error | Review response-statistics typing separately. |
| `python-lib/vertexai_shared/embeddings.py:145` | 1 indexed-assignment error on inferred nested collection | Review embedding payload typing separately. |

The shared-code/scripts invocation checked 11 files and returned these nine
errors. Each of the three Dataiku entrypoints was then checked independently and
passed. No new `type: ignore`, `Any` annotations, casts, or configuration changes
were used to hide diagnostics. Existing scoped missing-import handling remains
limited to the DSS-supplied SDK and the untyped Requests Toolbelt adapter.

These findings remain open and the commands intentionally return nonzero. This
baseline is not claimed to be lint/type clean, and deferral is not a waiver of
customer-release acceptance. Functional audit findings and **UNVERIFIED** live
Dataiku/customer-runtime parity remain outstanding.

`CODEX_HANDOFF.md` and local environments, caches, coverage, and credential files
are excluded from the approved staging allowlist. The handoff remains untracked
and was not edited; its exclusion does not rely on a Git ignore rule.
