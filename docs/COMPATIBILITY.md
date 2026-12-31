# Compatibility and validation

[Project README](../README.md) · [Development workflow](development.md)

## v1.3.1 release validation

The current plugin version is **1.3.1**, maintained on `v15-patch`. This release
finalization changes metadata and documentation only; the previously validated
runtime code and tests are preserved.

| Check | Release result |
| --- | --- |
| Full pytest suite | 487 passed, including 36 configuration/UI regressions |
| Python / Vertex SDK baseline | Python 3.13.1 / google-cloud-aiplatform 1.165.1 |
| Real SDK imports, interpreter, and API signatures | PASS (offline) |
| Dependency consistency (`pip check`) | PASS |
| Whitespace checks | PASS |
| Whole-repository Ruff | 14 existing findings; no new findings |
| Shared-code/scripts mypy | Nine existing errors in three files; no new errors |
| Four provider entrypoints checked independently | PASS |

The user reports successful live DSS validation for the pre-release baseline,
including resolution of the reproduced GPT-OSS few-shot/JSON generation failure
with the documented workaround. No live calls were made during release
finalization. Exact DSS patch versions, runtime packages, full scenario logs,
and a complete DSS 14/15/provider/deployment matrix were not supplied. The report
does not establish untested runtime parity, every embedding backend, or Cobuild
support for GPT-OSS. Preserve the scope of that evidence when distributing the
plugin; repeat the [target-environment checks](#live-dss-validation-requirements)
for deployments not covered by recorded results.

Current behavior and limits are in [GPT-OSS](gpt-oss.md),
[embeddings](embeddings.md), and [known issues](known-issues.md). The coverage
percentages and smaller suite counts below are historical consolidation evidence,
not newly measured release coverage.

## Historical shared DSS 14/15 consolidation

The remainder records the earlier consolidation baseline and its validation
status at that time. It does not describe the current release version or suite.

The maintained development branch is `v15-patch`. This work starts at
`b7934d64c28c120580afcb1f1f8479c8d78cd676` and restores useful embedding handling
from `v14-patch` at `e691df01817b0d5bc7a7eae85ca54caf7b3a8d77` without merging
branches or replacing the V15 provider implementations. Plugin metadata was
at version 1.2.0; that historical work assigned no new release version.

| Environment | Evidence | Status |
| --- | --- | --- |
| Local Python 3.13.1, installed Google SDK 1.165.1 | Provider tests with external I/O mocked; real SDK imports and signatures checked | Local checks pass except existing Ruff/mypy findings below |
| Actual DSS 14 | DSS-owned base classes and runtime not available locally | UNVERIFIED |
| Actual DSS 15 | DSS-owned base classes and runtime not available locally | UNVERIFIED |
| Customer code environment | Python, platform, DSS-managed packages and deployed endpoints unknown | Customer-runtime parity: UNVERIFIED |

Historical Cobuild results on DSS 14.7.3 describe an earlier revision. They do
not validate this shared revision. Readiness here means ready for integration
testing on both DSS versions, not approved for customer production deployment.

An earlier reported Gemini ingestion/Knowledge Bank search on DSS 15.3 is
preserved separately in [embedding validation history](embedding-validation-history.md).
It likewise does not establish compatibility of the current shared revision.
Source-observed provider issues still needing scoped follow-up are tracked in
[known issues](known-issues.md).

## Shared behavior

The only Python production change is in
`vertexai_shared.embeddings.is_document_request`. It accepts document hints from
the query, settings, and now `settings.context`. Each source must be a dictionary;
missing or malformed context is ignored. The recognized keys are `purpose`,
`inputType`, `input_type`, and `type`. String values `document`, `documents`, and
`retrieval_document` are matched after trimming whitespace and lowercasing.

Any recognized document hint selects document behavior; a query hint in another
source does not override it. Without a document hint, existing query behavior
remains. Inputs are not mutated. This is input-shape normalization shared by all
three providers, not a claim that a particular shape uniquely identifies a DSS
major version. No demonstrated incompatibility requires DSS-version detection.

Preserved V15 behavior includes:

- Gemini tool-result grouping, ordering, validation and existing regressions.
- Timed PSC prediction through the public authenticated REST transport, including
  timeout/error translation, prediction metadata and session cleanup.
- Regional embedding routing and rejection of `global` for Gemini embeddings;
  global routing for Gemini chat is asserted separately.
- Existing query defaults, document task/input types, dimension checks and all
  provider entrypoints. Chat and embedding deployments remain separate.
- Runtime/development dependency separation, SDK checks and development tooling.

The existing `code-env/python/desc.json` is unchanged, including accepted Python
3.11–3.14 interpreters. Runtime requirements, development requirements and
installed package versions were not changed. Only Python 3.13.1 was executed.
Dataiku SDK classes remain supplied by DSS in production and doubled in local
tests. No parallel V14 implementation or version-specific branch was added.

## Regression coverage and results

Local validation on 2026-12-29:

| Check | Result |
| --- | --- |
| Focused embedding tests | 89 passed |
| Full pytest suite with branch coverage | 233 passed; 0 failed, skipped or xfailed |
| Statement coverage | 85.22% (992/1,164 statements); starting baseline 85.12% |
| Branch coverage | 71.03% (412/580 branches); starting baseline 70.86% |
| Coverage combined statement/branch metric | 80.50%; terminal rounds to 81% |
| Real Google/Requests imports and SDK API signatures | PASS |
| Interpreter accepted by existing Dataiku descriptor | PASS, Python 3.13.1 |
| `pip check` | PASS, no broken requirements |
| Ruff, entire repository | FAIL, 14 existing findings; no added findings |
| Mypy, shared code/scripts | FAIL, 9 existing errors in 3 files |
| Mypy, each of the three provider entrypoints | PASS |

Rechecked on **2026-12-30** before committing the documentation and ignore-rule
cleanup: all 233 tests passed again with the same coverage; environment/SDK
checks and `pip check` passed. Ruff retained the same 14 findings and mypy the
same nine shared-code errors, with no new diagnostics. Runtime code, dependency
specifications, test sources and checker configuration matched the already
committed consolidation baseline `f453958` byte for byte. This rerun did not
perform any live DSS or cloud validation.

All original 190 baseline cases are retained. There are 43 additional cases:
six additional provider cases from combining query/settings/nested-context
document requests across Gemini and both Gemma providers, and 37 focused helper
cases. Existing exact URL, authentication, payload, timeout and output assertions
remain. The V14 global Gemini chat-routing assertion is restored.

Helper tests cover all supported keys and locations, aliases and normalization,
malformed context, non-dictionary inputs, query defaults, conflicting hints, and
input immutability. Existing PSC transport/error tests and Gemini tool tests
remain unchanged. No tests were weakened, skipped or marked expected failures.

### Static analysis disposition

Existing findings remain visible; no suppressions or relaxed configuration were
introduced. Ruff findings on the affected existing Python files were compared
with the starting commit. Mypy was also run with the starting `embeddings.py`
as a temporary shadow file and reports the same nine errors.

| Tool / location | Existing finding | Disposition |
| --- | --- | --- |
| Ruff, `embeddings.py:113` | TRY004, exception type suggestion | Preserve existing response-validation exception behavior; review separately |
| Ruff, `gemini.py:381,737` | SIM102, SIM118 | Defer unrelated style cleanup |
| Ruff, all three provider import blocks | I001 | Defer unrelated import formatting |
| Ruff, `gemma-4/llm.py:219` | F841, unused `prompt` binding | Review separately; the expression being evaluated must not be removed without assessing behavior |
| Ruff, `tests/test_embeddings.py:1,352` | I001, UP041 | Preserve existing import layout and explicit timeout exception regression |
| Ruff, `tests/test_gemini_flash_llm.py:336` | SIM117 | Defer unrelated test style cleanup |
| Ruff, auth/responses/tools test import blocks | I001 | Defer unrelated import formatting |
| Ruff, `test_vertexai_shared_client.py:3` | PLR0402 | Defer unrelated import style cleanup |
| Mypy, `tools.py:34` | Indexed assignment into inferred collection | Existing typing issue; separate targeted correction |
| Mypy, `gemini.py:176,246,259,286,632` | Six assignment/optional/argument errors | Existing typing issues; preserve working conversion behavior in this change |
| Mypy, `embeddings.py:123,147` | Optional `.get` and inferred collection assignment | Existing parsing/payload typing issues; separate targeted correction |

The new helper-test file passes Ruff. Full static analysis is not clean and
should not be represented as passing.

## Live DSS validation requirements

Use the same reviewed plugin artifact on actual customer-relevant DSS 14 and DSS
15 versions. Record exact DSS patch, OS, Python, resolved packages and deployment
configuration. Do not infer runtime parity from the descriptor alone.

1. Build/install the plugin code environment with DSS-managed core packages;
   repeat `pip check` and SDK import/signature checks inside that environment.
   Confirm actual `BaseLLM` and `BaseEmbeddingModel` imports, discovery and method
   contracts, including streaming callback and response/token formats.
2. Configure every connector through the real UI, including omitted optional
   fields and separate chat/embedding settings. Verify connection permissions,
   ADC/service-account authentication and refresh after token expiry.
3. Exercise ordinary chat, multi-turn chat, Agents/Cobuild tool calls and parallel
   tool results, grouping/order/validation, and completed-response streaming.
   Inspect Mesh traces and user-facing failures for correct outputs and no
   credential or sensitive-content disclosure.
4. Perform KB/RAG document ingestion and query retrieval through each provider.
   Capture sanitized actual query/settings shapes and verify document/query task
   selection, dimensionality, regional routing and context propagation. Confirm
   expected handling of DSS overflow settings; do not assume every possible DSS
   context field is implemented by accepting the document-purpose hint.
5. Exercise dedicated and PSC Gemma endpoints with the actual embedding serving
   contract (`content`/`input_type`, supported vector response shape), networking,
   IAM and certificate trust. Trigger slow responses, denied access, malformed
   responses, token refresh and endpoint failures; inspect timeouts and errors.
6. Repeat the historically reported Cobuild workflow and customer workflows on
   both DSS versions. Record which scenarios pass before claiming compatibility.

## Retained limitations

- Local tests use minimal DSS base-class doubles; they do not verify actual DSS
  request shapes, class discovery, callbacks, UI behavior or runtime isolation.
- Streaming emits a completed response through the DSS interface; it is not
  incremental Vertex token streaming.
- Gemini embedding `autoTruncate` remains enabled as before; this change does
  not implement a different DSS overflow policy or expand RAG context handling.
- PSC timeouts bound connection/read waits, not a strict total deadline or
  server cancellation. Endpoint readiness and credential-refresh work can add
  time. PSC TLS behavior matches the existing SDK path; customer certificate
  trust configuration still requires validation. See [PSC_TIMEOUT.md](PSC_TIMEOUT.md).
- The Gemma embedding serving contract and real service retry/error behavior
  require customer/cloud validation. No retry policy was changed.

Future DSS fixes should be reproduced against both versions and implemented in
shared code. Prefer accepting documented capabilities/input shapes. Add a
version-specific adjustment only after a concrete contract incompatibility is
verified, keeping its tests explicit and the adjustment small.

## Reproduce validation

Use the [development workflow](development.md#run-validation) for environment,
dependency, SDK, lint, type and full-suite coverage checks. For the focused
embedding checks recorded above, run from the repository root with the existing
Python 3.13.1 `.venv`:

```bash
.venv/bin/python -m pytest tests/test_embedding_purpose.py tests/test_embeddings.py -q --tb=short
```

Ruff and the shared-code mypy invocation currently exit nonzero as documented
above. Coverage/cache outputs and `.venv` remain ignored. This report records
the consolidation validation; it is not evidence of a deployment to DSS.
