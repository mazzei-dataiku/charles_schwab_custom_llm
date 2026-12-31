# Version history

[Project README](../README.md)

Current release evidence and its limits are recorded in
[compatibility and validation](COMPATIBILITY.md#v131-release-validation).

## 1.3.1

- Added a limited-capability GPT-OSS provider for 20B and 120B through dedicated
  public Vertex AI endpoints, using existing ADC/service-account authentication.
  It preserves text conversation history and emits completed-response streaming,
  token metadata, and finish reasons. Endpoint size/aliases are selected by the
  configured deployment; dedicated endpoint configuration is checked at setup.
- Added **Reasoning effort** (`low`, `medium`, `high`), defaulting to `low` for
  existing and new connections. Existing generation defaults remain 1024 tokens
  and temperature 0.0; the token budget includes reasoning and final output.
- Resolved the reproduced GPT-OSS few-shot financial-news/JSON generation failure
  on the affected deployment through a targeted prefix-cache workaround related
  to [vLLM issue #31422](https://github.com/vllm-project/vllm/issues/31422).
  **Bypass prefix cache reuse** (`bypassPrefixCache`) defaults to true, with fresh
  cryptographically random salts for each supported HTTP attempt, including auth
  retries. Explicit false omits the salt. Disabling cross-request cache reuse may
  increase latency; disable only after validating a corrected serving deployment.
  This does not add enforced JSON/schema output or change model weights/prompts.
- Added sanitized setup, prediction, and response errors, including an actionable
  error for exhausted generation budgets without final content. Separate reasoning
  is excluded from answers. Missing usage counts are omitted; valid zeros remain.
- Changed the GPT-OSS icon to `fas fa-microchip`; plugin and other model icons
  are unchanged. Tools, embeddings, PSC, and Cobuild-specific integration remain
  unsupported for GPT-OSS and are not advertised as new capabilities.
- Defaulted optional embedding dimensions to `0` for native output. Missing,
  null, and blank values behave the same. Negative/non-integer values and booleans
  are rejected. Gemini sends positive dimensions to supporting models; Gemma
  retains positive expected-vector-length validation without resizing output.
- Retained Gemini's optional regional embedding override for existing connections;
  missing/null/blank inherits the plugin location. Embeddings still require a
  region even when Gemini chat uses `global`. Gemma inherits the plugin region.
- Preserved existing connection parameter names and explicit settings. No new
  runtime dependencies, shared-transport changes, or Gemini/Gemma chat changes
  accompany the release finalization.
- Local release validation: 487 tests pass, including the 36 configuration/UI
  regressions; SDK/environment and dependency consistency checks pass. The same
  14 Ruff findings and nine mypy errors remain. Successful live DSS validation
  is user-reported; exact runtime/version and scenario evidence were not supplied
  for a complete DSS 14/15 matrix. See the compatibility report for limits.

## 1.2.2 — Historical version increment

- Metadata and README were advanced in commit `79990bd` during GPT-OSS
  development. The finalized feature set is documented under 1.3.1 above.

## 1.2.1

- Metadata/documentation update in commit `5fd8595` following the shared DSS
  implementation work. Subsequent GPT-OSS changes are included in 1.3.1.

## 1.2.0

- `plugin.json` was advanced from 1.1.0 to 1.2.0 in commit `55e7610` on December 8, 2026.
- The baseline includes the [local dependency/development setup](development.md) and [PSC embedding timeout correction](PSC_TIMEOUT.md). Shared DSS 14/15 compatibility work does not assign a new release version or establish customer-runtime validation.

## 1.1.0

- Improved Dataiku Cobuild compatibility.
- Added Gemini tool-choice handling.
- Added prompt and completion token accounting.
- Improved finish-reason mapping.
- Enhanced empty-response diagnostics.
- Validated multi-round tool execution.
- Successfully tested Cobuild web application creation on DSS 14.7.3.
- Continued testing of additional tool schema compatibility.
- Improved JSON Schema normalization for Gemini tool declarations (omits validation-only constraints and translates `const` to `enum`).

## 1.0.2

- Improved Gemini tool-calling compatibility, token accounting, finish-reason reporting, and Cobuild integration.

## Earlier Versions

Historical changes for versions before 1.0.2 have not yet been documented.
