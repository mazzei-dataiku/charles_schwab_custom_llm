# Version history

[Project README](../README.md)

These entries preserve the project release history. The current shared
implementation still requires [live DSS validation](COMPATIBILITY.md).

## Unreleased — Configuration and UI cleanup

- Changed the GPT-OSS model icon to `fas fa-microchip`; plugin and other model
  icons are unchanged. GPT-OSS prefix-cache behavior is unchanged.
- Defaulted optional embedding dimensions to `0` for native dimensions. Missing,
  null, and blank values also use native dimensions; negative/non-integer values
  and booleans are rejected. Gemini omits native dimension selection from its
  request; Gemma retains expected-length validation for positive settings.
- Clarified Gemini embedding location as an optional regional override, retaining
  existing explicit values and inheriting the plugin region for blank values.
  No plugin version change or live DSS/cloud validation is claimed.

## Unreleased — GPT-OSS configurable prefix-cache workaround

- Added the GPT-OSS-only **Bypass prefix cache reuse** Boolean connection setting
  (`bypassPrefixCache`), defaulting to true for existing and new connections.
- Preserved explicit false values: disabled connections omit `cache_salt`.
  Enabled connections retain fresh random salts on each supported HTTP attempt,
  including automatic authentication retries.
- Added configuration/isolation and retry regressions; Gemini, Gemma, embeddings,
  generation defaults, and plugin version remain unchanged. No live validation
  is claimed. See [GPT-OSS guidance](gpt-oss.md).

## 1.2.0 — Current metadata version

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
