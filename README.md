# Dataiku Vertex AI LLM Plugin

**Author:** Stephen Mazzei  
**Organization:** Dataiku  
**Version:** 1.2.0  
**Status:** Active Development  
**Platform:** Dataiku DSS / LLM Mesh  
**Integration:** Google Cloud Vertex AI  
**Target DSS versions:** 14 and 15 (live validation pending)

> **Author Notes**
>
> This plugin is intended to extend Dataiku's native LLM Mesh capabilities by providing custom integrations with models hosted on Google Cloud Vertex AI.
>
> Development focuses on maintaining compatibility with Dataiku Agents, Cobuild, and other LLM Mesh features while keeping the implementation lightweight, modular, and maintainable.
>
> This is a custom plugin implementation and should not be assumed to be an officially supported Dataiku product integration.
>
> **Version 1.1.0:** Improved Gemini Cobuild tool schema compatibility by normalizing unsupported JSON Schema keywords (validation-only constraints) and translating `const` into a single-value `enum` when possible. This reduces schema-related failures while preserving structural schema validation.

---

## Overview

The **Dataiku Vertex AI LLM Plugin** provides a Python-based integration between Dataiku DSS and Google Cloud Vertex AI.

One shared implementation is maintained on `v15-patch` for DSS 14 and DSS 15.
It accepts the supported request shapes without DSS-version detection. Local
regression tests do not establish compatibility with a running DSS instance;
see [COMPATIBILITY.md](COMPATIBILITY.md) for validation status and prerequisites.

It allows Dataiku to interact with supported Vertex AI-hosted language models through the Dataiku LLM Mesh interface.

The plugin is designed to support:

- LLM completion requests
- Multi-turn conversations
- Dataiku Agents
- Function and tool calling
- Text embedding requests
- Dataiku Cobuild
- Token usage reporting
- Model finish-reason handling
- Streaming-compatible responses

Model capabilities may vary depending on the implementation and the underlying Vertex AI endpoint.

## Architecture

The integration uses Dataiku's Python LLM plugin interface.

```text
Dataiku DSS
    |
    +-- LLM Mesh
          |
          +-- Python LLM Plugin
                |
                +-- Model Implementation
                |     |
                |     +-- Request Configuration
                |     +-- Message Conversion
                |     +-- Tool Definitions
                |     +-- Response Formatting
                |
                +-- Shared Vertex AI Libraries
                      |
                      +-- Authentication
                      +-- Gemini API Integration
                      +-- Tool Schema Conversion
                      +-- Usage Metadata
                      +-- Streaming Helpers
                            |
                            v
                    Google Cloud Vertex AI
                            |
                            v
                       Gemini Model
```

The architecture separates model-specific implementations from reusable Vertex AI functionality.

## Repository Structure

The following represents the known core components of the plugin.

```text
.
├── plugin.json
├── README.md
├── AGENTS.md
│
├── python-llms/
│   └── gemini-flash/
│       ├── llm.py
│       └── llm.json
│
├── python-lib/
│   └── vertexai_shared/
│       ├── auth.py
│       ├── gemini.py
│       └── streaming.py
│
└── tests/
    ├── test_gemini_flash_llm.py
    └── test_vertexai_shared_gemini.py
```

Additional model implementations and configuration files may be present depending on the repository version.

### Key Components

| Component | Purpose |
|---|---|
| `plugin.json` | Dataiku plugin metadata |
| `python-llms/` | Dataiku LLM implementations |
| `llm.py` | Dataiku `BaseLLM` integration |
| `llm.json` | Model configuration interface |
| `auth.py` | Google Cloud authentication |
| `gemini.py` | Gemini API and request/response conversion |
| `streaming.py` | Dataiku streaming response helpers |
| `tests/` | Unit and regression tests |

## Requirements

### Dataiku

- Dataiku DSS with Python LLM plugin support
- LLM Mesh enabled and configured
- Appropriate permissions to install and configure plugins

A previous revision was reported to work with Cobuild on **Dataiku DSS 14.7.3**.
The current shared implementation still requires live validation on both DSS versions.

### Google Cloud

- Google Cloud project
- Vertex AI API enabled
- Access to the intended Vertex AI model
- Appropriate IAM permissions for model inference
- Network connectivity between Dataiku DSS and Vertex AI

### Python

The plugin requires a compatible Python code environment with the dependencies used by its authentication and Vertex AI integration modules.

Refer to the plugin's code environment configuration for the exact Python version and dependency requirements.

## Installation

1. Install the plugin into Dataiku DSS using the plugin management interface or your established plugin deployment process.
2. Configure or update the plugin's Python code environment.
3. Verify the required Python dependencies are installed.
4. Configure Google Cloud authentication.
5. Create and configure an LLM connection using the plugin's model implementation.
6. Select the desired Vertex AI model and configure its supported parameters.
7. Test a basic completion request before enabling advanced workflows.

Configuration options depend on the model implementation.

## Authentication

The plugin uses shared authentication functionality located in:

`python-lib/vertexai_shared/auth.py`

Authentication must provide valid Google Cloud credentials with permission to invoke the configured Vertex AI endpoint.

Use the authentication method appropriate for the deployment environment and security requirements.

**Security recommendations:**

- Prefer managed credentials or workload identity where available.
- Avoid embedding service account keys directly in source code.
- Do not commit credentials, access tokens, or private keys.
- Apply least-privilege IAM permissions.
- Keep sensitive information out of application logs.

## Embedding Support

The Gemini Flash, Gemma 4, and Gemma legacy connectors expose a `MyEmbeddingModel`
class inheriting Dataiku's `BaseEmbeddingModel`, alongside the chat `MyLLM` class.
Discovery and invocation by the actual DSS 14 and DSS 15 runtimes remain unverified;
local tests use DSS base-class doubles.

Chat and embedding configuration are intentionally separate. A chat model ID or Gemma chat deployment is not assumed to support embeddings.

### Supported Embedding Backends

| Connector | Backend | Request contract |
|---|---|---|
| Gemini Flash | Google-managed Vertex text embedding publisher model | REST `projects/{project}/locations/{location}/publishers/google/models/{embedding_model_id}:predict` with `instances[].content`, `instances[].task_type`, `parameters.autoTruncate`, and optional `parameters.outputDimensionality` |
| Gemma 4 | Deployed Vertex AI embedding endpoint | Vertex endpoint `predict` with `instances[].content` and `instances[].input_type` (`query` or `document`) |
| Gemma legacy | Deployed Vertex AI embedding endpoint | Vertex endpoint `predict` with `instances[].content` and `instances[].input_type` (`query` or `document`) |

The Gemini backend uses the Google-managed Vertex text embedding contract verified from the installed Vertex AI SDK. The Gemma backend preserves the existing dedicated endpoint and PSC routing, but requires a deployed embedding endpoint whose serving container accepts `content` plus `input_type` and returns an embedding vector in `embedding`, `embeddings.values`, or `values`. Validate this Gemma serving contract against the actual deployed model before production use.

### Gemini Flash Embedding Configuration

- `embedding_model_id`: Google-managed embedding publisher model ID, default `text-embedding-005`.
- `embedding_location`: Regional Vertex AI location for embedding inference; defaults to the plugin-level location. `global` is not supported for this embedding backend.
- `embedding_dimensions`: Optional requested output dimensionality.
- `embedding_timeout_seconds`: Request timeout, default `60`.
- `embedding_query_task_type`: Query task type, default `RETRIEVAL_QUERY`.
- `embedding_document_task_type`: Document task type, default `RETRIEVAL_DOCUMENT`.

### Gemma Embedding Configuration

- `embedding_endpoint_id`: Vertex endpoint ID for a deployed embedding model; required when invoking embeddings.
- `embedding_endpoint_type`: `PRIVATE_PSC` or `DEDICATED`, separate from the chat endpoint type.
- `embedding_dimensions`: Optional expected vector length; mismatched responses are rejected.
- `embedding_timeout_seconds`: Request timeout, default `60`.

Embedding requests must provide a non-empty `text` value. Query embeddings use
the query task/input type by default. Document hints are accepted in the query,
settings, or `settings.context`, using `purpose`, `inputType`, `input_type`, or
`type`. The values `document`, `documents`, and `retrieval_document` are matched
without case sensitivity and with surrounding whitespace removed. Any recognized
document hint selects document behavior, including when another source says
`query`. Missing or malformed context is ignored. This preserves existing
top-level behavior while restoring the nested context handling from `v14-patch`.

## Supported Capabilities

The following capabilities have been implemented or validated for the Gemini Flash integration.

| Capability | Status |
|---|---|
| Basic LLM completions | Implemented |
| Multi-turn conversation history | Implemented |
| Gemini function declarations | Implemented |
| Function-call response parsing | Implemented |
| Tool-result handling | Implemented |
| Multiple tool-calling rounds | Implemented; historical live validation reported |
| Tool-choice configuration | Implemented |
| Prompt token reporting | Implemented |
| Completion token reporting | Implemented |
| Finish-reason reporting | Implemented |
| Streaming-compatible responses | Implemented |
| Dataiku Cobuild | Historical DSS 14.7.3 validation reported; current revision pending |
| Structured output | Not yet validated |
| True incremental token streaming | Not implemented |

Streaming-compatible responses currently use a completed model response and emit it through the Dataiku streaming interface. This should not be confused with incremental token streaming from Vertex AI.

## Dataiku Cobuild Integration

The following records a historical Gemini Flash Cobuild test on DSS 14.7.3.
It is not validation of the current shared revision on either DSS version.

### Validated Scenario: Web Application Creation

**Test prompt:**

```text
Create a simple HTML web application that allows a user
to enter their name and displays a personalized welcome
message.
```

**Result:** Successful

Cobuild successfully:

1. Communicated with the custom Gemini model through LLM Mesh.
2. Requested and executed Dataiku-managed tools.
3. Handled tool results across multiple model calls.
4. Created a Dataiku web application.
5. Updated HTML, JavaScript, and CSS files.
6. Completed the workflow and returned the created application.
7. Produced a functional web application verified in the browser.

The execution trace confirmed successful tool execution and populated token usage metadata.

This records the tested historical workflow; the current shared implementation
must repeat this validation on both DSS 14 and DSS 15.

### Additional Testing

Further scenarios include:

- Reading and inspecting project datasets
- Building or modifying Dataiku Flow objects
- Updating existing web applications
- Interacting with database-backed datasets
- Handling additional Cobuild tool schemas
- Recovering from tool execution errors

## Tool Calling and JSON Schema Compatibility

Dataiku provides tool definitions using JSON Schema.

The plugin converts these definitions into the schema format expected by Gemini function declarations.

This conversion is implemented in:

`python-lib/vertexai_shared/gemini.py`

Some JSON Schema keywords accepted by Dataiku may not be supported by the target Vertex AI API.

Schema compatibility must be handled carefully to preserve tool argument structure and avoid unexpected failures.

For example, unsupported schema validation keywords may require explicit translation or omission.

Changes to schema normalization should include regression tests.

## Token Accounting and Finish Reasons

The Gemini implementation maps Vertex AI response metadata to the Dataiku LLM interface.

### Token Usage

| Vertex AI | Dataiku |
|---|---|
| `usageMetadata.promptTokenCount` | `promptTokens` |
| `usageMetadata.candidatesTokenCount` | `completionTokens` |

### Finish Reasons

Gemini finish reasons are translated into the corresponding Dataiku completion status where supported.

This includes normal completion, tool-calling responses, output-length limits, and safety-related termination.

Accurate token reporting and finish-reason handling are important for LLM Mesh observability and Cobuild orchestration.

## Troubleshooting

### Empty Responses or Output Token Limits

A Vertex AI response may complete without returning text or function calls if the model exhausts its output token budget.

Gemini thinking tokens can consume part of this budget.

For workloads involving long prompts or complex tool calling, verify the configured maximum output token limit.

A previous Cobuild test encountered `MAX_TOKENS` with a 1,024-token output limit. Increasing the configured limit to 8,192 was followed by a successful test.

### Unsupported JSON Schema Keywords

An error similar to:

```text
Unsupported JSON schema keyword 'maxItems'
```

indicates that a Dataiku tool declaration contains a schema keyword not accepted by the plugin's current schema conversion logic.

Inspect the schema path reported by the exception.

Verify compatibility with the target Vertex AI API before modifying the normalizer.

### Authentication Failures

Verify:

- Google Cloud credentials
- IAM permissions
- Vertex AI API access
- Configured project and region
- Endpoint connectivity

### Tool-Calling Failures

Review:

- Tool declarations sent to Gemini
- Tool-choice configuration
- Gemini function-call responses
- Dataiku tool-call identifiers
- Tool execution results
- Subsequent conversation history

Use Dataiku LLM Mesh traces to identify the failing stage.

## Development and Testing

The Dataiku runtime dependency specification is
`code-env/python/spec/requirements.txt`. Local development uses
`requirements-dev.txt`, which includes that runtime specification and adds test,
lint, type-checking, and coverage tools. Pytest is not a plugin runtime requirement.

Use an ignored `.venv/` with Python **3.13.1** for this development baseline:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pip check
.venv/bin/python scripts/check_environment.py
.venv/bin/python -m ruff check .
.venv/bin/python scripts/check_types.py
.venv/bin/python -m pytest --cov --cov-report=term-missing --cov-report=json
```

Tests use installed Google/Requests libraries, DSS base-class doubles, and mocked
external I/O. No running Dataiku instance or Google credentials are needed.
Unexpected socket connections and ADC discovery fail tests.

**Customer-runtime parity: UNVERIFIED.** The existing Dataiku descriptor remains
unchanged and accepts Python 3.11–3.14. The customer's plugin Python version and
DSS-managed packages are unknown; other Python minors have not been run locally.

The starting baseline (`b7934d6`) passed **190 tests** and SDK import/API checks.
Current shared-implementation results are recorded in
[COMPATIBILITY.md](COMPATIBILITY.md).
Timed PSC embeddings use Google's documented authenticated REST `:predict` route
because `PrivateEndpoint.predict` in SDK 1.165.1 has no timeout argument. The
configured timeout applies to connection/read waits, not a strict end-to-end
deadline or server-side cancellation. PSC calls without an explicit timeout and
dedicated predictions retain their SDK paths.

See [PSC_TIMEOUT.md](PSC_TIMEOUT.md) for the investigation, transport/TLS behavior,
regressions and historical baseline results. [DEPENDENCIES.md](DEPENDENCIES.md)
records the dependency architecture, resolved versions, initial baseline, and
required Dataiku validation. Existing Ruff/mypy findings remain visible; no tests
are skipped or marked as expected failures.

Development conventions and Codex instructions are documented in:

`AGENTS.md`

### Development Guidelines

- Audit existing code before making changes.
- Prefer minimal, targeted modifications.
- Preserve Dataiku and Vertex AI integration contracts.
- Avoid unnecessary dependencies or refactoring.
- Add regression tests for compatibility fixes.
- Do not silently suppress errors.
- Do not expose credentials or sensitive request data in logs.

## Version History

### 1.2.0 — Current metadata version

- `plugin.json` was advanced from 1.1.0 to 1.2.0 in commit `55e7610` on December 8, 2026.
- The baseline includes the local dependency/development setup and PSC embedding timeout correction described above. Shared DSS 14/15 compatibility work does not assign a new release version or establish customer-runtime validation.

### 1.1.0

- Improved Dataiku Cobuild compatibility.
- Added Gemini tool-choice handling.
- Added prompt and completion token accounting.
- Improved finish-reason mapping.
- Enhanced empty-response diagnostics.
- Validated multi-round tool execution.
- Successfully tested Cobuild web application creation on DSS 14.7.3.
- Continued testing of additional tool schema compatibility.
- Improved JSON Schema normalization for Gemini tool declarations (omits validation-only constraints and translates `const` to `enum`).

### 1.0.2

- Improved Gemini tool-calling compatibility, token accounting, finish-reason reporting, and Cobuild integration.

### Earlier Versions

Historical changes for versions before 1.0.2 have not yet been documented.

---

## Maintenance

**Maintainer:** Stephen Mazzei  
**Organization:** Dataiku  
**Current Version:** 1.2.0

This repository is under active development. Features and compatibility should be validated against the specific Dataiku DSS version, Vertex AI endpoint, and model configuration in use.

## Disclaimer

This is a custom integration intended for development, testing, and use in appropriately managed Dataiku environments.

It is not an official statement of Dataiku product support or Google Cloud model compatibility. Validate functionality, security, and operational requirements before production deployment.
