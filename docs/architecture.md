# Architecture and repository layout

[Project README](../README.md)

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
                   Gemini / Gemma / GPT-OSS Model
```

The architecture separates model-specific implementations from reusable Vertex AI functionality.

## Repository structure

```text
.
├── README.md
├── plugin.json
├── code-env/python/
│   ├── desc.json
│   └── spec/requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── docs/
├── python-llms/
│   ├── gemini-flash/
│   ├── gemma-4/
│   ├── gemma-legacy/
│   └── gpt-oss/
├── python-lib/vertexai_shared/
├── scripts/
└── tests/
```

Each provider directory contains `llm.py` and `llm.json`. Gemini and Gemma
entrypoints expose chat and embedding classes; GPT-OSS Phase 1 exposes chat only.
[Embedding validation scope](embeddings.md) and user-reported release evidence
are recorded in the [compatibility report](COMPATIBILITY.md#v131-release-validation).
All source paths in these guides are relative to the
repository root unless expressed as Markdown links.

### Key components

| Component | Purpose |
| --- | --- |
| [plugin.json](../plugin.json) | Dataiku plugin metadata |
| [python-llms/](../python-llms/) | Dataiku provider entrypoints and configuration interfaces |
| [auth.py](../python-lib/vertexai_shared/auth.py) | Google Cloud authentication |
| [client.py](../python-lib/vertexai_shared/client.py) | Vertex endpoint routing and prediction transport |
| [embeddings.py](../python-lib/vertexai_shared/embeddings.py) | Shared embedding validation and request/response handling |
| [gemini.py](../python-lib/vertexai_shared/gemini.py) | Gemini API integration, schema conversion and request/response processing |
| [gpt_oss.py](../python-lib/vertexai_shared/gpt_oss.py) | GPT-OSS text-chat validation, response normalization, and explicit tool rejection |
| [responses.py](../python-lib/vertexai_shared/responses.py) | Shared response formatting |
| [streaming.py](../python-lib/vertexai_shared/streaming.py) | Dataiku completed-response streaming helpers |
| [tests/](../tests/) | Unit and regression tests |
| [scripts/](../scripts/) | Offline SDK/environment and type checks |

Provider-specific details are in [Gemini chat/tools](gemini.md),
[GPT-OSS Phase 1](gpt-oss.md), and
[embeddings](embeddings.md). See [dependencies](DEPENDENCIES.md) for the code
environment architecture and [development](development.md) for local checks.
