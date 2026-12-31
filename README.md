# Dataiku Vertex AI LLM Plugin

**Version:** 1.3.1  
**Maintainer:** Stephen Mazzei, Dataiku  
**Status:** v1.3.1 release prepared for review and distribution

A custom Charles Schwab LLM Mesh plugin that connects Dataiku DSS to Google Cloud Vertex AI. It provides access to Gemini Flash, Gemma 4, and legacy Gemma models through a unified integration.

GPT-OSS 20B and 120B are available through a separate Phase 1 provider using a
Dedicated or Private Service Connect (PSC) Vertex AI endpoint. It supports text
chat, conversation history, usage/finish metadata, and completed-response streaming. Tools, embeddings,
and Cobuild-specific features are unsupported for this provider; see the
[GPT-OSS guide](docs/gpt-oss.md) for setup and validation limits.
The PSC route has automated transport coverage; live GPT-OSS PSC deployment
validation remains outstanding.

GPT-OSS defaults to low reasoning effort and enabled prefix-cache bypass; the
latter can be disabled on validated serving deployments. Embedding dimensions
default to native output (`0`), with regional location inheritance and an optional
Gemini override. See [v1.3.1 release notes](docs/changelog.md#131) and the
[validation record](docs/COMPATIBILITY.md#v131-release-validation).

The plugin supports chat completions, multi-turn conversations, tool and function calling, text embeddings, token usage reporting, finish-reason handling, and completed-response streaming for LLM Mesh, Agents, and Cobuild workflows. Available capabilities depend on the selected provider and deployed model.

## Quick setup

1. Ensure access to the required Google Cloud Vertex AI projects, models, endpoints, credentials, and IAM permissions.
2. Install the plugin in Dataiku DSS and build its Python code environment using `code-env/python/desc.json` and `code-env/python/spec/requirements.txt`.
3. Configure authentication and an LLM connection, select the desired model or endpoint, and test a basic completion.

See the [setup guide](docs/setup.md) for installation and authentication details, and the [embedding guide](docs/embeddings.md) for embedding configuration.

## Development

Set up the local development environment:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

See the [development guide](docs/development.md) for additional testing, linting, type checking, and environment validation instructions.

## Documentation

| Guide | Contents |
| --- | --- |
| [Architecture](docs/architecture.md) | Components, provider entrypoints, and repository layout |
| [Setup](docs/setup.md) | Installation, prerequisites, authentication, and credential handling |
| [Model configuration](docs/configuration.md) | Defaults, optional Top-p migration, field order, and manual DSS validation |
| [Deployment](docs/deployment.md) | Packaging and installation |
| [Embeddings](docs/embeddings.md) | Embedding backends, configuration, and document/query hints |
| [Embedding validation history](docs/embedding-validation-history.md) | Knowledge Bank testing evidence and validation history |
| [Gemini chat and tools](docs/gemini.md) | Chat capabilities, tool calling, and response metadata |
| [GPT-OSS](docs/gpt-oss.md) | Dedicated/PSC endpoint chat, configuration, supported contracts, and validation limits |
| [Troubleshooting](docs/troubleshooting.md) | Authentication, token limits, schemas, and tool-call failures |
| [Development](docs/development.md) | Local environment and validation workflow |
| [Dependencies](docs/DEPENDENCIES.md) | Runtime and development dependency information |
| [Known issues](docs/known-issues.md) | Outstanding provider issues and validation follow-ups |
| [PSC timeout investigation](docs/PSC_TIMEOUT.md) | PSC transport implementation and timeout behavior |
| [Version history](docs/changelog.md) | Release notes and version history |

This is a custom integration and is not an official statement of Dataiku product support or Google Cloud model compatibility.
