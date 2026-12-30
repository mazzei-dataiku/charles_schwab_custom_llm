# Dataiku Vertex AI LLM Plugin

A custom Charles Schwab LLM Mesh plugin connecting Dataiku DSS to Google Cloud
Vertex AI through Gemini Flash, Gemma 4, and Gemma legacy providers. It provides
chat, multi-turn conversations, tool/function calling, text embeddings, token
usage reporting, finish-reason handling, and completed-response streaming for
LLM Mesh, Agents, and Cobuild workflows. Capabilities depend on the provider and deployed model.

**Version:** 1.2.0 · **Maintainer:** Stephen Mazzei, Dataiku · **Status:** Active development

## DSS compatibility

One shared implementation is maintained on `v15-patch`, targeting **DSS 14 and
DSS 15**. Actual validation on both DSS runtimes is pending; **customer-runtime
parity is UNVERIFIED**. The code-environment descriptor accepts Python 3.11–3.14;
local validation used Python 3.13.1. See the [compatibility report](docs/COMPATIBILITY.md)
for evidence, limitations, and the live validation checklist.

## Quick setup

1. Prepare a DSS instance with LLM Mesh, plugin permissions, and access to the
   required Vertex AI project, models, endpoints, credentials, and IAM permissions.
2. Install the plugin and build its Python code environment using
   `code-env/python/desc.json` and `code-env/python/spec/requirements.txt`.
3. Configure authentication and an LLM connection, select the model/endpoint,
   and test a basic completion before using advanced workflows.

See [installation and authentication](docs/setup.md) for prerequisites and
[embedding configuration](docs/embeddings.md) for separate embedding settings.

## Basic development workflow

With Python **3.13.1**, run from the repository root:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

Runtime and development requirements are separate; `.venv/` is ignored by Git.
Follow the [development guide](docs/development.md) for interpreter verification,
coverage, Ruff, mypy, SDK/environment checks, and `pip check`. Existing lint/type
findings remain documented; no live Dataiku instance is needed for local tests.

## Documentation

| Guide | Contents |
| --- | --- |
| [Architecture](docs/architecture.md) | Components, provider entrypoints, and repository layout |
| [Setup](docs/setup.md) | Installation, prerequisites, authentication, and credential handling |
| [Deployment](docs/deployment.md) | Reviewed runtime artifacts, packaging, and customer installation checks |
| [Embeddings](docs/embeddings.md) | Backends, regional routing, settings, and document/query hints |
| [Embedding validation history](docs/embedding-validation-history.md) | Earlier reported Knowledge Bank smoke test and reproducible checks |
| [Gemini chat and tools](docs/gemini.md) | Capabilities, Cobuild history, schema handling, and response metadata |
| [Troubleshooting](docs/troubleshooting.md) | Token limits, schemas, authentication, and tool-call failures |
| [Development](docs/development.md) | Local environment and validation workflow |
| [Dependencies](docs/DEPENDENCIES.md) | Dependency rationale, package snapshot, and historical baseline diagnostics |
| [Compatibility](docs/COMPATIBILITY.md) | Shared DSS 14/15 implementation, local results, and remaining live checks |
| [Known issues](docs/known-issues.md) | Outstanding provider behavior and targeted validation follow-ups |
| [PSC timeout investigation](docs/PSC_TIMEOUT.md) | SDK API behavior, transport correction, tests, and TLS/timeout limits |
| [Version history](docs/changelog.md) | Release notes and version evidence |

This is a custom integration, not an official statement of Dataiku product
support or Google Cloud model compatibility. Validate functionality, security,
and operational requirements in the intended environment before production use.
