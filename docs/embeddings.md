# Embedding configuration and behavior

[Project README](../README.md)

For installation prerequisites, see [setup](setup.md). Current validation
status and remaining DSS checks are in [COMPATIBILITY.md](COMPATIBILITY.md).

The Gemini Flash, Gemma 4, and Gemma legacy connectors expose a `MyEmbeddingModel`
class inheriting Dataiku's `BaseEmbeddingModel`, alongside the chat `MyLLM` class.
Local tests use DSS base-class doubles. The user reports successful live DSS
validation for the release baseline; the exact runtime/provider matrix remains
unspecified. See the [v1.3.1 validation scope](COMPATIBILITY.md#v131-release-validation).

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
- `embedding_location`: Optional regional override. Missing, null, empty, or whitespace-only values inherit the plugin-level location. Existing explicit overrides remain supported because Gemini chat can use `global` while embeddings require a region. Inherited or explicit `global` remains unsupported for this embedding backend.
- `embedding_dimensions`: Defaults to `0` for the model's native dimensions. Missing, null, or blank values have the same meaning and omit `outputDimensionality` from requests. Positive integers request an explicit dimensionality where supported by the selected model; unsupported sizes may be rejected by Vertex AI.
- `embedding_timeout_seconds`: Request timeout, default `60`.
- `embedding_query_task_type`: Query task type, default `RETRIEVAL_QUERY`.
- `embedding_document_task_type`: Document task type, default `RETRIEVAL_DOCUMENT`.

### Gemma Embedding Configuration

- `embedding_endpoint_id`: Vertex endpoint ID for a deployed embedding model; required when invoking embeddings.
- `embedding_endpoint_type`: `PRIVATE_PSC` or `DEDICATED`, separate from the chat endpoint type.
- `embedding_dimensions`: Defaults to `0` for native output without a length check. Missing, null, and blank values behave the same. Positive integers retain the existing expected-length validation; mismatches are rejected. The deployed endpoint contract does not support a verified output-dimension selection parameter, so none is added to Gemma requests.
- `embedding_timeout_seconds`: Request timeout, default `60`.

Embedding requests must provide a non-empty `text` value. Query embeddings use
the query task/input type by default. Document hints are accepted in the query,
settings, or `settings.context`, using `purpose`, `inputType`, `input_type`, or
`type`. The values `document`, `documents`, and `retrieval_document` are matched
without case sensitivity and with surrounding whitespace removed. Any recognized
document hint selects document behavior, including when another source says
`query`. Missing or malformed context is ignored. This preserves existing
top-level behavior while restoring the nested context handling from `v14-patch`.

Negative dimensions, booleans, fractional values, and numeric strings are rejected.
Existing positive integer dimension settings retain their behavior. Gemma endpoint
construction and authentication continue to inherit the plugin-level region;
no duplicate embedding location setting is added to those providers. Actual DSS
form behavior and deployed-model dimension support still require live validation.

For PSC transport behavior, timeout scope, TLS handling, and regression evidence,
see the [PSC timeout investigation](PSC_TIMEOUT.md).

For the earlier reported DSS 15.3 ingestion/search smoke test and its limits,
see [embedding validation history](embedding-validation-history.md). Open
dimension/configuration questions are recorded in [known issues](known-issues.md).
