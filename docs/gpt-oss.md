# GPT-OSS Phase 1

[Project README](../README.md)

The `python-llms/gpt-oss/` provider supports GPT-OSS 20B and 120B through the
same adapter. The configured dedicated public Vertex AI endpoint selects the
deployed model. No model size, project, or endpoint identifier is hardcoded.

## Configure a chat model

1. Use the existing plugin-level GCP project, region, and ADC or service-account
   authentication settings.
2. Select **Vertex AI GPT-OSS (20B / 120B)** for a DSS chat model entry.
3. Set `endpoint_id` to the dedicated public Vertex AI endpoint hosting the model.
4. Set `max_tokens` (default 1024, positive integer) and `temperature` (default
   0.0, finite non-negative number).

During setup, the provider reads the endpoint's SDK
`dedicated_endpoint_enabled` property and requires it to be true. Credentials
must be able to read endpoint metadata as well as invoke predictions. Endpoints
without dedicated endpoints enabled are rejected with an actionable message
before prediction, preventing the SDK's fallback to the regular prediction API.
Metadata-read failures use the same sanitized setup-error handling as other SDK
failures. No endpoint configuration is changed.

The provider always uses the shared endpoint client with
`Endpoint.predict(use_dedicated_endpoint=True, timeout=60)`. Plugin-level
`psc_address` is unused. The timeout is a transport setting, not a total deadline
or server cancellation guarantee. Generation settings come from model
configuration, following the existing provider convention; per-request generation
overrides are not implemented.

## Supported contract

Each request contains one `instances` entry with
`@requestFormat: "chatCompletions"`, ordered `messages`, `max_tokens`, and
`temperature`. System, user, and assistant content must be strings. History and
whitespace are preserved; message metadata, including reasoning, is not forwarded.

`response.predictions` must be a dictionary or a single-element list containing
one dictionary. The adapter reads `choices[0].message.content` only. Separate
`reasoning` and `reasoning_content` fields are never returned or logged by this
provider. Malformed responses are rejected without including the response body.

`usage.prompt_tokens` and `usage.completion_tokens` become `promptTokens` and
`completionTokens`. If usage or an individual count is absent, the corresponding
Dataiku fields are omitted from both `process()` results and streaming footers.
An empty usage object therefore yields no token fields. Explicit integer zero
counts are preserved. Present counts must be non-negative integers; null,
booleans, strings, floating-point values, and negative numbers are rejected.
A present non-object usage value, including null, is also rejected. No counts
are estimated, including missing or separately reported reasoning usage.

Dataiku's [custom LLM connection tutorial](https://developer.dataiku.com/latest/tutorials/plugins/llm-connection/generality/index.html#creating-the-connection)
explicitly marks `promptTokens` and `completionTokens` as optional in a
`CompletionResponse`. Its [agent documentation](https://developer.dataiku.com/latest/concepts-and-examples/agents.html#agent-response-sources-and-artifacts)
also shows a streaming footer without token counts. These published contracts
support omitting unavailable metadata; this is documentation evidence, not live
verification of either target DSS runtime. The existing chunk/footer convention
is retained.

Supported `finish_reason` values are `stop`, `length`, and `content_filter`,
returned as Dataiku `finishReason`. Unknown/missing reasons fail explicitly.
An empty final answer with `stop` is rejected, including reasoning-only output.
Empty string content with `length` or `content_filter` is preserved; explicit
null content is accepted only for `content_filter`.

Streaming waits for the completed prediction, then emits one text chunk and one
footer containing finish reason and any available token counts. It is not
incremental token streaming.

## Deliberate limits

- Tools, function calling, tool-result history, embeddings, PSC, and
  Cobuild-specific features are unsupported. Non-empty tool definitions, tool
  history, and unexpected returned calls fail explicitly. Tool-choice settings
  other than absent/null or `none` are rejected, including `auto`.
- There is no `MyEmbeddingModel` entrypoint or new runtime dependency.
- SDK/authentication setup and prediction failures become fixed diagnostic
  messages, without logging or retaining the original exception context. SDK or
  infrastructure logging outside this adapter remains deployment-owned.
- Final content is accepted as supplied by the verified API contract. The
  adapter does not parse raw model serialization or strip reasoning embedded
  inside `message.content`; deployments must keep reasoning in separate fields.

## Validation

Tests in `tests/test_gpt_oss_llm.py` and
`tests/test_vertexai_shared_gpt_oss.py` exercise the shared SDK boundary with GCP
I/O mocked, response envelopes, metadata, rejection paths, and reasoning/error
privacy. Existing provider unit tests are retained. Additional transport tests
exercise the actual Vertex AI SDK `Endpoint.predict`, its `Prediction` result,
Google Auth session, and Requests serialization, with endpoint metadata retrieval
and external HTTP I/O mocked. They assert dedicated DNS routing, authorization,
request payload, timeout, dictionary response handling, rejection of a real SDK
endpoint reporting dedicated endpoints disabled, and sanitization of an SDK
HTTP error containing a synthetic sensitive marker. Usage regressions cover
absent/partial metadata, valid zeros, and malformed values in completions and
streaming footers. Local tests use the existing minimal DSS base-class doubles;
no live GCP requests are made.

No live compatibility claim is made for DSS 14 or DSS 15. Before deployment,
validate discovery/configuration, ADC/service-account refresh, multi-turn text
chat, usage, length termination, and completed-response streaming on both target
DSS versions and both model endpoints. Existing Gemini/Gemma and embedding
workflows retain their own validation requirements in
[COMPATIBILITY.md](COMPATIBILITY.md).
