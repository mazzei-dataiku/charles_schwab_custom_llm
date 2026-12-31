# GPT-OSS configuration — plugin v1.3.1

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
5. Select **Reasoning effort**: **Low** (default), **Medium**, or **High**.
   Their configuration values are `low`, `medium`, and `high`. Existing saved
   configurations without `reasoning_effort` automatically use `low`; other
   values, including explicit null, are rejected.

The same reasoning setting applies to GPT-OSS 20B and 120B. Low is the default
for basic LLM Mesh and compatible Agent text-chat workflows. Higher reasoning
effort may increase latency and consume more of the configured output token
budget. `max_tokens` covers both reasoning and final answer generation, so the
model can use its entire budget before producing any final answer. The existing
defaults of 1024 output tokens and temperature 0.0 are unchanged.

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

### Targeted prefix-cache workaround

The **Bypass prefix cache reuse** checkbox (`bypassPrefixCache`) is enabled by
default, including for existing saved GPT-OSS connections where the setting is
absent. It is available only in the GPT-OSS connection form, alongside reasoning
effort. Administrators can uncheck it and save the connection without changing
code or prompts. An explicit false is preserved; non-Boolean values are rejected.
When disabled, `cache_salt` is omitted entirely and the normal SDK auth session
is used, allowing the serving deployment to manage prefix caching normally.

When enabled, every GPT-OSS generation instance includes `cache_salt`, generated using
`secrets.token_urlsafe(32)`. The dedicated GPT-OSS provider selects this behavior
for both model sizes and any endpoint aliases configured through it; no model-name
matching is added. Gemini, Gemma, and embeddings are unaffected.

A GPT-OSS-only Google Auth session regenerates the salt immediately before each
prediction HTTP attempt, including automatic 401 credential-refresh replays.
Salts are never saved in model configuration or reused across calls. The plugin
does not add inference retries or fall back to an unsalted request on rejection.

This targets the user-reproduced prefix-cache reuse defect on GPT-OSS-120B with
`pytorch-vllm-serve:20251205_0916_RC01`, `g4-standard-96`, two NVIDIA Blackwell
GPUs, and tensor parallelism 2. Direct dedicated-REST testing reported fresh salt:
`stop`/177 completion tokens/valid JSON; reused salt: `length`/4096/null content;
new salt: `stop`/187/valid JSON. These results were supplied by the user and were
not reproduced during implementation. Related upstream evidence is tracked in
[vLLM issue #31422](https://github.com/vllm-project/vllm/issues/31422).

Unique salts prevent cross-request prefix-cache reuse and may increase inference
latency. They do not modify model weights, reasoning capabilities, message roles,
few-shot examples, or prompt content. Disable the setting only after the serving
deployment has been validated against the upstream defect; it can be reconsidered
once affected GCP containers are corrected. Automatic Google Auth retry behavior is tested with the
installed SDK and mocked HTTP; externally configured proxy/HTTP-adapter retries
that replay serialized bytes below that session are not controlled by this
adapter and must be disabled or assessed separately. Existing tool-calling and
structured-output limitations remain unchanged.

Both checkbox values are tested for text chat, multi-turn/few-shot conversations,
completed-response streaming, and automatic auth retries. Gemini and Gemma stay
unsalted even if their configuration contains `bypassPrefixCache: true`; embedding
requests are unaffected. No model-name or alias matching is needed because the
dedicated GPT-OSS provider is the backend boundary. JSON answer text is preserved,
but tools, enforced structured-output modes, and Cobuild-specific integration
remain unsupported. Compatible Agent workflows use the same text-chat path.

The user reports successful live DSS validation and resolution of the reproduced
few-shot/JSON generation failure. This is a targeted workaround, not a universal
serving-container fix or enforced JSON-output capability. For additional deployments,
retest the original [Prompt Studio prompt-engineering tutorial](https://knowledge.dataiku.com/latest/genai/text-processing/tutorial-prompt-engineering.html)
with the same prompts and examples. See the [release evidence and limits](COMPATIBILITY.md#v131-release-validation).

Each request contains one `instances` entry with
`@requestFormat: "chatCompletions"`, ordered `messages`, `max_tokens`,
`temperature`, and `reasoning_effort`. System, user, and assistant content must be
strings. History and whitespace are preserved; message metadata, including
reasoning, is not forwarded.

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
When `finish_reason` is `length` and final content is missing, null, empty, or
whitespace-only, the provider raises a sanitized error explaining that the
generation budget was exhausted before a final answer. It recommends reducing
reasoning effort or increasing **Max output tokens**. Nonempty content with
`length` is still returned with its original usage and termination metadata;
it can be an incomplete answer. Empty or explicit null content remains accepted
for `content_filter`.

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

Reasoning-effort regressions cover the default for older configurations, all
three values for both model sizes, invalid values, actual SDK request
serialization, and successful responses with separate reasoning metadata.
Budget-exhaustion regressions cover absent/null/empty/whitespace final content
in dictionary and list envelopes, including streaming failure before any chunk.
Successful completions and footers retain token counts and finish reasons.

### Reported Prompt Studio and direct Vertex AI evidence

The developer reported a live Dataiku Prompt Studio issue with GPT-OSS 120B
using a few-shot financial news classification prompt. Direct Vertex AI testing
then compared the following behavior at `max_tokens: 4096` and
`temperature: 0.0`:

| Observation | Before adding reasoning effort | With `reasoning_effort: "low"` |
| --- | --- | --- |
| Finish reason | `length` | `stop` |
| Final content | Null; no final answer | Valid JSON classification response |
| Completion tokens | 4096 | 193 |

The reasoning effort used by the earlier request was not explicitly supplied.
These user-reported results motivate the new low default; they were not rerun
during implementation. They do not establish a general latency/quality guarantee,
GPT-OSS 20B behavior, or live compatibility of this updated revision on DSS 14
and DSS 15.

### Troubleshooting generation budget exhaustion

If the new budget-exhaustion error appears, select **Low** reasoning effort
or increase **Max output tokens**, then rerun the prompt. If already using Low,
increase the budget as needed for the prompt. Increasing reasoning effort can
leave fewer tokens for the final answer at the same budget. A nonempty answer
ending with `length` may still be truncated; check JSON validity before using
it downstream. The provider does not validate or enforce structured JSON output.
No raw reasoning or provider response body is included in the error.

User-reported successful live validation is recorded in the release compatibility
report; no live calls were made during release finalization. Before additional
deployments, validate discovery/configuration, ADC/service-account refresh, multi-turn text
chat, usage, length termination, and completed-response streaming on both target
DSS versions and both model endpoints. Existing Gemini/Gemma and embedding
workflows retain their own validation requirements in
[COMPATIBILITY.md](COMPATIBILITY.md).
