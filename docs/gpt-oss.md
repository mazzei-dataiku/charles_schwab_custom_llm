# GPT-OSS configuration — plugin v1.3.1

[Project README](../README.md)

The `python-llms/gpt-oss/` provider supports GPT-OSS 20B and 120B through the
same adapter. The configured Dedicated or Private Service Connect (PSC) Vertex AI
endpoint selects the deployed model. No model size, project, or endpoint identifier
is hardcoded.

## Configure a chat model

1. Use the existing plugin-level GCP project, region, and ADC or service-account
   authentication settings.
2. Select **Vertex AI GPT-OSS (20B / 120B)** for a DSS chat model entry.
3. Select **Endpoint type**: **Dedicated Vertex AI Endpoint** (`DEDICATED`, the
   default) or **Private Service Connect (PSC)** (`PRIVATE_PSC`). The dropdown
   retains its existing internal key, `endpoint_type_ui`, and now controls routing.
   Set `endpoint_id` to the Vertex Endpoint ID hosting GPT-OSS-20B or GPT-OSS-120B.
   For PSC, also configure the existing plugin-level `psc_address` as described below.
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

For Dedicated routing, the provider reads the endpoint's SDK
`dedicated_endpoint_enabled` property and requires it to be true. Credentials
must be able to read endpoint metadata as well as invoke predictions. Endpoints
without dedicated endpoints enabled are rejected with an actionable message
before prediction, preventing the SDK's fallback to the regular prediction API.
Metadata-read failures use the same sanitized setup-error handling as other SDK
failures. No endpoint configuration is changed.

Dedicated routing continues using the shared endpoint client with
`Endpoint.predict(use_dedicated_endpoint=True, timeout=60)` and ignores
`psc_address`. The timeout is a transport setting, not a total deadline
or server cancellation guarantee. Generation settings come from model
configuration, following the existing provider convention; per-request generation
overrides are not implemented.

### PSC configuration and prerequisites

Set the existing plugin-level **Private Service Connect IP** (`psc_address`)
to an IP address or DNS name pointing to the deployed endpoint's PSC forwarding
rule. Do not include a URL scheme, port, or path. There is no GPT-OSS-specific
address field. Keep the plugin's project and regional location settings; endpoint
IDs are resolved by the same shared SDK initialization as Gemma. Credentials
need endpoint metadata-read and prediction permissions. The endpoint must have
PSC enabled, its consumer project must be allowlisted, and the DSS execution
environment must have private network/DNS access to the forwarding rule and
access to Google authentication and endpoint metadata services as required.
See [Google's PSC setup and inference guide](https://docs.cloud.google.com/vertex-ai/docs/predictions/private-service-connect).

GPT-OSS reuses Gemma's `build_endpoint`, `PrivateEndpoint`, and shared timed PSC
REST transport. Predictions go to
`https://{psc_address}/v1/{endpoint.resource_name}:predict`, with the same
`instances` envelope and GPT-OSS chat-completions fields used by Dedicated.
It does not substitute Gemma prompts or drop reasoning effort or cache salts.
The installed SDK's `PrivateEndpoint.predict` lacks a timeout argument, so the
shared authenticated REST helper preserves the 60-second connect/read timeout.
Metadata retrieval and authentication refresh have their own SDK/auth behavior;
this is not a total operation deadline.

GPT-OSS enables TLS certificate and hostname verification on this transport.
The configured address must match the certificate, and the certificate chain
must be trusted. Where required, configure the DSS execution environment's
`REQUESTS_CA_BUNDLE` with an approved CA bundle. An IP address requires a matching
certificate IP identity; a CA bundle alone cannot fix a hostname mismatch.
Existing Gemma TLS behavior is unchanged; GPT-OSS does not inherit its disabled
verification default. Do not disable verification to work around deployment errors.

The GPT-OSS salt-refresh session also applies to PSC when cache bypass is enabled.
With bypass disabled, PSC uses the normal Google Auth session and omits salts.
Neither setup nor prediction failures fall back to Dedicated or retry without
the salt. The deployed container must accept the existing GPT-OSS `:predict`
chat-completions envelope and inference parameters; live serving compatibility
must be checked for each deployment.

### Saved configurations and UI

Configurations with neither endpoint-type key continue to use Dedicated. The
existing `endpoint_type_ui` dropdown takes precedence; `endpoint_type` remains
accepted for configurations created outside the form. Identifiers use Gemma's
`PRIVATE_PSC` and `DEDICATED` values. A previously saved PSC selection from the
visual-only iteration now activates PSC and requires valid PSC configuration.
Existing Dedicated connections need no changes.

The field order remains Endpoint type, Vertex Endpoint ID, Max output tokens,
Temperature, Top-p, Reasoning effort, Bypass prefix cache reuse. **Top-p is optional**
(`top_p`, no default), with numeric values greater than 0 and at most 1. Blank,
null, or absent values omit `instances[0].top_p` on both routes, preserving the
serving default. Explicit values are validated and forwarded with the other
GPT-OSS chat fields. The old `top_p_ui` key remains ignored to avoid activating
persisted visual-only defaults. Re-enter a desired value in the new field to opt in.

Top-p controls nucleus sampling and interacts with Temperature. vLLM uses greedy
sampling at the preserved Temperature default of 0; a positive Temperature and
compatible serving container are needed to assess nucleus-sampling effects.
Saved model settings control generation; request-level sampling overrides remain
unsupported. See [constraints, serving-interface evidence, migration, and the
manual checklist](configuration.md). Other generation defaults and model
identifiers remain unchanged. Live PSC validation remains outstanding.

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
`secrets.token_urlsafe(32)`. The GPT-OSS provider selects this behavior on both routes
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
GPT-OSS provider is the backend boundary. JSON answer text is preserved,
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

- Tools, function calling, tool-result history, embeddings, and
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

### PSC validation status and manual DSS procedure

PSC regression tests exercise real SDK endpoint construction, Google Auth, and
Requests serialization with metadata and HTTP calls mocked. They check routing,
TLS verification/CA bundles, timeouts, authentication refresh with fresh salts,
both cache-bypass values, multi-turn/JSON text requests, legacy Top-p key
inactivity, explicit Top-p forwarding, token/finish metadata, budget exhaustion,
and private errors without public-route fallback. Existing Gemma and Gemini tests remain part of the full
suite. These checks do not establish live DSS discovery, network connectivity,
certificate trust, or deployed GPT-OSS container compatibility.

**Live GPT-OSS PSC deployment validation is outstanding.** No authorized live
PSC endpoint was exercised during this change. Prior Dedicated validation
reports below do not validate the new PSC route.

On an authorized test deployment:

1. Configure plugin-level project, region, authentication, and `psc_address`.
   Confirm private reachability, endpoint allowlisting, IAM, DNS, and certificate trust.
2. Create or update a GPT-OSS LLM connection in DSS.
3. Select **Private Service Connect (PSC)**.
4. Enter the deployed **Vertex Endpoint ID** and save.
5. Test basic chat and completed-response streaming.
6. Test a multi-turn system/user/assistant conversation.
7. Prompt for JSON, parse the returned text, and check validity. Enforced
   structured-output parameters are not implemented by this provider.
8. Attempt tool calling and confirm the existing explicit unsupported-tools
   error. Successful tool execution requires a separately scoped feature change.
9. Test all reasoning efforts and both cache-bypass values; use approved,
   redacted server-side telemetry to verify fresh salts or their absence.
10. Check token usage and finish reasons, including generation-budget exhaustion.
11. Confirm the prediction destination through approved network/serving telemetry
    is the configured PSC route. Test an unreachable address on a test connection
    and confirm failure without Dedicated fallback. Avoid logging tokens or prompts.
12. Retest an existing Dedicated GPT-OSS connection. Repeat for both deployed
    model sizes and the target DSS runtime before claiming full live coverage.

### Troubleshooting PSC

- Missing `psc_address`: configure the existing plugin-level address, not a model name.
- Setup failure: check project/region, endpoint metadata permissions, credentials,
  Endpoint ID, and that the selected endpoint has PSC enabled.
- Unreachable endpoint or timeout: check DSS worker network routes, forwarding
  rule/service attachment, project allowlist, firewall, DNS, and serving health.
- TLS error: check the address/certificate identity and approved CA trust.
- Authorization failure: check prediction IAM and credential refresh access.
- Provider rejection: check that the deployed container accepts the GPT-OSS
  `chatCompletions` envelope, reasoning effort, and cache salt when enabled.
  Inspect approved provider diagnostics without exposing credentials or prompts.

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
