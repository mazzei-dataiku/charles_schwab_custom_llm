# Troubleshooting

[Project README](../README.md)

For configuration, see [setup](setup.md) and [embeddings](embeddings.md).
For timeout/TLS details, see the [PSC investigation](PSC_TIMEOUT.md).

### GPT-OSS prefix-cache reuse failures

For repeated GPT-OSS requests ending with `length` and no final content, keep
**Bypass prefix cache reuse** enabled in the GPT-OSS connection. It defaults to
enabled for existing connections, generates fresh salts on auth retries, and may
increase latency by preventing cross-request prefix-cache reuse. Disable it only
after validating the serving deployment against
[vLLM issue #31422](https://github.com/vllm-project/vllm/issues/31422).
Prompts, reasoning settings, and model weights are unchanged. Gemini, Gemma, and
embeddings are unaffected. See [GPT-OSS configuration](gpt-oss.md) for details and
the separate generation-budget exhaustion guidance.

### Empty Responses or Output Token Limits

A Vertex AI response may complete without returning text or function calls if the model exhausts its output token budget.

Gemini thinking tokens can consume part of this budget.

For workloads involving long prompts or complex tool calling, verify the configured maximum output token limit.

A previous Cobuild test encountered `MAX_TOKENS` with a 1,024-token output limit. Increasing the configured limit to 8,192 was followed by a successful test.

### Unsupported JSON Schema Keywords

An error similar to:

```text
Unsupported JSON schema keyword 'oneOf'
```

indicates that a Dataiku tool declaration contains a schema keyword not accepted by the plugin's current schema conversion logic.

Inspect the schema path reported by the exception.

Verify compatibility with the target Vertex AI API before modifying the normalizer.
The current Gemini normalizer already omits selected validation constraints such
as `maxItems` and translates scalar `const` to `enum`; older instructions to
remove those constraints manually are obsolete.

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

For source-observed replay, non-streaming tool, sampling, history and privacy
limitations, consult [known issues](known-issues.md) before assuming a settings
change resolves the problem. Sanitize provider error bodies and traces before
sharing them; current exception paths are not all verified to redact content.

### Text Embeddings Rejected by DSS

If DSS reports `Text not supported`, first verify the selected model-entry ID,
its `Text embedding` capability, and the saved recipe/Knowledge Bank reference.
Use distinct IDs for chat and embedding entries. An earlier reported test
succeeded after correcting and reselecting that configuration, but the exact
cause was not proven; see the [historical evidence](embedding-validation-history.md#configuration-lesson).
Do not rewrite source data solely on the basis of this message.

Use `0` (the default) or leave optional dimensions empty for native dimensions. Confirm a
regional embedding location and a vector-producing backend separately from chat.
Gemini's optional embedding location override inherits the plugin location when
missing, null, or blank. Set an explicit regional override when the plugin location
is `global`; existing explicit regional overrides are retained.
The plugin code environment and the RAG recipe/retrieval environment are separate;
an internal recipe's Python version does not identify the plugin's interpreter.
