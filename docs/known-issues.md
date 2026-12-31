# Provider issues and validation follow-ups

[Project README](../README.md) · [Compatibility and validation](COMPATIBILITY.md)

These provider issues remain open in **1.3.1**; release preparation does not
change their implementation. Successful user-reported live validation and the
487-test local suite do not establish coverage of every scenario below. See
[release evidence](COMPATIBILITY.md#v131-release-validation) for scope. Priorities
guide separately scoped follow-up work.

## Provider correctness and error privacy

| Priority | Area and current source observation | Follow-up validation |
| --- | --- | --- |
| P1 | Gemma 4 assistant tool-call replay: message conversion emits assistant text and tool results, but omits assistant `toolCalls`. | Capture a multi-round tool exchange with parallel and repeated-name calls; check call/result associations in the serving payload. |
| P1 | Gemma 4 non-streaming tools: `MyLLM.process()` extracts an answer and returns text/prompt without exposing returned tool calls; the streaming path does extract them. | Test tool-only and mixed text/tool predictions through both DSS interfaces; establish the required non-streaming response contract. |
| P1 | Legacy Gemma history: `process()` formats only the first message's content and supplies an empty system prompt. | Test system-plus-user and multi-turn requests where the current user message occurs later; agree the supported history contract before changing it. |
| P1 | Error privacy: Gemini HTTP errors include provider response text; Gemma embedding errors include the underlying exception text. Gemini entrypoints log caught exception tracebacks. | Exercise representative failures with synthetic sensitive markers; inspect user-visible errors and logs before claiming those paths are scrubbed. |
| P2 | Gemma 4 sampling: `temperature` and `topp` are validated/stored but not sent by the current base/chat instance builders. Legacy Gemma does send sampling fields. | Assert serving payloads for both variants and verify the actual container's accepted parameter names. |

Relevant source: [Gemma 4 entrypoint](../python-llms/gemma-4/llm.py),
[legacy entrypoint](../python-llms/gemma-legacy/llm.py),
[embedding helpers](../python-lib/vertexai_shared/embeddings.py),
[Gemini helpers](../python-lib/vertexai_shared/gemini.py), and
[Gemini entrypoint](../python-llms/gemini-flash/llm.py).

## Gemini thought handling

The Gemini parser does not preserve the provider's real `thoughtSignature` for
tool replay. When the optional compatibility mode is enabled, request conversion
inserts the existing `skip_thought_signature_validator` sentinel on the first
parallel function call. That behavior is not actual signature roundtripping;
the option defaults to false. Verify the selected model's tool behavior before
relying on this mode, and test any future signature preservation end to end.

The parser also collects nonempty `text` parts without explicitly excluding
parts marked `thought: true`. The current request configuration does not
explicitly request thought summaries. Test synthetic mixed thought/answer parts
and the real supported model contract before enabling thought-summary output.

These are provider-protocol questions; they are separate from the preserved
Gemini tool-result grouping, ordering and validation regressions.

## Configuration and deployment questions

- Gemma descriptors require the chat `endpoint_id` in the shared form, while
  embedding initialization requires `embedding_endpoint_id`. Check genuinely
  embedding-only configuration and capability-aware form behavior in both DSS
  versions; local class tests do not verify UI visibility or persistence.
- Model labels/default IDs, accepted task names and regex-valid locations are
  not a model-availability registry. Confirm access, dimensions, task support,
  region and serving schema for the actual deployment.

Already documented limitations remain in their existing guides:

- [Overflow handling, streaming, timeout and live-runtime limits](COMPATIBILITY.md#retained-limitations).
- [Gemma embedding serving contracts and regional configuration](embeddings.md).
- [Historical ingestion/search evidence and its limits](embedding-validation-history.md).

Do not infer production correctness or decide retry/load policies from a small
successful smoke test. Follow the [live DSS checklist](COMPATIBILITY.md#live-dss-validation-requirements)
and scope each provider correction with tests before implementation.
