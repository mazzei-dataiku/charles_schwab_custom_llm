# Gemini chat, tools, and Cobuild

[Project README](../README.md)

## Top-p configuration

The optional **Top-p** field (`top_p`) maps to `generationConfig.topP` for
completion and completed-response streaming requests. Accept numeric values
from 0 through 1 inclusive; zero is preserved. Blank, null, or absent values omit
the field and preserve provider defaults. The old `top_p_ui` field stays ignored;
re-enter a desired value in the new field to opt in. Saved model configuration
controls generation; request-level sampling overrides remain unsupported.

Top-p controls nucleus sampling and interacts with Temperature. Google's current
documentation says Gemini 3.6 Flash and later ignore custom sampling parameters,
including the preserved `gemini-3.8-flash` default. The REST field mapping does
not establish an effective control on those models. See
[sampling constraints, evidence, default history, and the manual checklist](configuration.md)
before interpreting a sampling test. Authentication, model routing, thought
compatibility, and embeddings retain their existing behavior.

This guide describes implemented behavior and preserves the historical Cobuild
workflow. The [compatibility report](COMPATIBILITY.md) is the current validation
record; historical results do not validate the current revision on live DSS.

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
