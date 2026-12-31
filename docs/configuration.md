# Model configuration, sampling, and validation

[Project README](../README.md) · [Gemini](gemini.md) · [GPT-OSS](gpt-oss.md)

## Optional Top-p and migration

Gemini Flash and GPT-OSS expose one optional **Top-p** field, immediately below
Temperature. The functional field uses `top_p` and has no displayed or runtime
default. Missing, null, empty-string, and whitespace-only values omit the sampling
parameter entirely, preserving the selected model or serving container's default.
Numeric strings are not accepted. Booleans, non-finite numbers, and out-of-range
values produce configuration errors without echoing their contents.

The preceding visual-only field used `top_p_ui` with a displayed default of 0.95.
Persisted defaults cannot be distinguished from deliberate selections. The agreed
migration leaves **all** legacy `top_p_ui` values inactive, including non-default
values. There is no automatic promotion, fallback, or second visible field. Existing
saved connections continue to omit Top-p without reconfiguration. To opt in,
enter a value in the new Top-p field and save; to restore provider defaults, clear
it and save. An explicit new `top_p: 0.95` is forwarded normally. This deliberate
key migration preserves sampling behavior, rather than trying to prevent DSS
from retaining shared settings when changing model types.

Generation settings come from model configuration. These providers have no
request-level sampling-override implementation: `settings.topP`, `settings.top_p`,
query-level values, and similarly named nested options do not override or supply
Top-p. This follows their existing Temperature/token-budget precedence. No new
request parameter aliases or generation overrides are introduced.

Top-p performs nucleus sampling: it limits candidate tokens by cumulative
probability. Temperature affects selection among candidates, so changing both
can interact. Sending a value establishes the request mapping, not proof of the
deployed model's effective sampling behavior.

## Provider mappings and constraints

| Provider | Configuration | Provider request field | Accepted numeric values | Unset behavior |
| --- | --- | --- | --- | --- |
| Gemini Flash | `top_p` | `generationConfig.topP` | `0 <= p <= 1`, including zero | Omit `topP` |
| GPT-OSS Dedicated and PSC | `top_p` | `instances[0].top_p` | `0 < p <= 1` | Omit `top_p` |
| Gemma 4, unchanged | `topp` | Currently omitted by Base/chat builders | Existing validation: `0 < p <= 1` | Store 0.95 |

Google's [Vertex generation reference](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/model-reference/inference)
documents the Gemini field and inclusive range. The installed
`google-cloud-aiplatform==1.165.1` SDK contains `GenerationConfig.top_p` and
serializes it as `topP`, including zero; the offline environment check verifies
that contract. The plugin retains its existing REST transport and dependencies.

**Gemini model limitation:** Google's current
[generation-parameter documentation](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/content-generation-parameters)
says Gemini 3.6 Flash and later ignore custom sampling values, including Top-p
and Temperature. This includes the plugin's preserved `gemini-3.8-flash` model ID.
Forwarding `topP` does not enable effective sampling control on those models.
Use a model with documented sampling support for effect testing; verify model
availability and access separately. The existing Temperature behavior is unchanged.

GPT-OSS targets the existing Google Model Garden vLLM-compatible serving
interface. Google's [vLLM deployment example](https://github.com/GoogleCloudPlatform/vertex-ai-samples/blob/main/notebooks/community/model_garden/model_garden_huggingface_vllm_deployment.ipynb)
uses the same `pytorch-vllm-serve:20251205_0916_RC01` image family recorded in the
GPT-OSS guide and supplies `top_p` in prediction and chat requests.
The [vLLM sampling reference](https://docs.vllm.ai/en/v0.12.0/api/vllm/sampling_params/)
defines the exclusive lower bound and greedy sampling at zero Temperature.
The [vLLM OpenAI protocol implementation](https://docs.vllm.ai/en/v0.12.0/api/vllm/entrypoints/openai/protocol/)
maps chat `top_p` into sampling parameters. The plugin adds it to the existing
`chatCompletions` instance without changing the envelope or route. At GPT-OSS's
preserved Temperature default of 0, vLLM uses greedy sampling; a forwarded Top-p
does not imply that nucleus sampling is active. Use an approved positive
Temperature for sampling-effect validation. Model generation configuration and
container versions may alter defaults; do not assume 0.95 was the historical
provider default or that all custom containers implement these semantics.

Live validation of the actual customer serving container, including its Vertex
adapter, is outstanding. Parameter acceptance alone is insufficient evidence of
sampling effects. An incompatible container must be reported and investigated;
the plugin does not retry while dropping the configured parameter.

Gemma 4's existing sampling omission is recorded in [known issues](known-issues.md).
This iteration adds coverage for its validation/storage and unchanged payloads;
it does not fix or claim effective Gemma Top-p forwarding.

## Default comparison and persistence investigation

| Setting | Gemini Flash schema / runtime fallback | Gemma 4 schema / runtime fallback | GPT-OSS schema / runtime fallback |
| --- | --- | --- | --- |
| Max output tokens | 1024 / 1024 | 128 / 128 | 1024 / 1024 |
| Temperature | 0.2 / 0.2 | 0.2 / 0.2 | 0 / 0 |
| Functional Top-p | Unset / omitted | 0.95 / stored, omitted from payload | Unset / omitted |
| Reasoning effort | N/A | N/A | Low / `low` |
| Bypass prefix cache reuse | N/A | N/A | Enabled / enabled |
| Thought signature compatibility mode | Disabled / false | N/A | N/A |
| Endpoint type | N/A | PSC / `PRIVATE_PSC` | Dedicated / `DEDICATED` |
| Embedding dimensions | 0 / native | 0 / native | N/A |
| Embedding timeout seconds | 60 / 60 | 60 / 60 | N/A |

Source history shows Gemini's 1024-token and 0.2 Temperature defaults from
`a908be9`, with thought-signature compatibility false from its introduction in
`65755ab`. No Gemini 8192-token source default was found in the available history.
Gemma's 128/0.2/0.95 defaults are present in `5f085cb`. GPT-OSS's existing
1024/0/low/enabled values remain unchanged. The earlier UI alignment (`8b108a4`)
added inactive 0.95 fields; the PSC change (`37a6ac5`) did not change these defaults.

The screenshots' Gemini 8192-token and enabled compatibility settings differ
from source defaults. They may be explicit saved settings; screenshots alone
cannot establish their origin. Runtime preserves explicit values rather than
reapplying schema defaults. In particular, `temperature` is shared by all three
providers, while Gemma/GPT-OSS share `max_tokens` and `endpoint_id`. If DSS retains
those keys when switching component types, saved values take precedence. This
explains a possible cause, not verified DSS persistence behavior. No shared keys
were renamed to mask it. Create independent entries and compare exported/saved
configuration before and after switching a separate disposable entry.

## Display names and field order

Gemma's presentation label is now **Vertex AI Gemma 4**. Its `gemma-4` component
directory, classes, internal settings, and model references remain unchanged.
The other labels remain **Vertex AI Gemini Flash** and
**Vertex AI GPT-OSS (20B / 120B)**. Forms retain DSS-native presentation.

| Position | Gemini Flash | Gemma 4 | GPT-OSS |
| --- | --- | --- | --- |
| 1 | Model ID | Model variant | Endpoint type |
| 2 | Location | Endpoint type | Vertex Endpoint ID |
| 3 | Max output tokens | Vertex Endpoint ID | Max output tokens |
| 4 | Temperature | Max output tokens | Temperature |
| 5 | Top-p | Temperature | Top-p |
| 6 | Thought signature compatibility mode | Top-p | Reasoning effort |
| 7 | Embedding location override | Embedding endpoint type | Bypass prefix cache reuse |
| 8 | Embedding model ID | Embedding Vertex Endpoint ID | — |
| 9 | Embedding dimensions | Embedding dimensions | — |
| 10 | Embedding timeout seconds | Embedding timeout seconds | — |
| 11 | Embedding query task type | — | — |
| 12 | Embedding document task type | — | — |

## Manual DSS validation checklist

Automated tests use real SDK/HTTP serialization with external I/O mocked. No
live DSS or Vertex tests were performed for this change. The checks below remain
outstanding, including live PSC routing and certificate validation, and are
release-readiness requirements. Prior Dedicated reports do not validate PSC.

1. Create three independent model connections with the three component types.
2. Compare labels, layout, and defaults with the table. On a disposable entry,
   inspect saved configuration before/after changing types to diagnose retention.
3. Test Gemini with blank Top-p and explicit 0, 0.95, and 1 on a model with
   documented sampling support. Confirm `topP` omission/forwarding with approved
   diagnostics. Do not infer effective control on Gemini 3.6 Flash or later.
4. Confirm Gemma's existing `topp` validation/storage and known payload omission;
   successful Gemma sampling control requires a separately scoped fix.
5. Test GPT-OSS Dedicated with blank and explicit Top-p for 20B and 120B.
6. Repeat on authorized GPT-OSS PSC deployments, using existing plugin-level
   PSC configuration and a trusted matching certificate.
7. Verify GPT-OSS multi-turn system/user/assistant conversations on both routes.
8. Prompt for JSON and parse answer text. Enforced structured output and GPT-OSS
   tool calling remain unsupported.
9. Verify all reasoning efforts and cache bypass enabled/disabled. Check
   fresh salts on retries through approved redacted diagnostics. Validate Top-p
   effects separately with positive Temperature and a controlled repeated-prompt
   comparison; request acceptance or a single differing answer is not proof.
10. Verify token usage, finish reasons, and generation-budget exhaustion errors.
11. Verify completed-response streaming and existing Gemini tool workflows.
12. Exercise older saved entries without reconfiguration, including persisted
    `top_p_ui: 0.95`; confirm no new sampling parameter. Opt in through the new
    field, save/reload, then clear/save and confirm omission.
13. Confirm PSC prediction destinations and certificate verification. Test a
    failed route without public fallback, then retest existing Dedicated entries.
    Follow the [PSC procedure](gpt-oss.md#psc-validation-status-and-manual-dss-procedure)
    and retain sanitized deployment evidence before release.
