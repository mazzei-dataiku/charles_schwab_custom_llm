# Gemma PSC embedding timeout correction

[Project README](../README.md) · [Embedding configuration](embeddings.md)

This is the historical 190-test PSC correction record. The correction is retained
in the shared DSS 14/15 implementation; current results and live validation
requirements are in [COMPATIBILITY.md](COMPATIBILITY.md).

Reviewed and tested on 2026-12-29 with local CPython **3.13.1** and
`google-cloud-aiplatform==1.165.1`. **Customer-runtime parity: UNVERIFIED.**

## Cause and SDK evidence

Both Gemma providers pass `embedding_timeout_seconds` (default 60) into
`vertexai_shared.embeddings.invoke_gemma_embedding`, then
`vertexai_shared.client.predict`. The wrapper previously forwarded that value as
`timeout` to every endpoint's `predict` method. The exact installed signatures are:

```python
PrivateEndpoint.predict(self, instances, parameters=None, endpoint_override=None)
Endpoint.predict(self, instances, parameters=None, timeout=None,
                 use_raw_predict=False, *, use_dedicated_endpoint=False)
```

The failure was an incorrect invocation in the plugin's shared provider adapter,
exposed by an SDK API difference. It was not a dependency resolver conflict or a
problem with the embedding vector contract. Passing a keyword accepted by the
public/dedicated endpoint method does not make it valid for the private method.

The installed implementation was inspected directly in
`.venv/lib/python3.13/site-packages/google/cloud/aiplatform/models.py`:

- `PrivateEndpoint.predict` posts to
  `https://{psc_address}/v1/{endpoint.resource_name}:predict` through Google Auth's
  `AuthorizedSession`, without passing a timeout. Google Auth's installed default
  is 120 seconds per request, independent of the plugin's configured value.
- `PrivateEndpoint.raw_predict` also lacks a timeout parameter.
- `PrivateEndpoint.invoke` accepts a timeout, but posts through the different
  `/invoke/{container_path}` API and requires that serving contract. It is not a
  transparent replacement for `:predict`.
- The inherited `predict_async` accepts a timeout but does not accept
  `endpoint_override`; it chooses dedicated DNS or a GAPIC client rather than
  preserving this PSC override route.
- Endpoint `inference_timeout` is a server-side setting applied at endpoint
  creation/configuration. It cannot replace an individual client's connect/read
  timeout, and changing customer endpoints is outside this correction.

Authoritative references:

- [Google PrivateEndpoint reference](https://docs.cloud.google.com/python/docs/reference/aiplatform/latest/google.cloud.aiplatform.PrivateEndpoint)
- [SDK source at v1.165.1](https://github.com/googleapis/python-aiplatform/blob/v1.165.1/google/cloud/aiplatform/models.py)
- [Google's PSC inference guide, including direct REST prediction](https://docs.cloud.google.com/vertex-ai/docs/predictions/private-service-connect)
- [Google Auth AuthorizedSession timeout API](https://google-auth.readthedocs.io/en/latest/reference/google.auth.transport.requests.html)
- [Requests timeout semantics](https://requests.readthedocs.io/en/latest/user/quickstart/#timeouts)

The local installed source/signatures are the evidence for version 1.165.1;
Google's `latest` documentation may describe a different SDK release.

## Alternatives considered before implementation

1. Remove the timeout keyword and use `PrivateEndpoint.predict`. This would allow
   prediction but silently substitute Google Auth's default for the configured
   embedding timeout. Rejected because it loses the requested behavior.
2. Patch the SDK's private session, subclass internal implementation details, or
   temporarily override a shared session method. Rejected because this couples
   the plugin to private state and risks concurrent calls affecting one another.
3. Use `invoke`, the inherited async method, or change server endpoint settings.
   These change routing, serving contracts, or customer resources and do not
   preserve the existing prediction call.
4. Use Google's documented PSC REST `:predict` route with Google Auth's public
   `AuthorizedSession` and its supported per-request `timeout` argument. Chosen
   because it preserves routing/payload/authentication while enforcing the
   configured transport timeout without private SDK hooks or a new dependency.

## Implementation

Only two production modules changed:

- `client.py`: when the endpoint type is `PRIVATE_PSC` **and a timeout is
  explicitly supplied**, a small helper posts the unchanged `instances` payload
  to the same PSC `:predict` URL through `AuthorizedSession`. It uses the endpoint's
  existing credentials and public `with_scopes_if_required` helper, waits for SDK
  endpoint readiness, and returns an SDK `Prediction` including existing metadata
  fields. The session is closed on success and failure.
- `embeddings.py`: Requests timeout exceptions are translated to the existing
  `TimeoutError` contract; Requests connection/transport failures and Google HTTP
  API exceptions become `ConnectionError`, preserving their original cause.
  HTTP errors use Google's public `from_http_response` mapping. Credential refresh
  failures propagate rather than becoming a successful or empty embedding.

PSC prediction calls with no explicit timeout continue using
`PrivateEndpoint.predict`. Dedicated calls still use
`Endpoint.predict(use_dedicated_endpoint=True, timeout=...)`. Gemini, Gemma chat
entrypoints, model settings, and embedding payload/vector validation were not
changed. No source under `python-llms/` changed. Dependency versions, security
floors, and the Python 3.11–3.14 Dataiku descriptor remain unchanged.

The previous provider regression now checks the **actual serialized PSC REST
request**, authorization header, vector result, timeout and TLS setting instead
of expecting a keyword unsupported by the SDK. It still enforces the real SDK
signature for the chat path and dedicated prediction. The offline environment
check now verifies both the timeout-free private SDK call and the timed
`AuthorizedSession.request` API actually used by the implementation.

## Timeout and TLS limits

The configured value is passed explicitly as Requests' `timeout`, so it bounds
connect and socket-read waits, including the underlying auth request when Google
Auth forwards it. It is **not** a strict total wall-clock deadline: readiness,
DNS/transport behavior, credential work, auth retries, and a server that continues
sending bytes can extend total elapsed time. It does not cancel server-side model
execution. Google's `max_allowed_time` option also cannot guarantee immediate
interruption, so this change does not claim that stronger deadline behavior.

The helper preserves the SDK's existing PSC session default `verify=False` for
IP/self-signed-certificate compatibility. This does not authenticate the server's
certificate by default. It changes only the newly created request session, never
global Requests settings or the SDK's private session. Requests'
`REQUESTS_CA_BUNDLE`/`CURL_CA_BUNDLE` environment overrides remain honored, as with
the original SDK path. A regression explicitly verifies a configured CA bundle.
Warnings are not globally disabled. Customer certificate trust and routing need
live validation; this task does not introduce a new certificate configuration UI.

## Regression tests and local results

`tests/test_psc_embeddings.py` adds **33 tests** (including parameterized cases):

- successful query/document embeddings over IP and DNS overrides;
- configured and default timeout forwarding to the actual Requests send boundary;
- original SDK `Prediction` metadata and session cleanup;
- connection/read timeouts translated to `TimeoutError`, retaining causes;
- connection/TLS errors and HTTP 400/403/429/500/503 translated to `ConnectionError`;
- a 401 credential refresh, with updated authorization and timeout on both attempts;
- credential-refresh failure propagation and non-mutating credential scoping;
- CA-bundle overrides, invalid host rejection, invalid JSON, and response vector
  validation;
- unchanged untimed PSC and timed dedicated SDK routing.

The existing two Gemma provider failures now execute the corrected transport and
pass. No test was skipped, marked as expected failure, or changed to accept a
failed prediction. Tests use installed Google Auth, Requests, Google exceptions,
and the SDK `Prediction` class. External HTTP I/O is mocked; the normal test
network/credential-discovery guards remain enabled.

| Check | Result |
| --- | --- |
| Relevant embedding/provider/client tests | **100 passed** |
| Complete pytest suite | **190 passed, 0 failed**, no skips/xfails |
| SDK imports and actual API contracts | Pass |
| `pip check` | No broken requirements found |
| Ruff on changed Python files | One **pre-existing** `TRY004` finding in `embeddings.py:111`; all other changed files pass |
| Mypy on affected production code and environment check | Two **pre-existing** errors at `embeddings.py:121` and `embeddings.py:145`; `client.py` and the environment check pass |
| Production coverage | **85.12% statements**, **70.86% branches**, **80.38% combined** |

The existing Ruff recommendation changes a malformed-response exception type;
the mypy findings concern optional response statistics and inferred nested
collection assignment. They are outside timeout handling and were left visible
rather than changing unrelated parsing behavior or adding suppressions.

Reproduce from the repository root using the existing ignored `.venv/`:

```bash
.venv/bin/python -m pytest tests/test_psc_embeddings.py tests/test_provider_boundaries.py tests/test_embeddings.py tests/test_vertexai_shared_client.py -q
.venv/bin/python -m pytest --cov --cov-report=term-missing --cov-report=json -q
.venv/bin/python -m ruff check python-lib/vertexai_shared/client.py python-lib/vertexai_shared/embeddings.py scripts/check_environment.py tests/test_provider_boundaries.py tests/test_psc_embeddings.py
.venv/bin/python -m mypy python-lib/vertexai_shared/client.py python-lib/vertexai_shared/embeddings.py scripts/check_environment.py
.venv/bin/python scripts/check_environment.py
.venv/bin/python -m pip check
```

Run commands independently: affected-file Ruff/mypy checks return nonzero for the
existing findings listed above. No installed packages were changed for this fix.

Live PSC connectivity, endpoint allowlisting/IAM, certificate trust, actual serving
responses, and Dataiku embedding/Knowledge Bank execution remain unverified.
Python minors other than local 3.13.1 have not been executed. Nothing was
committed, pushed, or deployed.
