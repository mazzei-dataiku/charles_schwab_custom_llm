"""Timed PSC predictions use real Google Auth/Requests with external I/O mocked."""

import json
from types import SimpleNamespace

import pytest
import requests
from google.api_core import exceptions as google_exceptions
from google.auth import credentials as auth_credentials
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import AuthorizedSession
from google.cloud.aiplatform.models import Prediction
from google.oauth2.credentials import Credentials
from vertexai_shared import client, embeddings


@pytest.fixture
def endpoint(mocker):
    return SimpleNamespace(
        credentials=Credentials("unit-test-token"),
        resource_name="projects/test-project/locations/us-central1/endpoints/123",
        wait=mocker.Mock(),
        predict=mocker.Mock(),
    )


@pytest.fixture
def transport(mocker, monkeypatch):
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    monkeypatch.delenv("CURL_CA_BUNDLE", raising=False)
    send = mocker.patch.object(requests.Session, "send", autospec=True)
    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps(
        {
            "predictions": [{"embedding": [0.5, 1]}],
            "deployedModelId": "deployment-id",
            "metadata": {"test": True},
            "model": "projects/test-project/locations/us-central1/models/456",
            "modelVersionId": "7",
        }
    ).encode()
    send.return_value = response

    def send_response(session, prepared, **kwargs):
        # A real HTTPAdapter attaches the originating PreparedRequest. Preserve
        # that contract so Google's HTTP error mapping sees a complete response.
        response.request = prepared
        return response

    send.side_effect = send_response
    return send


def invoke(endpoint, **overrides):
    kwargs = {
        "endpoint": endpoint,
        "endpoint_type": "PRIVATE_PSC",
        "psc_address": "10.0.0.1",
        "text": "document text",
        "is_document": True,
        "expected_dimensions": 2,
        "timeout_seconds": 12.5,
    }
    kwargs.update(overrides)
    return embeddings.invoke_gemma_embedding(**kwargs)


@pytest.mark.parametrize("address", ["10.0.0.1", "psc.example.internal"])
@pytest.mark.parametrize("document", [False, True])
def test_psc_embedding_success_preserves_route_auth_payload_and_timeout(
    endpoint, transport, address, document
):
    assert invoke(endpoint, psc_address=address, is_document=document) == (
        [0.5, 1.0],
        {},
    )
    endpoint.wait.assert_called_once()
    endpoint.predict.assert_not_called()
    transport.assert_called_once()
    session, prepared = transport.call_args.args
    assert isinstance(session, AuthorizedSession)
    assert prepared.method == "POST"
    assert prepared.url == f"https://{address}/v1/{endpoint.resource_name}:predict"
    assert prepared.headers["Authorization"] == "Bearer unit-test-token"
    assert prepared.headers["Content-Type"] == "application/json"
    assert json.loads(prepared.body) == {
        "instances": [
            {
                "content": "document text",
                "input_type": "document" if document else "query",
            }
        ]
    }
    assert transport.call_args.kwargs["timeout"] == 12.5
    # Match the pre-existing PrivateEndpoint PSC transport; no global TLS changes.
    assert transport.call_args.kwargs["verify"] is False


def test_timed_psc_preserves_prediction_object_metadata(endpoint, transport, mocker):
    close = mocker.spy(AuthorizedSession, "close")
    result = client.predict(
        endpoint=endpoint,
        endpoint_type="PRIVATE_PSC",
        instances=[{"content": "x"}],
        psc_address="10.0.0.1",
        timeout=10,
    )
    assert isinstance(result, Prediction)
    assert result.predictions == [{"embedding": [0.5, 1]}]
    assert result.deployed_model_id == "deployment-id"
    assert result.metadata == {"test": True}
    assert (
        result.model_resource_name
        == "projects/test-project/locations/us-central1/models/456"
    )
    assert result.model_version_id == "7"
    close.assert_called_once()


def test_psc_honors_configured_ca_bundle(endpoint, transport, monkeypatch):
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/unit-test/certificates/psc-ca.pem")
    assert invoke(endpoint) == ([0.5, 1.0], {})
    assert transport.call_args.kwargs["verify"] == "/unit-test/certificates/psc-ca.pem"
    assert requests.Session().verify is True


def test_psc_default_embedding_timeout_reaches_transport(endpoint, transport):
    kwargs = {
        "endpoint": endpoint,
        "endpoint_type": "PRIVATE_PSC",
        "psc_address": "10.0.0.1",
        "text": "x",
        "is_document": False,
    }
    embeddings.invoke_gemma_embedding(**kwargs)
    assert transport.call_args.kwargs["timeout"] == 60


@pytest.mark.parametrize(
    "error",
    [
        requests.exceptions.ConnectTimeout("connect stalled"),
        requests.exceptions.ReadTimeout("read stalled"),
        requests.exceptions.Timeout("stalled"),
    ],
)
def test_psc_transport_timeouts_are_translated_and_session_closed(
    endpoint, transport, mocker, error
):
    transport.side_effect = error
    close = mocker.spy(AuthorizedSession, "close")
    with pytest.raises(
        TimeoutError, match="Vertex Gemma embedding request timed out"
    ) as failure:
        invoke(endpoint)
    assert failure.value.__cause__ is error
    assert transport.call_args.kwargs["timeout"] == 12.5
    close.assert_called_once()


@pytest.mark.parametrize(
    "error",
    [
        requests.exceptions.ConnectionError("connection failed"),
        requests.exceptions.SSLError("TLS failed"),
    ],
)
def test_psc_transport_errors_are_translated(endpoint, transport, error):
    transport.side_effect = error
    with pytest.raises(
        ConnectionError, match="Vertex Gemma embedding request failed"
    ) as failure:
        invoke(endpoint)
    assert failure.value.__cause__ is error


@pytest.mark.parametrize(
    "status,exception",
    [
        (400, google_exceptions.BadRequest),
        (403, google_exceptions.Forbidden),
        (429, google_exceptions.TooManyRequests),
        (500, google_exceptions.InternalServerError),
        (503, google_exceptions.ServiceUnavailable),
    ],
)
def test_psc_http_failures_use_google_exceptions(
    endpoint, transport, status, exception
):
    transport.return_value.status_code = status
    transport.return_value._content = b'{"error": {"message": "prediction rejected"}}'
    with pytest.raises(
        ConnectionError, match="Vertex Gemma embedding request failed"
    ) as failure:
        invoke(endpoint)
    assert isinstance(failure.value.__cause__, exception)
    assert transport.call_count == 1


def test_psc_refresh_failure_is_not_replaced_with_prediction_success(
    endpoint, transport, mocker
):
    error = RefreshError("unit-test refresh rejected")
    mocker.patch.object(endpoint.credentials, "before_request", side_effect=error)
    with pytest.raises(RefreshError) as failure:
        invoke(endpoint)
    assert failure.value is error
    transport.assert_not_called()


def test_psc_unauthorized_refresh_keeps_timeout_and_uses_new_token(
    endpoint, transport, mocker
):
    success = transport.return_value

    def respond(session, prepared, **kwargs):
        if transport.call_count == 1:
            response = requests.Response()
            response.status_code = 401
            response._content = b'{"error": {"message": "expired token"}}'
            response.request = prepared
            return response
        success.request = prepared
        return success

    transport.side_effect = respond

    def refresh(request):
        endpoint.credentials.token = "unit-test-refreshed-token"

    refresh_mock = mocker.patch.object(
        endpoint.credentials, "refresh", side_effect=refresh
    )
    assert invoke(endpoint) == ([0.5, 1.0], {})
    refresh_mock.assert_called_once()
    assert transport.call_count == 2
    assert [
        call.args[1].headers["Authorization"] for call in transport.call_args_list
    ] == ["Bearer unit-test-token", "Bearer unit-test-refreshed-token"]
    assert all(call.kwargs["timeout"] == 12.5 for call in transport.call_args_list)


def test_psc_scopes_credentials_without_mutating_sdk_state(endpoint, transport, mocker):
    scoped = mocker.Mock(spec=auth_credentials.Scoped)
    scoped.requires_scopes = True
    scoped.with_scopes.return_value = endpoint.credentials
    endpoint.credentials = scoped
    assert invoke(endpoint) == ([0.5, 1.0], {})
    scoped.with_scopes.assert_called_once_with(
        ["https://www.googleapis.com/auth/cloud-platform"], default_scopes=None
    )
    assert endpoint.credentials is scoped


@pytest.mark.parametrize(
    "address",
    [
        None,
        "",
        "https://psc.example",
        "psc.example/path",
        "user@psc.example",
        "psc.example:443",
        "psc.example\n",
    ],
)
def test_invalid_psc_override_fails_before_auth_or_network(
    endpoint, transport, address
):
    with pytest.raises(ValueError, match="PSC endpoint IP address or DNS name"):
        invoke(endpoint, psc_address=address)
    transport.assert_not_called()
    endpoint.wait.assert_not_called()


@pytest.mark.parametrize(
    "body,match",
    [
        ({}, "did not contain predictions"),
        ({"predictions": [{"embedding": [1]}]}, "expected 2"),
        ({"predictions": [{"embedding": [True, 2]}]}, "finite number"),
    ],
)
def test_psc_response_validation_stays_enabled(endpoint, transport, body, match):
    transport.return_value._content = json.dumps(body).encode()
    with pytest.raises(ValueError, match=match):
        invoke(endpoint)


def test_psc_invalid_json_is_a_request_failure(endpoint, transport):
    transport.return_value._content = b"not JSON"
    with pytest.raises(
        ConnectionError, match="Vertex Gemma embedding request failed"
    ) as failure:
        invoke(endpoint)
    assert isinstance(failure.value.__cause__, requests.exceptions.JSONDecodeError)


def test_psc_without_explicit_timeout_keeps_sdk_prediction(endpoint, transport):
    expected = endpoint.predict.return_value
    assert (
        client.predict(
            endpoint=endpoint,
            endpoint_type="PRIVATE_PSC",
            instances=[{"prompt": "x"}],
            psc_address="10.0.0.1",
        )
        is expected
    )
    endpoint.predict.assert_called_once_with(
        instances=[{"prompt": "x"}], endpoint_override="10.0.0.1"
    )
    transport.assert_not_called()


def test_dedicated_prediction_keeps_sdk_timeout(endpoint, transport):
    expected = endpoint.predict.return_value
    assert (
        client.predict(
            endpoint=endpoint,
            endpoint_type="DEDICATED",
            instances=[{"content": "x"}],
            timeout=12.5,
        )
        is expected
    )
    endpoint.predict.assert_called_once_with(
        instances=[{"content": "x"}], timeout=12.5, use_dedicated_endpoint=True
    )
    transport.assert_not_called()
