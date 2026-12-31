"""Exercise provider paths with real SDK imports and mocked external I/O only."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import google.auth
import pytest
import requests
from google.api_core import exceptions as google_exceptions
from google.cloud import aiplatform
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials
from vertexai_shared import auth, embeddings, gemini


def load_provider(name):
    path = Path(__file__).resolve().parents[1] / "python-llms" / name / "llm.py"
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def http_boundary(mocker):
    """Keep Requests serialization intact; replace only its final send call."""
    send = mocker.patch.object(requests.Session, "send", autospec=True)

    def respond(payload, status=200):
        response = requests.Response()
        response.status_code = status
        response._content = json.dumps(payload).encode()
        send.return_value = response
        return send

    yield respond
    for call in send.call_args_list:
        assert "cache_salt" not in str(call.args[1].body)


@pytest.mark.parametrize("as_json", [False, True])
def test_service_account_delegates_validated_config_and_scope(mocker, as_json):
    # Deliberately invalid key material; the SDK constructor is the boundary.
    info = {"client_email": "unit-test@example.invalid", "private_key": "fake-test-key"}
    constructor = mocker.patch.object(
        service_account.Credentials, "from_service_account_info", autospec=True
    )
    result = auth.build_credentials(
        {
            "auth_method": "SERVICE_ACCOUNT",
            "service_account_json": json.dumps(info) if as_json else info,
        }
    )
    constructor.assert_called_once_with(
        info, scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    assert result is constructor.return_value


def test_adc_refresh_uses_google_request_transport(mocker):
    credentials = mocker.Mock(valid=False, token=None)
    discovery = mocker.patch.object(
        google.auth, "default", return_value=(credentials, "p")
    )

    def refresh(request):
        from google.auth.transport.requests import Request

        assert isinstance(request, Request)
        credentials.token = "unit-test-token"

    credentials.refresh.side_effect = refresh
    assert gemini.get_bearer_token(credentials=None) == "unit-test-token"
    discovery.assert_called_once_with(
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    credentials.refresh.assert_called_once()


def test_valid_token_needs_no_discovery_or_refresh(mocker):
    credentials = mocker.Mock(valid=True, token="unit-test-token")
    assert gemini.get_bearer_token(credentials=credentials) == "unit-test-token"
    credentials.refresh.assert_not_called()


def test_refresh_without_token_raises(mocker):
    credentials = mocker.Mock(valid=False, token=None)
    with pytest.raises(gemini.GeminiAPIError, match="Failed to obtain access token"):
        gemini.get_bearer_token(credentials=credentials)


def test_gemini_chat_uses_real_request_and_response_conversion(mocker, http_boundary):
    discovery = mocker.patch.object(
        google.auth, "default", return_value=(Credentials("unit-test-token"), "p")
    )
    send = http_boundary(
        {
            "candidates": [
                {"finishReason": "STOP", "content": {"parts": [{"text": "answer"}]}}
            ],
            "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2},
        }
    )
    llm = load_provider("gemini-flash").MyLLM()
    llm.set_config(
        {"bypassPrefixCache": True}, {"project_id": "p", "location": "us-central1"}
    )
    result = llm.process({"messages": [{"role": "user", "content": "hello"}]}, {}, {})
    assert result == {
        "text": "answer",
        "toolCalls": [],
        "promptTokens": 4,
        "completionTokens": 2,
        "finishReason": "stop",
    }
    discovery.assert_called_once()
    send.assert_called_once()
    prepared = send.call_args.args[1]
    assert prepared.url == (
        "https://aiplatform.googleapis.com/v1/projects/p/locations/global/"
        "publishers/google/models/gemini-3.8-flash:generateContent"
    )
    assert prepared.headers["Authorization"] == "Bearer unit-test-token"
    assert json.loads(prepared.body)["contents"] == [
        {"role": "user", "parts": [{"text": "hello"}]}
    ]
    assert send.call_args.kwargs["timeout"] == 60


def test_gemini_tool_stream_and_replay_reach_http_boundary(mocker, http_boundary):
    mocker.patch.object(
        google.auth, "default", return_value=(Credentials("unit-test-token"), "p")
    )
    send = http_boundary(
        {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "lookup",
                                    "args": {"city": "Phoenix"},
                                }
                            },
                        ]
                    },
                }
            ],
            "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1},
        }
    )
    llm = load_provider("gemini-flash").MyLLM()
    llm.set_config({}, {"project_id": "p", "location": "us-central1"})
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    ]
    events = list(
        llm.process_stream(
            {"messages": [{"role": "user", "content": "weather"}]},
            {"tools": tools, "toolChoice": "required"},
            {},
        )
    )
    calls = events[0]["chunk"]["toolCalls"]
    assert calls[0]["function"]["name"] == "lookup"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Phoenix"}
    assert events[-1]["footer"] == {
        "promptTokens": 3,
        "completionTokens": 1,
        "finishReason": "tool_calls",
    }
    payload = json.loads(send.call_args.args[1].body)
    assert payload["tools"][0]["functionDeclarations"][0]["name"] == "lookup"
    assert payload["toolConfig"]["functionCallingConfig"]["mode"] == "ANY"

    send = http_boundary(
        {
            "candidates": [
                {"finishReason": "STOP", "content": {"parts": [{"text": "sunny"}]}}
            ],
        }
    )
    result = list(
        llm.process_stream(
            {
                "messages": [
                    {"role": "assistant", "content": "", "toolCalls": calls},
                    {
                        "role": "tool",
                        "toolOutputs": [{"callId": calls[0]["id"], "output": "sunny"}],
                    },
                ]
            },
            {"tools": tools},
            {},
        )
    )
    assert result[0] == {"chunk": {"text": "sunny"}}
    contents = json.loads(send.call_args.args[1].body)["contents"]
    assert contents[0]["parts"][0]["functionCall"]["name"] == "lookup"
    assert contents[1]["parts"][0]["functionResponse"]["response"]["output"] == "sunny"


@pytest.mark.parametrize(
    "purpose,task", [("query", "RETRIEVAL_QUERY"), ("document", "RETRIEVAL_DOCUMENT")]
)
def test_gemini_embedding_reaches_http_boundary(mocker, http_boundary, purpose, task):
    mocker.patch.object(
        google.auth, "default", return_value=(Credentials("unit-test-token"), "p")
    )
    send = http_boundary(
        {
            "predictions": [
                {
                    "embeddings": {
                        "values": [0.1, 0.2],
                        "statistics": {"token_count": 5},
                    }
                }
            ]
        }
    )
    model = load_provider("gemini-flash").MyEmbeddingModel()
    model.set_config(
        {"embedding_dimensions": 2, "bypassPrefixCache": True},
        {"project_id": "p", "location": "us-central1"},
    )
    assert model.process({"text": "hello", "purpose": purpose}, {}, {}) == {
        "embedding": [0.1, 0.2],
        "promptTokens": 5,
    }
    prepared = send.call_args.args[1]
    assert prepared.url.endswith("/publishers/google/models/text-embedding-005:predict")
    assert prepared.headers["Authorization"] == "Bearer unit-test-token"
    assert json.loads(prepared.body) == {
        "instances": [{"content": "hello", "task_type": task}],
        "parameters": {"autoTruncate": True, "outputDimensionality": 2},
    }


@pytest.mark.parametrize(
    "error,expected",
    [
        (requests.exceptions.Timeout("slow"), TimeoutError),
        (requests.exceptions.ConnectionError("offline"), ConnectionError),
    ],
)
def test_gemini_embedding_translates_real_transport_errors(mocker, error, expected):
    mocker.patch.object(requests.Session, "send", side_effect=error)
    with pytest.raises(expected):
        embeddings.invoke_gemini_embedding(
            project_id="p",
            location="us-central1",
            model_id="text-embedding-005",
            bearer_token="unit-test-token",
            text="hello",
            task_type="RETRIEVAL_QUERY",
        )


@pytest.mark.parametrize("provider", ["gemma-4", "gemma-legacy"])
@pytest.mark.parametrize("endpoint_type", ["PRIVATE_PSC", "DEDICATED"])
def test_gemma_chat_and_embedding_use_sdk_boundary(
    mocker, http_boundary, provider, endpoint_type
):
    init = mocker.patch.object(aiplatform, "init", autospec=True)
    endpoint_class = mocker.patch.object(
        aiplatform,
        "PrivateEndpoint" if endpoint_type == "PRIVATE_PSC" else "Endpoint",
        autospec=True,
    )
    endpoint = endpoint_class.return_value
    endpoint.predict.return_value = SimpleNamespace(predictions=["answer"])
    module = load_provider(provider)
    plugin_config = {
        "project_id": "p",
        "location": "us-central1",
        "psc_address": "10.0.0.1",
    }
    llm = module.MyLLM()
    llm.set_config(
        {
            "endpoint_id": "chat-id",
            "endpoint_type": endpoint_type,
            "bypassPrefixCache": True,
        },
        plugin_config,
    )
    events = list(
        llm.process_stream({"messages": [{"role": "user", "content": "hello"}]}, {}, {})
    )
    assert events[0] == {"chunk": {"text": "answer"}}
    assert "footer" in events[-1]
    endpoint_class.assert_called_once_with(endpoint_name="chat-id")
    init.assert_called_once_with(project="p", location="us-central1")
    chat_kwargs = endpoint.predict.call_args.kwargs
    if endpoint_type == "PRIVATE_PSC":
        assert chat_kwargs["endpoint_override"] == "10.0.0.1"
    else:
        assert chat_kwargs["use_dedicated_endpoint"] is True
    assert chat_kwargs["instances"]
    assert all("cache_salt" not in instance for instance in chat_kwargs["instances"])

    endpoint.predict.reset_mock()
    endpoint.predict.return_value = SimpleNamespace(predictions=[{"embedding": [1, 2]}])
    model = module.MyEmbeddingModel()
    model.set_config(
        {
            "embedding_endpoint_id": "embedding-id",
            "bypassPrefixCache": True,
            "embedding_endpoint_type": endpoint_type,
            "embedding_dimensions": 2,
            "embedding_timeout_seconds": 12,
        },
        plugin_config,
    )
    if endpoint_type == "PRIVATE_PSC":
        # Exercise real auth/Requests serialization for the documented PSC REST
        # route; the SDK predict mock retains its actual, timeout-free signature.
        endpoint.credentials = Credentials("unit-test-token")
        endpoint.resource_name = (
            "projects/p/locations/us-central1/endpoints/embedding-id"
        )
        send = http_boundary({"predictions": [{"embedding": [1, 2]}]})
    assert model.process({"text": "doc", "purpose": "document"}, {}, {}) == {
        "embedding": [1.0, 2.0]
    }
    if endpoint_type == "PRIVATE_PSC":
        endpoint.predict.assert_not_called()
        endpoint.wait.assert_called_once()
        send.assert_called_once()
        prepared = send.call_args.args[1]
        assert prepared.url == (
            "https://10.0.0.1/v1/projects/p/locations/us-central1/endpoints/embedding-id:predict"
        )
        assert prepared.headers["Authorization"] == "Bearer unit-test-token"
        assert json.loads(prepared.body) == {
            "instances": [{"content": "doc", "input_type": "document"}]
        }
        assert send.call_args.kwargs["timeout"] == 12.0
        assert send.call_args.kwargs["verify"] is False
        return
    expected = {
        "instances": [{"content": "doc", "input_type": "document"}],
        "timeout": 12.0,
    }
    expected.update(
        {"endpoint_override": "10.0.0.1"}
        if endpoint_type == "PRIVATE_PSC"
        else {"use_dedicated_endpoint": True}
    )
    endpoint.predict.assert_called_once_with(**expected)


@pytest.mark.parametrize(
    "error,expected",
    [
        (google_exceptions.DeadlineExceeded("slow"), TimeoutError),
        (google_exceptions.ServiceUnavailable("offline"), ConnectionError),
    ],
)
def test_gemma_embedding_translates_real_sdk_errors(mocker, error, expected):
    endpoint = mocker.Mock()
    endpoint.predict.side_effect = error
    with pytest.raises(expected):
        embeddings.invoke_gemma_embedding(
            endpoint=endpoint,
            endpoint_type="DEDICATED",
            psc_address=None,
            text="hello",
            is_document=False,
        )
