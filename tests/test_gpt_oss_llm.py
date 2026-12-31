import copy
import importlib.util
import json
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY

import pytest
import requests
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import AuthorizedSession
from google.cloud import aiplatform
from google.cloud.aiplatform.models import Prediction
from google.cloud.aiplatform_v1.types import Endpoint as EndpointResource
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials
from vertexai_shared import gpt_oss

ROOT = Path(__file__).resolve().parents[1]
QUERY = {"messages": [{"role": "user", "content": "Example question"}]}


@pytest.fixture
def provider(mocker):
    spec = importlib.util.spec_from_file_location(
        "gpt_oss_llm", ROOT / "python-llms/gpt-oss/llm.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    init = mocker.patch.object(aiplatform, "init", autospec=True)
    sdk_endpoint_class = aiplatform.Endpoint
    endpoint_class = mocker.patch.object(aiplatform, "Endpoint", autospec=True)
    endpoint_class.return_value.dedicated_endpoint_enabled = True
    endpoint_class.return_value.credentials = Credentials("unit-test-token")
    sdk_private_class = aiplatform.PrivateEndpoint
    private = mocker.patch.object(aiplatform, "PrivateEndpoint", autospec=True)
    endpoint_class.return_value.predict.return_value = SimpleNamespace(
        predictions={
            "choices": [
                {
                    "message": {
                        "content": "Answer",
                        "reasoning": "PRIVATE_MARKER",
                        "reasoning_content": "PRIVATE_MARKER",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 8, "completion_tokens": 5},
        }
    )
    return SimpleNamespace(
        module=module,
        llm=module.MyLLM(),
        init=init,
        endpoint_class=endpoint_class,
        sdk_endpoint_class=sdk_endpoint_class,
        sdk_private_class=sdk_private_class,
        endpoint=endpoint_class.return_value,
        private=private,
    )


def configure(provider, **settings):
    provider.llm.set_config(
        {"endpoint_id": "test-endpoint", **settings},
        {"project_id": "test-project", "location": "us-central1"},
    )


@pytest.mark.parametrize("endpoint_id", ["test-20b", "test-120b"])
@pytest.mark.parametrize("auth_method", ["ADC", "SERVICE_ACCOUNT"])
def test_setup_reuses_auth_and_dedicated_sdk_for_both_sizes(
    provider, mocker, endpoint_id, auth_method
):
    constructor = mocker.patch.object(
        service_account.Credentials, "from_service_account_info", autospec=True
    )
    info = {"client_email": "test@example.invalid", "private_key": "fake-test-key"}
    plugin_config = {
        "project_id": "test-project",
        "location": "us-central1",
        "auth_method": auth_method,
        "service_account_json": json.dumps(info),
        "psc_address": "10.0.0.1",
    }
    original = copy.deepcopy(plugin_config)
    provider.llm.set_config({"endpoint_id": endpoint_id}, plugin_config)
    if auth_method == "ADC":
        constructor.assert_not_called()
        provider.init.assert_called_once_with(
            project="test-project", location="us-central1"
        )
    else:
        constructor.assert_called_once_with(
            info, scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        provider.init.assert_called_once_with(
            project="test-project",
            location="us-central1",
            credentials=constructor.return_value,
        )
    provider.endpoint_class.assert_called_once_with(endpoint_name=endpoint_id)
    provider.private.assert_not_called()
    assert plugin_config == original
    assert provider.llm._config["reasoning_effort"] == "low"
    assert not hasattr(provider.module, "MyEmbeddingModel")


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
def test_completion_and_stream_use_shared_transport_wrapper(
    provider, wrapped, streaming, caplog
):
    configure(provider, max_tokens=256, temperature=0.4)
    if wrapped:
        provider.endpoint.predict.return_value.predictions = [
            provider.endpoint.predict.return_value.predictions
        ]
    if streaming:
        result = list(provider.llm.process_stream(QUERY, {}, {}))
        assert result == [
            {"chunk": {"text": "Answer"}},
            {
                "footer": {
                    "promptTokens": 8,
                    "completionTokens": 5,
                    "finishReason": "stop",
                }
            },
        ]
    else:
        result = provider.llm.process(QUERY, {}, {})
        assert result == {
            "text": "Answer",
            "promptTokens": 8,
            "completionTokens": 5,
            "finishReason": "stop",
        }
    provider.endpoint.predict.assert_called_once_with(
        instances=[
            {
                "@requestFormat": "chatCompletions",
                "messages": QUERY["messages"],
                "max_tokens": 256,
                "temperature": 0.4,
                "reasoning_effort": "low",
                "cache_salt": ANY,
            }
        ],
        use_dedicated_endpoint=True,
        timeout=60,
    )
    assert "PRIVATE_MARKER" not in repr(result) + caplog.text


def test_descriptor_defaults_match_sent_generation_settings(provider):
    descriptor = json.loads((ROOT / "python-llms/gpt-oss/llm.json").read_text())
    fields = {p["name"]: p for p in descriptor["params"]}
    assert set(fields) == {
        "endpoint_type_ui",
        "endpoint_id",
        "max_tokens",
        "temperature",
        "top_p",
        "reasoning_effort",
        "bypassPrefixCache",
    }
    assert fields["endpoint_id"]["mandatory"] is True
    assert fields["bypassPrefixCache"]["defaultValue"] is True
    assert fields["bypassPrefixCache"]["type"] == "BOOLEAN"
    assert fields["bypassPrefixCache"]["mandatory"] is False
    configure(provider, max_tokens=None, temperature=None)
    provider.llm.process(QUERY, None, {})
    instance = provider.endpoint.predict.call_args.kwargs["instances"][0]
    assert instance["max_tokens"] == fields["max_tokens"]["defaultValue"] == 1024
    assert instance["temperature"] == fields["temperature"]["defaultValue"] == 0.0
    assert (
        instance["reasoning_effort"]
        == fields["reasoning_effort"]["defaultValue"]
        == "low"
    )
    assert fields["reasoning_effort"]["type"] == "SELECT"
    assert fields["reasoning_effort"]["selectChoices"] == [
        {"value": "low", "label": "Low"},
        {"value": "medium", "label": "Medium"},
        {"value": "high", "label": "High"},
    ]


@pytest.mark.parametrize("top_p_ui", [0.95, 0.1, 1.0])
@pytest.mark.parametrize("streaming", [False, True])
def test_legacy_top_p_ui_preserves_saved_config_requests_and_dedicated_routing(
    provider, mocker, top_p_ui, streaming
):
    mocker.patch.object(gpt_oss.secrets, "token_urlsafe", return_value="fixed-test-salt")

    def run(**ui_settings):
        provider.init.reset_mock()
        provider.endpoint_class.reset_mock()
        provider.endpoint.predict.reset_mock()
        configure(
            provider,
            max_tokens=256,
            temperature=0.4,
            reasoning_effort="high",
            bypassPrefixCache=True,
            **ui_settings,
        )
        result = (
            list(provider.llm.process_stream(QUERY, {}, {}))
            if streaming
            else provider.llm.process(QUERY, {}, {})
        )
        provider.private.assert_not_called()
        return (
            result,
            provider.init.call_args_list,
            provider.endpoint_class.call_args_list,
            provider.endpoint.predict.call_args_list,
        )

    saved_config_result = run()
    assert (
        run(endpoint_type_ui="DEDICATED", top_p_ui=top_p_ui) == saved_config_result
    )


def test_dropdown_selection_takes_precedence_over_legacy_endpoint_type(provider):
    configure(provider, endpoint_type="PRIVATE_PSC", endpoint_type_ui="DEDICATED")
    provider.endpoint_class.assert_called_once_with(endpoint_name="test-endpoint")
    provider.private.assert_not_called()


@pytest.mark.parametrize(
    "key,value",
    [
        ("max_tokens", True),
        ("max_tokens", 0),
        ("max_tokens", -1),
        ("max_tokens", 1.5),
        ("max_tokens", "1024"),
        ("temperature", True),
        ("temperature", -0.1),
        ("temperature", "0.2"),
        ("temperature", float("nan")),
        ("temperature", float("inf")),
        ("endpoint_id", ""),
        ("endpoint_id", None),
        ("endpoint_id", "  "),
        ("endpoint_type", "INVALID"),
        ("reasoning_effort", None),
        ("reasoning_effort", ""),
        ("reasoning_effort", "LOW"),
        ("reasoning_effort", " low "),
        ("reasoning_effort", "minimal"),
        ("reasoning_effort", True),
        ("reasoning_effort", 1),
        ("reasoning_effort", []),
        ("reasoning_effort", {}),
    ],
)
def test_invalid_config_fails_before_sdk_setup(provider, key, value):
    with pytest.raises(TypeError):
        configure(provider, **{key: value})
    provider.init.assert_not_called()
    provider.endpoint_class.assert_not_called()


@pytest.mark.parametrize(
    "plugin_config",
    [None, {}, {"project_id": "p"}, {"project_id": "p", "location": " "}],
)
def test_missing_plugin_settings_rejected(provider, plugin_config):
    with pytest.raises(TypeError):
        provider.llm.set_config({"endpoint_id": "test-endpoint"}, plugin_config)
    provider.init.assert_not_called()


@pytest.mark.parametrize(
    "settings",
    [
        {"tools": [{"type": "function", "function": {"name": "private-tool"}}]},
        {"tools": {}},
        {"functions": [{"name": "private-tool"}]},
        {"toolChoice": "required"},
        {"toolChoice": "auto"},
        {"toolChoice": {"type": "tool_name", "name": "private-tool"}},
        {"tool_choice": "required"},
        {"function_call": {"name": "private-tool"}},
    ],
)
@pytest.mark.parametrize("streaming", [False, True])
def test_requested_tools_fail_before_prediction(provider, settings, streaming):
    configure(provider)
    with pytest.raises(TypeError, match="does not support tool"):
        if streaming:
            list(provider.llm.process_stream(QUERY, settings, {}))
        else:
            provider.llm.process(QUERY, settings, {})
    provider.endpoint.predict.assert_not_called()


def test_empty_tools_and_explicit_none_choice_allow_basic_chat(provider):
    configure(provider)
    provider.llm.process(QUERY, {"tools": [], "toolChoice": "none"}, {})
    assert "tools" not in provider.endpoint.predict.call_args.kwargs["instances"][0]


@pytest.mark.parametrize(
    "key", ["toolCalls", "tool_calls", "toolOutputs", "function_call"]
)
def test_tool_history_rejected_before_prediction(provider, key):
    configure(provider)
    query = {"messages": [{"role": "assistant", "content": "", key: [{"id": "c"}]}]}
    with pytest.raises(TypeError, match="tool history"):
        provider.llm.process(query, {}, {})
    provider.endpoint.predict.assert_not_called()


@pytest.mark.parametrize("stage", ["auth", "init", "endpoint", "predict"])
def test_boundary_failures_never_expose_body_or_exception_context(
    provider, mocker, stage, caplog
):
    failure = RuntimeError("PRIVATE_MARKER reasoning_content credentials request body")
    if stage == "auth":
        mocker.patch.object(
            provider.module.vertex_auth, "build_credentials", side_effect=failure
        )
    elif stage == "init":
        provider.init.side_effect = failure
    elif stage == "endpoint":
        provider.endpoint_class.side_effect = failure
    else:
        configure(provider)
        provider.endpoint.predict.side_effect = failure
    with pytest.raises(gpt_oss.GPTOSSError) as error:
        if stage == "predict":
            list(provider.llm.process_stream(QUERY, {}, {}))
        else:
            configure(provider)
    assert error.value.__context__ is None
    assert error.value.__cause__ is None
    assert (
        "PRIVATE_MARKER"
        not in "".join(traceback.format_exception(error.value)) + caplog.text
    )


def test_malformed_response_stream_emits_nothing_and_does_not_expose_reasoning(
    provider, caplog
):
    configure(provider)
    provider.endpoint.predict.return_value.predictions = {
        "choices": [
            {"message": {"reasoning": "PRIVATE_MARKER"}, "finish_reason": "stop"}
        ]
    }
    stream = provider.llm.process_stream(QUERY, {}, {})
    with pytest.raises(gpt_oss.GPTOSSError) as error:
        next(stream)
    assert (
        "PRIVATE_MARKER"
        not in "".join(traceback.format_exception(error.value)) + caplog.text
    )


@pytest.mark.parametrize("enabled", [False, None, "true", 1])
def test_setup_rejects_non_dedicated_endpoints(provider, enabled, caplog):
    provider.endpoint.dedicated_endpoint_enabled = enabled
    with pytest.raises(
        gpt_oss.GPTOSSError, match="select a public Vertex AI endpoint"
    ) as error:
        configure(provider)
    assert error.value.__context__ is None
    assert provider.llm._endpoint is None
    provider.endpoint.predict.assert_not_called()
    assert not caplog.text


def test_endpoint_metadata_lookup_failure_is_sanitized(provider, mocker, caplog):
    mocker.patch.object(
        type(provider.endpoint),
        "dedicated_endpoint_enabled",
        new_callable=mocker.PropertyMock,
        create=True,
        side_effect=RuntimeError("PRIVATE_MARKER credential details"),
    )
    with pytest.raises(gpt_oss.GPTOSSError, match="setup failed") as error:
        configure(provider)
    assert error.value.__context__ is None
    assert (
        "PRIVATE_MARKER"
        not in "".join(traceback.format_exception(error.value)) + caplog.text
    )
    provider.endpoint.predict.assert_not_called()


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "usage,expected",
    [
        ({}, {}),
        ({"prompt_tokens": 0}, {"promptTokens": 0}),
        ({"completion_tokens": 4}, {"completionTokens": 4}),
        (
            {"prompt_tokens": 0, "completion_tokens": 0},
            {"promptTokens": 0, "completionTokens": 0},
        ),
    ],
)
def test_optional_usage_is_preserved_in_completion_and_footer(
    provider, streaming, usage, expected
):
    configure(provider)
    provider.endpoint.predict.return_value.predictions["usage"] = usage
    if streaming:
        events = list(provider.llm.process_stream(QUERY, {}, {}))
        assert events == [
            {"chunk": {"text": "Answer"}},
            {"footer": {"finishReason": "stop", **expected}},
        ]
    else:
        assert provider.llm.process(QUERY, {}, {}) == {
            "text": "Answer",
            "finishReason": "stop",
            **expected,
        }


@pytest.mark.parametrize("streaming", [False, True])
def test_absent_usage_is_omitted_in_completion_and_footer(provider, streaming):
    configure(provider)
    del provider.endpoint.predict.return_value.predictions["usage"]
    if streaming:
        assert list(provider.llm.process_stream(QUERY, {}, {})) == [
            {"chunk": {"text": "Answer"}},
            {"footer": {"finishReason": "stop"}},
        ]
    else:
        assert provider.llm.process(QUERY, {}, {}) == {
            "text": "Answer",
            "finishReason": "stop",
        }


@pytest.fixture
def sdk_transport(provider, mocker, monkeypatch, request):
    """Run real SDK predict/auth/Requests with metadata and HTTP I/O mocked."""
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    monkeypatch.delenv("CURL_CA_BUNDLE", raising=False)
    endpoint_type = getattr(request, "param", "DEDICATED")
    resource = "projects/test-project/locations/us-central1/endpoints/123"
    metadata = EndpointResource(
        name=resource,
        create_time={"seconds": 1},
        dedicated_endpoint_enabled=True,
        dedicated_endpoint_dns="dedicated.example.invalid",
    )
    if endpoint_type == "PRIVATE_PSC":
        metadata.private_service_connect_config.enable_private_service_connect = True
    getter = mocker.patch.object(
        provider.sdk_endpoint_class,
        "_get_gca_resource",
        autospec=True,
        return_value=metadata,
    )
    gapic = mocker.patch.object(
        provider.sdk_endpoint_class,
        "_prediction_client",
        new_callable=mocker.PropertyMock,
        side_effect=AssertionError("Regular prediction client must not be used"),
    )

    def construct(endpoint_name):
        constructor = (
            provider.sdk_private_class
            if endpoint_type == "PRIVATE_PSC"
            else provider.sdk_endpoint_class
        )
        return constructor(
            endpoint_name=endpoint_name,
            project="test-project",
            location="us-central1",
            credentials=Credentials("unit-test-token"),
        )

    if endpoint_type == "PRIVATE_PSC":
        provider.private.side_effect = construct
    else:
        provider.endpoint_class.side_effect = construct
    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps(
        {
            "predictions": provider.endpoint.predict.return_value.predictions,
            "deployedModelId": "test-deployment",
        }
    ).encode()

    def respond(session, prepared, **kwargs):
        response.request = prepared
        return response

    send = mocker.patch.object(
        requests.Session, "send", autospec=True, side_effect=respond
    )
    predict = mocker.spy(provider.module.vertex_client, "predict")
    return SimpleNamespace(
        provider=provider,
        resource=resource,
        metadata=metadata,
        getter=getter,
        gapic=gapic,
        response=response,
        send=send,
        predict=predict,
        endpoint_type=endpoint_type,
        psc_address="psc.example.internal",
    )


def configure_transport(transport, **settings):
    transport.provider.llm.set_config(
        {
            "endpoint_id": transport.resource,
            "endpoint_type_ui": transport.endpoint_type,
            **settings,
        },
        {
            "project_id": "test-project",
            "location": "us-central1",
            "psc_address": transport.psc_address,
        },
    )


@pytest.mark.parametrize("sdk_transport", ["DEDICATED", "PRIVATE_PSC"], indirect=True)
@pytest.mark.parametrize("endpoint_id", ["test-20b", "test-120b"])
@pytest.mark.parametrize(
    "configuration",
    [
        {},
        {"top_p": None},
        {"top_p": ""},
        {"top_p": "  "},
        {"top_p": 0.0001},
        {"top_p": 0.95},
        {"top_p": 1},
    ],
)
@pytest.mark.parametrize("streaming", [False, True])
def test_top_p_reaches_both_routes_with_model_config_precedence(
    sdk_transport, endpoint_id, configuration, streaming
):
    transport = sdk_transport
    configure_transport(
        transport,
        endpoint_id=endpoint_id,
        max_tokens=512,
        temperature=0.4,
        reasoning_effort="high",
        top_p_ui=0.95,
        **configuration,
    )
    query = {**QUERY, "topP": 0.3, "top_p": 0.3}
    settings = {"topP": 0.2, "top_p": 0.2, "temperature": 1.5}
    if streaming:
        assert list(transport.provider.llm.process_stream(query, settings, {})) == [
            {"chunk": {"text": "Answer"}},
            {
                "footer": {
                    "promptTokens": 8,
                    "completionTokens": 5,
                    "finishReason": "stop",
                }
            },
        ]
    else:
        assert transport.provider.llm.process(query, settings, {}) == {
            "text": "Answer",
            "promptTokens": 8,
            "completionTokens": 5,
            "finishReason": "stop",
        }
    transport.send.assert_called_once()
    _, request = transport.send.call_args.args
    instance = json.loads(request.body)["instances"][0]
    assert len(instance.pop("cache_salt")) == 43
    expected = {
        "@requestFormat": "chatCompletions",
        "messages": QUERY["messages"],
        "max_tokens": 512,
        "temperature": 0.4,
        "reasoning_effort": "high",
    }
    if configuration.get("top_p") is not None and configuration["top_p"] not in (
        "",
        "  ",
    ):
        expected["top_p"] = float(configuration["top_p"])
    assert instance == expected
    assert transport.send.call_args.kwargs["verify"] is True
    assert transport.send.call_args.kwargs["timeout"] == 60
    if transport.endpoint_type == "PRIVATE_PSC":
        assert (
            request.url
            == f"https://{transport.psc_address}/v1/{transport.resource}:predict"
        )
        transport.provider.endpoint_class.assert_not_called()
    else:
        assert (
            request.url
            == f"https://dedicated.example.invalid/v1/{transport.resource}:predict"
        )
        transport.provider.private.assert_not_called()


@pytest.mark.parametrize("sdk_transport", ["DEDICATED", "PRIVATE_PSC"], indirect=True)
@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        0,
        -0.01,
        1.01,
        float("nan"),
        float("inf"),
        -float("inf"),
        "0.95",
        "PRIVATE_MARKER",
        [],
        {},
    ],
)
def test_invalid_top_p_is_rejected_before_gpt_oss_setup(sdk_transport, value):
    with pytest.raises(TypeError, match="top_p must be a finite number") as error:
        configure_transport(sdk_transport, top_p=value)
    assert "PRIVATE_MARKER" not in str(error.value)
    sdk_transport.provider.init.assert_not_called()
    sdk_transport.getter.assert_not_called()
    sdk_transport.send.assert_not_called()


@pytest.mark.parametrize("sdk_transport", ["DEDICATED", "PRIVATE_PSC"], indirect=True)
@pytest.mark.parametrize("reasoning_effort", ["low", "medium", "high"])
def test_transport_serializes_request_and_returns_dictionary(
    sdk_transport,
    reasoning_effort,
):
    transport = sdk_transport
    provider = transport.provider
    configure_transport(
        transport,
        max_tokens=128,
        temperature=0.2,
        reasoning_effort=reasoning_effort,
    )
    assert provider.llm.process(QUERY, {}, {}) == {
        "text": "Answer",
        "promptTokens": 8,
        "completionTokens": 5,
        "finishReason": "stop",
    }
    transport.getter.assert_called_once_with(
        provider.llm._endpoint,
        resource_name=transport.resource,
    )
    transport.gapic.assert_not_called()
    transport.send.assert_called_once()
    session, prepared = transport.send.call_args.args
    assert isinstance(session, requests.Session)
    assert prepared.method == "POST"
    assert (
        prepared.url
        == f"https://{transport.psc_address if transport.endpoint_type == 'PRIVATE_PSC' else 'dedicated.example.invalid'}/v1/{transport.resource}:predict"
    )
    assert prepared.headers["Authorization"] == "Bearer unit-test-token"
    assert prepared.headers["Content-Type"] == "application/json"
    assert json.loads(prepared.body) == {
        "instances": [
            {
                "@requestFormat": "chatCompletions",
                "messages": QUERY["messages"],
                "max_tokens": 128,
                "temperature": 0.2,
                "reasoning_effort": reasoning_effort,
                "cache_salt": ANY,
            }
        ]
    }
    assert transport.send.call_args.kwargs["timeout"] == 60
    assert transport.send.call_args.kwargs["verify"] is True
    assert isinstance(transport.predict.spy_return, Prediction)
    assert isinstance(transport.predict.spy_return.predictions, dict)
    assert len(json.loads(prepared.body)["instances"][0]["cache_salt"]) == 43
    if transport.endpoint_type == "PRIVATE_PSC":
        provider.endpoint_class.assert_not_called()
        assert (
            transport.predict.call_args.kwargs["psc_address"] == transport.psc_address
        )
    else:
        provider.private.assert_not_called()


@pytest.mark.parametrize("endpoint_id", ["test-20b", "test-120b"])
@pytest.mark.parametrize("streaming", [False, True])
def test_consecutive_requests_have_fresh_salts(provider, endpoint_id, streaming):
    configure(provider, endpoint_id=endpoint_id)
    for _ in range(2):
        if streaming:
            list(provider.llm.process_stream(QUERY, {}, {}))
        else:
            provider.llm.process(QUERY, {}, {})
    instances = [
        c.kwargs["instances"][0] for c in provider.endpoint.predict.call_args_list
    ]
    assert len(instances[0]["cache_salt"]) == len(instances[1]["cache_salt"]) == 43
    assert instances[0]["cache_salt"] != instances[1]["cache_salt"]
    assert "cache_salt" not in provider.llm._config


@pytest.mark.parametrize("endpoint_id", ["test-20b", "test-120b"])
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("streaming", [True, False])
def test_cache_setting_only_changes_salt(
    provider, endpoint_id, enabled, streaming, mocker
):
    random_salt = mocker.spy(gpt_oss.secrets, "token_urlsafe")
    configure(provider, endpoint_id=endpoint_id, bypassPrefixCache=enabled)
    query = {
        "messages": [
            {"role": "system", "content": "Return JSON"},
            {"role": "user", "content": "Example"},
            {"role": "assistant", "content": '{"example": true}'},
            {"role": "user", "content": "Classify this"},
        ]
    }
    if streaming:
        list(provider.llm.process_stream(query, {}, {}))
    else:
        provider.llm.process(query, {}, {})
    instance = dict(provider.endpoint.predict.call_args.kwargs["instances"][0])
    if enabled:
        assert len(instance.pop("cache_salt")) == 43
        random_salt.assert_called_once_with(32)
    else:
        random_salt.assert_not_called()
    assert instance == {
        "@requestFormat": "chatCompletions",
        "messages": query["messages"],
        "max_tokens": 1024,
        "temperature": 0.0,
        "reasoning_effort": "low",
    }
    assert provider.llm._config["bypassPrefixCache"] is enabled


@pytest.mark.parametrize("value", [None, 0, 1, "false", "true", [], {}])
def test_cache_setting_rejects_non_boolean_values(provider, value):
    with pytest.raises(TypeError, match="bypassPrefixCache must be a boolean"):
        configure(provider, bypassPrefixCache=value)
    provider.init.assert_not_called()


def test_cache_setting_descriptor_is_gpt_oss_only():
    for name in ("gemini-flash", "gemma-4", "gemma-legacy"):
        assert (
            "bypassPrefixCache"
            not in (ROOT / "python-llms" / name / "llm.json").read_text()
        )


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("sdk_transport", ["DEDICATED", "PRIVATE_PSC"], indirect=True)
def test_sdk_auth_retry_uses_fresh_salt(sdk_transport, mocker, enabled):
    transport = sdk_transport
    configure_transport(transport, bypassPrefixCache=enabled, top_p=0.75)
    success = transport.response
    unauthorized = requests.Response()
    unauthorized.status_code = 401
    unauthorized._content = b"{}"
    transport.send.side_effect = [unauthorized, success]
    credentials = transport.provider.llm._endpoint.credentials

    def refresh(request):
        credentials.token = "unit-test-refreshed-token"

    mocker.patch.object(credentials, "refresh", side_effect=refresh)
    assert transport.provider.llm.process(QUERY, {}, {})["text"] == "Answer"
    requests_sent = [c.args[1] for c in transport.send.call_args_list]
    assert len(requests_sent) == 2
    bodies = [json.loads(r.body) for r in requests_sent]
    if enabled:
        salts = [body["instances"][0].pop("cache_salt") for body in bodies]
        assert salts[0] != salts[1]
    else:
        assert all("cache_salt" not in body["instances"][0] for body in bodies)
    assert bodies[0] == bodies[1]
    assert bodies[0]["instances"][0]["top_p"] == 0.75
    assert (
        requests_sent[1].headers["Authorization"] == "Bearer unit-test-refreshed-token"
    )


@pytest.mark.parametrize("sdk_transport", ["DEDICATED", "PRIVATE_PSC"], indirect=True)
@pytest.mark.parametrize("rejected_parameter", ["cache_salt", "top_p"])
def test_rejected_parameter_does_not_trigger_fallback_without_it(
    sdk_transport, rejected_parameter
):
    transport = sdk_transport
    configure_transport(transport, top_p=0.8)
    transport.response.status_code = 400
    transport.response._content = json.dumps(
        {"error": f"unsupported {rejected_parameter}"}
    ).encode()
    with pytest.raises(gpt_oss.GPTOSSError):
        transport.provider.llm.process(QUERY, {}, {})
    transport.send.assert_called_once()
    instance = json.loads(transport.send.call_args.args[1].body)["instances"][0]
    assert instance["top_p"] == 0.8
    assert "cache_salt" in instance


def test_sdk_non_dedicated_endpoint_is_rejected_before_prediction(sdk_transport):
    transport = sdk_transport
    transport.metadata.dedicated_endpoint_enabled = False
    with pytest.raises(gpt_oss.GPTOSSError, match="dedicated endpoints enabled"):
        configure(transport.provider, endpoint_id=transport.resource)
    transport.getter.assert_called_once()
    transport.predict.assert_not_called()
    transport.gapic.assert_not_called()
    transport.send.assert_not_called()


@pytest.mark.parametrize("sdk_transport", ["DEDICATED", "PRIVATE_PSC"], indirect=True)
def test_sdk_http_error_body_is_sanitized(sdk_transport, caplog):
    transport = sdk_transport
    configure_transport(transport)
    transport.response.status_code = 403
    transport.response._content = (
        b'{"error":"PRIVATE_MARKER reasoning_content credentials"}'
    )
    with pytest.raises(gpt_oss.GPTOSSError, match="prediction failed") as error:
        transport.provider.llm.process(QUERY, {}, {})
    transport.send.assert_called_once()
    assert error.value.__context__ is None
    assert error.value.__cause__ is None
    assert (
        "PRIVATE_MARKER"
        not in "".join(traceback.format_exception(error.value)) + caplog.text
    )


@pytest.mark.parametrize("endpoint_id", ["test-20b", "test-120b"])
@pytest.mark.parametrize("reasoning_effort", ["low", "medium", "high"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("finish_reason", ["stop", "length"])
def test_reasoning_effort_preserves_answer_usage_and_finish_reason(
    provider,
    endpoint_id,
    reasoning_effort,
    streaming,
    finish_reason,
    caplog,
):
    configure(
        provider,
        endpoint_id=endpoint_id,
        reasoning_effort=reasoning_effort,
        max_tokens=4096,
    )
    prediction = provider.endpoint.predict.return_value.predictions
    answer = '{"classification": "neutral"}'
    prediction["choices"][0]["message"]["content"] = answer
    prediction["choices"][0]["finish_reason"] = finish_reason
    prediction["usage"]["completion_tokens"] = 193
    metadata = {
        "promptTokens": 8,
        "completionTokens": 193,
        "finishReason": finish_reason,
    }
    if streaming:
        result = list(provider.llm.process_stream(QUERY, {}, {}))
        assert result == [{"chunk": {"text": answer}}, {"footer": metadata}]
    else:
        result = provider.llm.process(QUERY, {}, {})
        assert result == {"text": answer, **metadata}
    instance = provider.endpoint.predict.call_args.kwargs["instances"][0]
    assert instance["reasoning_effort"] == reasoning_effort
    assert instance["max_tokens"] == 4096
    assert instance["temperature"] == 0.0
    assert "PRIVATE_MARKER" not in repr(result) + caplog.text


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "has_content,content",
    [
        (False, None),
        (True, None),
        (True, ""),
        (True, " \n\t"),
    ],
)
def test_budget_exhaustion_fails_without_emitting_reasoning_or_empty_chunks(
    provider,
    wrapped,
    streaming,
    has_content,
    content,
    caplog,
):
    configure(provider, max_tokens=4096)
    prediction = provider.endpoint.predict.return_value.predictions
    choice = prediction["choices"][0]
    choice["finish_reason"] = "length"
    if has_content:
        choice["message"]["content"] = content
    else:
        del choice["message"]["content"]
    prediction["usage"]["completion_tokens"] = 4096
    if wrapped:
        provider.endpoint.predict.return_value.predictions = [prediction]
    with pytest.raises(
        gpt_oss.GPTOSSError, match="before producing a final answer"
    ) as error:
        if streaming:
            next(provider.llm.process_stream(QUERY, {}, {}))
        else:
            provider.llm.process(QUERY, {}, {})
    message = str(error.value)
    assert "Reduce reasoning effort" in message
    assert "increase the Max output tokens" in message
    assert (
        "PRIVATE_MARKER"
        not in "".join(traceback.format_exception(error.value)) + caplog.text
    )


@pytest.mark.parametrize("key", ["endpoint_type_ui", "endpoint_type"])
@pytest.mark.parametrize("value", [None, "", "INVALID", True, 1, [], {}])
def test_invalid_endpoint_types_fail_before_auth(provider, mocker, key, value):
    auth = mocker.spy(provider.module.vertex_auth, "build_credentials")
    with pytest.raises(
        TypeError, match="endpoint_type must be one of PRIVATE_PSC or DEDICATED"
    ):
        configure(provider, **{key: value})
    auth.assert_not_called()
    provider.init.assert_not_called()
    provider.endpoint_class.assert_not_called()
    provider.private.assert_not_called()


@pytest.mark.parametrize("endpoint_id", [None, "", " "])
def test_psc_missing_endpoint_id_fails_before_sdk_setup(provider, endpoint_id):
    with pytest.raises(TypeError, match="Missing model setting: endpoint_id"):
        provider.llm.set_config(
            {"endpoint_id": endpoint_id, "endpoint_type_ui": "PRIVATE_PSC"},
            {
                "project_id": "test-project",
                "location": "us-central1",
                "psc_address": "10.0.0.1",
            },
        )
    provider.init.assert_not_called()
    provider.private.assert_not_called()
    provider.endpoint_class.assert_not_called()


@pytest.mark.parametrize("key", ["project_id", "location"])
@pytest.mark.parametrize("value", [None, "", " ", 123])
def test_psc_invalid_project_or_location_fails_before_sdk_setup(provider, key, value):
    plugin_config = {
        "project_id": "test-project",
        "location": "us-central1",
        "psc_address": "10.0.0.1",
        key: value,
    }
    with pytest.raises(TypeError, match=f"Missing plugin setting: {key}"):
        provider.llm.set_config(
            {"endpoint_id": "test-endpoint", "endpoint_type_ui": "PRIVATE_PSC"},
            plugin_config,
        )
    provider.init.assert_not_called()
    provider.private.assert_not_called()
    provider.endpoint_class.assert_not_called()


@pytest.mark.parametrize(
    "address",
    [
        None,
        "",
        " ",
        "https://private.invalid",
        "private.invalid/path",
        "user@private.invalid",
        "private.invalid:443",
        123,
    ],
)
def test_psc_requires_valid_plugin_address_before_auth(provider, mocker, address):
    auth = mocker.spy(provider.module.vertex_auth, "build_credentials")
    with pytest.raises(TypeError, match="plugin setting: psc_address"):
        provider.llm.set_config(
            {"endpoint_id": "test-endpoint", "endpoint_type_ui": "PRIVATE_PSC"},
            {
                "project_id": "test-project",
                "location": "us-central1",
                "psc_address": address,
            },
        )
    auth.assert_not_called()
    provider.private.assert_not_called()
    provider.endpoint_class.assert_not_called()


@pytest.mark.parametrize("key", ["endpoint_type_ui", "endpoint_type"])
@pytest.mark.parametrize("auth_method", ["ADC", "SERVICE_ACCOUNT"])
def test_psc_configuration_reuses_shared_auth_and_endpoint(
    provider, mocker, key, auth_method
):
    auth = mocker.patch.object(
        provider.module.vertex_auth,
        "build_credentials",
        return_value=Credentials("test-token"),
    )
    provider.private.return_value.private_service_connect_config.enable_private_service_connect = True
    plugin_config = {
        "project_id": "test-project",
        "location": "us-central1",
        "psc_address": "10.0.0.1",
        "auth_method": auth_method,
    }
    original = dict(plugin_config)
    provider.llm.set_config(
        {"endpoint_id": " test-endpoint ", key: " private_psc "}, plugin_config
    )
    auth.assert_called_once_with(original)
    provider.init.assert_called_once_with(
        project="test-project", location="us-central1", credentials=auth.return_value
    )
    provider.private.assert_called_once_with(endpoint_name="test-endpoint")
    provider.endpoint_class.assert_not_called()
    assert provider.llm._endpoint_type == "PRIVATE_PSC"
    assert plugin_config == original


@pytest.mark.parametrize("sdk_transport", ["PRIVATE_PSC"], indirect=True)
def test_psc_requires_psc_enabled_metadata(sdk_transport):
    sdk_transport.metadata.private_service_connect_config.enable_private_service_connect = False
    sdk_transport.metadata.network = (
        "projects/test/global/networks/private-service-access"
    )
    with pytest.raises(gpt_oss.GPTOSSError, match="selected routing type"):
        configure_transport(sdk_transport)
    sdk_transport.provider.endpoint_class.assert_not_called()
    sdk_transport.send.assert_not_called()


@pytest.mark.parametrize("sdk_transport", ["PRIVATE_PSC"], indirect=True)
@pytest.mark.parametrize("stage", ["auth", "metadata"])
def test_psc_setup_failure_is_private_and_never_falls_back(
    sdk_transport, mocker, stage, caplog
):
    error = RuntimeError("PRIVATE_MARKER token private-infrastructure")
    if stage == "auth":
        mocker.patch.object(
            sdk_transport.provider.module.vertex_auth,
            "build_credentials",
            side_effect=error,
        )
    else:
        sdk_transport.getter.side_effect = error
    with pytest.raises(gpt_oss.GPTOSSError, match="setup failed") as failure:
        configure_transport(sdk_transport)
    assert failure.value.__context__ is None
    assert failure.value.__cause__ is None
    assert (
        "PRIVATE_MARKER"
        not in "".join(traceback.format_exception(failure.value)) + caplog.text
    )
    sdk_transport.provider.endpoint_class.assert_not_called()
    sdk_transport.send.assert_not_called()


@pytest.mark.parametrize("sdk_transport", ["PRIVATE_PSC"], indirect=True)
@pytest.mark.parametrize(
    "error",
    [
        requests.exceptions.ConnectTimeout("PRIVATE_MARKER"),
        requests.exceptions.ReadTimeout("PRIVATE_MARKER"),
        requests.exceptions.ConnectionError("PRIVATE_MARKER"),
        requests.exceptions.SSLError("PRIVATE_MARKER"),
        RefreshError("PRIVATE_MARKER"),
    ],
)
def test_psc_transport_failure_is_private_and_never_falls_back(
    sdk_transport, error, caplog
):
    configure_transport(sdk_transport)
    sdk_transport.send.side_effect = error
    with pytest.raises(gpt_oss.GPTOSSError, match="prediction failed") as failure:
        sdk_transport.provider.llm.process(QUERY, {}, {})
    assert failure.value.__context__ is None
    assert failure.value.__cause__ is None
    assert (
        "PRIVATE_MARKER"
        not in "".join(traceback.format_exception(failure.value)) + caplog.text
    )
    sdk_transport.send.assert_called_once()
    sdk_transport.provider.endpoint_class.assert_not_called()
    sdk_transport.gapic.assert_not_called()


@pytest.mark.parametrize("sdk_transport", ["PRIVATE_PSC"], indirect=True)
@pytest.mark.parametrize("status", [400, 401, 403, 429, 500, 503])
def test_psc_http_failures_never_fall_back(sdk_transport, mocker, status):
    configure_transport(sdk_transport)
    sdk_transport.response.status_code = status
    sdk_transport.response._content = b'{"error":{"message":"PRIVATE_MARKER"}}'
    mocker.patch.object(
        sdk_transport.provider.llm._endpoint.credentials,
        "refresh",
        side_effect=RefreshError("PRIVATE_MARKER"),
    )
    with pytest.raises(gpt_oss.GPTOSSError, match="prediction failed") as failure:
        sdk_transport.provider.llm.process(QUERY, {}, {})
    assert failure.value.__context__ is None
    assert "PRIVATE_MARKER" not in str(failure.value)
    sdk_transport.send.assert_called_once()
    sdk_transport.provider.endpoint_class.assert_not_called()


@pytest.mark.parametrize("sdk_transport", ["PRIVATE_PSC"], indirect=True)
def test_psc_tls_uses_configured_ca_bundle_and_closes_session(
    sdk_transport, mocker, monkeypatch
):
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/unit-test/psc-ca.pem")
    close = mocker.spy(AuthorizedSession, "close")
    configure_transport(sdk_transport)
    assert sdk_transport.provider.llm.process(QUERY, {}, {})["text"] == "Answer"
    assert sdk_transport.send.call_args.kwargs["verify"] == "/unit-test/psc-ca.pem"
    close.assert_called_once()


@pytest.mark.parametrize("sdk_transport", ["DEDICATED", "PRIVATE_PSC"], indirect=True)
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("endpoint_id", ["test-20b", "test-120b"])
def test_routes_preserve_multi_turn_json_text_cache_and_legacy_top_p_inactivity(
    sdk_transport, enabled, streaming, endpoint_id
):
    configure_transport(
        sdk_transport,
        endpoint_id=endpoint_id,
        bypassPrefixCache=enabled,
        max_tokens=2048,
        temperature=0.3,
        reasoning_effort="medium",
        top_p=0.8,
        top_p_ui=0.1,
    )
    answer = '{"classification": "neutral"}'
    payload = json.loads(sdk_transport.response.content)
    payload["predictions"]["choices"][0]["message"]["content"] = answer
    sdk_transport.response._content = json.dumps(payload).encode()
    query = {
        "messages": [
            {"role": "system", "content": "Return JSON"},
            {"role": "user", "content": "Example"},
            {"role": "assistant", "content": '{"example": true}'},
            {"role": "user", "content": "Classify this"},
        ]
    }
    for _ in range(2):
        if streaming:
            assert list(sdk_transport.provider.llm.process_stream(query, {}, {})) == [
                {"chunk": {"text": answer}},
                {
                    "footer": {
                        "promptTokens": 8,
                        "completionTokens": 5,
                        "finishReason": "stop",
                    }
                },
            ]
        else:
            assert sdk_transport.provider.llm.process(query, {}, {}) == {
                "text": answer,
                "promptTokens": 8,
                "completionTokens": 5,
                "finishReason": "stop",
            }
    salts = []
    for call in sdk_transport.send.call_args_list:
        body = json.loads(call.args[1].body)
        instance = body["instances"][0]
        if enabled:
            salts.append(instance.pop("cache_salt"))
        assert instance == {
            "@requestFormat": "chatCompletions",
            "messages": query["messages"],
            "max_tokens": 2048,
            "temperature": 0.3,
            "reasoning_effort": "medium",
            "top_p": 0.8,
        }
        assert call.kwargs["timeout"] == 60
        assert call.kwargs["verify"] is True
        assert call.args[1].url.startswith(
            f"https://{sdk_transport.psc_address if sdk_transport.endpoint_type == 'PRIVATE_PSC' else 'dedicated.example.invalid'}/"
        )
    if enabled:
        assert len(salts[0]) == len(salts[1]) == 43
        assert salts[0] != salts[1]


@pytest.mark.parametrize("sdk_transport", ["DEDICATED", "PRIVATE_PSC"], indirect=True)
@pytest.mark.parametrize(
    "settings",
    [
        {"tools": [{"type": "function", "function": {"name": "example"}}]},
        {"functions": [{"name": "example"}]},
    ],
)
def test_routes_preserve_explicit_tool_rejection(sdk_transport, settings):
    configure_transport(sdk_transport)
    with pytest.raises(TypeError, match="does not support tools"):
        sdk_transport.provider.llm.process(QUERY, settings, {})
    sdk_transport.send.assert_not_called()


@pytest.mark.parametrize("sdk_transport", ["DEDICATED", "PRIVATE_PSC"], indirect=True)
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("content", [None, "", " \n\t"])
def test_routes_preserve_budget_exhaustion_errors(sdk_transport, streaming, content):
    configure_transport(sdk_transport)
    sdk_transport.response._content = json.dumps(
        {
            "predictions": {
                "choices": [
                    {
                        "message": {
                            "content": content,
                            "reasoning_content": "PRIVATE_MARKER",
                        },
                        "finish_reason": "length",
                    }
                ]
            }
        }
    ).encode()
    with pytest.raises(
        gpt_oss.GPTOSSError, match="exhausted its generation token budget"
    ):
        if streaming:
            next(sdk_transport.provider.llm.process_stream(QUERY, {}, {}))
        else:
            sdk_transport.provider.llm.process(QUERY, {}, {})
