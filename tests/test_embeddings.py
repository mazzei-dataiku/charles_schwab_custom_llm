import importlib.util
import math
import socket
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from vertexai_shared import embeddings


ROOT = Path(__file__).resolve().parents[1]


def _load_module(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "name,relpath",
    [
        ("gemini_flash_embedding_llm", "python-llms/gemini-flash/llm.py"),
        ("gemma_4_embedding_llm", "python-llms/gemma-4/llm.py"),
        ("gemma_legacy_embedding_llm", "python-llms/gemma-legacy/llm.py"),
    ],
)
def test_embedding_class_is_discoverable(name, relpath):
    module = _load_module(name, relpath)
    assert issubclass(module.MyEmbeddingModel, module.BaseEmbeddingModel)


def test_gemini_chat_config_without_embedding_settings_still_valid(monkeypatch):
    module = _load_module("gemini_flash_chat_config", "python-llms/gemini-flash/llm.py")
    monkeypatch.setattr(module.vertex_auth, "build_credentials", lambda plugin_config: None)

    llm = module.MyLLM()
    llm.set_config({}, {"project_id": "p", "location": "us-central1"})

    assert llm._plugin_config["location"] == "global"
    assert llm._config["model_id"] == "gemini-3.8-flash"


@pytest.mark.parametrize(
    "query_hint,settings",
    [
        ({"purpose": "document"}, {}),
        ({}, {"purpose": "document"}),
        ({}, {"context": {"purpose": "document"}}),
    ],
)
def test_gemini_embedding_request_construction_and_document_task(monkeypatch, query_hint, settings):
    module = _load_module("gemini_flash_embedding", "python-llms/gemini-flash/llm.py")

    class Credentials:
        token = "tok"
        valid = True

    monkeypatch.setattr(module.vertex_auth, "build_credentials", lambda plugin_config: Credentials())

    calls = []

    def invoke_json(**kwargs):
        calls.append(kwargs)
        return {
            "predictions": [
                {
                    "embeddings": {
                        "values": [0.1, 0.2, 0.3],
                        "statistics": {"token_count": 7},
                    }
                }
            ]
        }

    monkeypatch.setattr(module.vertex_gemini, "invoke_json", invoke_json)

    model = module.MyEmbeddingModel()
    model.set_config(
        {
            "embedding_model_id": "text-embedding-005",
            "embedding_location": "us-central1",
            "embedding_dimensions": 3,
            "embedding_timeout_seconds": 12,
        },
        {"project_id": "p", "location": "global"},
    )

    out = model.process({"text": "hello", **query_hint}, settings, {})

    assert out == {"embedding": [0.1, 0.2, 0.3], "promptTokens": 7}
    assert calls[0]["url"] == (
        "https://us-central1-aiplatform.googleapis.com/v1/"
        "projects/p/locations/us-central1/publishers/google/models/text-embedding-005:predict"
    )
    assert calls[0]["bearer_token"] == "tok"
    assert calls[0]["timeout"] == 12.0
    assert calls[0]["payload"] == {
        "instances": [{"content": "hello", "task_type": "RETRIEVAL_DOCUMENT"}],
        "parameters": {"autoTruncate": True, "outputDimensionality": 3},
    }


def test_gemini_embedding_query_task_default(monkeypatch):
    module = _load_module("gemini_flash_embedding_query", "python-llms/gemini-flash/llm.py")

    class Credentials:
        token = "tok"
        valid = True

    monkeypatch.setattr(module.vertex_auth, "build_credentials", lambda plugin_config: Credentials())
    monkeypatch.setattr(
        module.vertex_gemini,
        "invoke_json",
        lambda **kwargs: {"predictions": [{"embeddings": {"values": [1.0]}}]},
    )

    model = module.MyEmbeddingModel()
    model.set_config({}, {"project_id": "p", "location": "us-central1"})
    out = model.process({"text": "hello"}, {}, {})
    assert out == {"embedding": [1.0]}


def test_gemini_embedding_explicit_global_location_rejected_before_auth(monkeypatch):
    module = _load_module("gemini_flash_embedding_global", "python-llms/gemini-flash/llm.py")
    build_credentials = MagicMock()
    monkeypatch.setattr(module.vertex_auth, "build_credentials", build_credentials)

    model = module.MyEmbeddingModel()
    with pytest.raises(TypeError, match="embedding_location=global is not supported"):
        model.set_config(
            {"embedding_location": "global"},
            {"project_id": "p", "location": "us-central1"},
        )

    build_credentials.assert_not_called()


def test_gemini_embedding_inherited_global_location_rejected_before_auth(monkeypatch):
    module = _load_module("gemini_flash_embedding_inherited_global", "python-llms/gemini-flash/llm.py")
    build_credentials = MagicMock()
    monkeypatch.setattr(module.vertex_auth, "build_credentials", build_credentials)

    model = module.MyEmbeddingModel()
    with pytest.raises(TypeError, match="embedding_location=global is not supported"):
        model.set_config({}, {"project_id": "p", "location": "global"})

    build_credentials.assert_not_called()


def test_gemini_embedding_regional_location_from_plugin_is_valid(monkeypatch):
    module = _load_module("gemini_flash_embedding_regional", "python-llms/gemini-flash/llm.py")

    class Credentials:
        token = "tok"
        valid = True

    monkeypatch.setattr(module.vertex_auth, "build_credentials", lambda plugin_config: Credentials())
    monkeypatch.setattr(
        module.vertex_gemini,
        "invoke_json",
        lambda **kwargs: {"predictions": [{"embeddings": {"values": [1]}}]},
    )

    model = module.MyEmbeddingModel()
    model.set_config({}, {"project_id": "p", "location": "europe-west4"})
    assert model.process({"text": "hello"}, {}, {}) == {"embedding": [1.0]}


def test_gemini_embedding_malformed_vector_rejected(monkeypatch):
    module = _load_module("gemini_flash_embedding_bad", "python-llms/gemini-flash/llm.py")

    class Credentials:
        token = "tok"
        valid = True

    monkeypatch.setattr(module.vertex_auth, "build_credentials", lambda plugin_config: Credentials())
    monkeypatch.setattr(
        module.vertex_gemini,
        "invoke_json",
        lambda **kwargs: {"predictions": [{"embeddings": {"values": [1.0, float("nan")]}}]},
    )

    model = module.MyEmbeddingModel()
    model.set_config({}, {"project_id": "p", "location": "us-central1"})
    with pytest.raises(ValueError, match="finite number"):
        model.process({"text": "hello"}, {}, {})


@pytest.mark.parametrize(
    "name,relpath",
    [
        ("gemma_4_embedding", "python-llms/gemma-4/llm.py"),
        ("gemma_legacy_embedding", "python-llms/gemma-legacy/llm.py"),
    ],
)
@pytest.mark.parametrize(
    "query_hint,settings",
    [
        ({"purpose": "document"}, {}),
        ({}, {"purpose": "document"}),
        ({}, {"context": {"purpose": "document"}}),
    ],
)
def test_gemma_embedding_routing_and_document_payload(monkeypatch, name, relpath, query_hint, settings):
    module = _load_module(name, relpath)
    endpoint = MagicMock()
    response = MagicMock(predictions=[{"embedding": [0.5, 0.25]}])
    predict_mock = MagicMock(return_value=response)

    monkeypatch.setattr(module.vertex_auth, "build_credentials", lambda plugin_config: "creds")
    monkeypatch.setattr(module.vertex_client, "init_aiplatform", MagicMock())
    monkeypatch.setattr(module.vertex_client, "build_endpoint", MagicMock(return_value=endpoint))
    monkeypatch.setattr(module.vertex_client, "predict", predict_mock)

    model = module.MyEmbeddingModel()
    model.set_config(
        {
            "embedding_endpoint_id": "embed-eid",
            "embedding_endpoint_type": "PRIVATE_PSC",
            "endpoint_id": "chat-eid",
            "embedding_dimensions": 2,
        },
        {"project_id": "p", "location": "us-central1", "psc_address": "10.0.0.1"},
    )

    out = model.process({"text": "doc", **query_hint}, settings, {})

    assert out == {"embedding": [0.5, 0.25]}
    module.vertex_client.init_aiplatform.assert_called_once_with(
        project_id="p", location="us-central1", credentials="creds"
    )
    module.vertex_client.build_endpoint.assert_called_once_with(
        endpoint_id="embed-eid", endpoint_type="PRIVATE_PSC"
    )
    predict_mock.assert_called_once_with(
        endpoint=endpoint,
        endpoint_type="PRIVATE_PSC",
        instances=[{"content": "doc", "input_type": "document"}],
        psc_address="10.0.0.1",
        timeout=60.0,
    )


def test_gemma_embedding_dedicated_routing(monkeypatch):
    module = _load_module("gemma_4_embedding_dedicated", "python-llms/gemma-4/llm.py")
    endpoint = MagicMock()
    monkeypatch.setattr(module.vertex_auth, "build_credentials", lambda plugin_config: None)
    monkeypatch.setattr(module.vertex_client, "init_aiplatform", lambda **kwargs: None)
    monkeypatch.setattr(module.vertex_client, "build_endpoint", MagicMock(return_value=endpoint))
    monkeypatch.setattr(
        module.vertex_client,
        "predict",
        MagicMock(return_value=MagicMock(predictions=[{"values": [1.0]}])),
    )

    model = module.MyEmbeddingModel()
    model.set_config(
        {"embedding_endpoint_id": "embed-eid", "embedding_endpoint_type": "DEDICATED"},
        {"project_id": "p", "location": "us-central1"},
    )
    model.process({"text": "q"}, {}, {})

    module.vertex_client.build_endpoint.assert_called_once_with(
        endpoint_id="embed-eid", endpoint_type="DEDICATED"
    )
    assert module.vertex_client.predict.call_args.kwargs["endpoint_type"] == "DEDICATED"
    assert module.vertex_client.predict.call_args.kwargs["instances"] == [
        {"content": "q", "input_type": "query"}
    ]


def test_embedding_dimension_mismatch_rejected():
    with pytest.raises(ValueError, match="expected 3"):
        embeddings.validate_vector([1.0, 2.0], expected_dimensions=3)


@pytest.mark.parametrize("value,expected", [(None, 60.0), (1, 1.0), (1.5, 1.5)])
def test_validate_timeout_defaults_and_valid_values(value, expected):
    assert embeddings.validate_timeout(value) == expected


@pytest.mark.parametrize(
    "value",
    [True, False, math.nan, math.inf, -math.inf, 0, -1, "1", [], {}],
)
def test_validate_timeout_rejects_invalid_values(value):
    with pytest.raises(TypeError, match="finite positive number"):
        embeddings.validate_timeout(value)


@pytest.mark.parametrize("location", ["us-central1", "europe-west4", "asia-northeast1"])
def test_validate_embedding_location_accepts_regional_locations(location):
    assert embeddings.validate_embedding_location(location) == location


@pytest.mark.parametrize("location", ["global", "", None, "us", "central1", "us_central1"])
def test_validate_embedding_location_rejects_unsupported_locations(location):
    with pytest.raises(TypeError, match="regional Vertex AI location|global is not supported"):
        embeddings.validate_embedding_location(location)


def test_validate_vector_accepts_ints_and_floats_as_floats():
    assert embeddings.validate_vector([1, 2.5]) == [1.0, 2.5]


@pytest.mark.parametrize("vector", [[], [math.nan], [math.inf], [-math.inf]])
def test_validate_vector_rejects_empty_and_nonfinite_values(vector):
    with pytest.raises(ValueError):
        embeddings.validate_vector(vector)


def test_validate_vector_rejects_boolean_coordinates():
    with pytest.raises(ValueError, match="finite number"):
        embeddings.validate_vector([True])


def test_gemini_embedding_parser_rejects_boolean_coordinates():
    with pytest.raises(ValueError, match="finite number"):
        embeddings._parse_gemini_embedding(
            {"predictions": [{"embeddings": {"values": [False]}}]}
        )


def test_gemma_embedding_parser_rejects_boolean_coordinates():
    with pytest.raises(ValueError, match="finite number"):
        embeddings.parse_gemma_embedding_prediction([{"embedding": [True]}])


def test_gemma_embedding_global_location_rejected_before_auth(monkeypatch):
    module = _load_module("gemma_4_embedding_global", "python-llms/gemma-4/llm.py")
    build_credentials = MagicMock()
    monkeypatch.setattr(module.vertex_auth, "build_credentials", build_credentials)

    model = module.MyEmbeddingModel()
    with pytest.raises(TypeError, match="plugin location=global is not supported"):
        model.set_config(
            {"embedding_endpoint_id": "embed-eid"},
            {"project_id": "p", "location": "global", "psc_address": "10.0.0.1"},
        )

    build_credentials.assert_not_called()


def test_gemma_embedding_provider_failure_and_timeout(monkeypatch):
    endpoint = MagicMock()

    def raise_timeout(**kwargs):
        raise socket.timeout("slow")

    monkeypatch.setattr(embeddings.vertex_client, "predict", raise_timeout)
    with pytest.raises(TimeoutError, match="timed out"):
        embeddings.invoke_gemma_embedding(
            endpoint=endpoint,
            endpoint_type="PRIVATE_PSC",
            psc_address="10.0.0.1",
            text="x",
            is_document=False,
        )
