"""Provider UI and backward-compatible embedding configuration regressions."""

import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from vertexai_shared import embeddings

ROOT = Path(__file__).resolve().parents[1]


def descriptor(path):
    text = path.read_text()
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return json.loads(re.sub(r"(?m)^\s*//.*$", "", text))


def provider_module(name):
    spec = importlib.util.spec_from_file_location(
        name.replace("-", "_"), ROOT / "python-llms" / name / "llm.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "name,expected",
    [
        (
            "gemini-flash",
            [
                ("model_id", "Model ID", "STRING", False, "gemini-3.8-flash"),
                ("location", "Location", "STRING", False, "global"),
                ("max_output_tokens", "Max output tokens", "INT", False, 1024),
                ("temperature", "Temperature", "DOUBLE", False, 0.2),
                ("top_p", "Top-p", "DOUBLE", False, None),
                (
                    "thought_signature_compat_mode",
                    "Thought signature compatibility mode",
                    "BOOLEAN",
                    False,
                    False,
                ),
                (
                    "embedding_location",
                    "Embedding location override",
                    "STRING",
                    False,
                    None,
                ),
                (
                    "embedding_model_id",
                    "Embedding model ID",
                    "STRING",
                    False,
                    "text-embedding-005",
                ),
                ("embedding_dimensions", "Embedding dimensions", "INT", False, 0),
                (
                    "embedding_timeout_seconds",
                    "Embedding timeout seconds",
                    "DOUBLE",
                    False,
                    60,
                ),
                (
                    "embedding_query_task_type",
                    "Embedding query task type",
                    "STRING",
                    False,
                    "RETRIEVAL_QUERY",
                ),
                (
                    "embedding_document_task_type",
                    "Embedding document task type",
                    "STRING",
                    False,
                    "RETRIEVAL_DOCUMENT",
                ),
            ],
        ),
        (
            "gemma-4",
            [
                ("model_variant", "Model variant", "SELECT", True, "INSTRUCTION_TUNED"),
                ("endpoint_type", "Endpoint type", "SELECT", True, "PRIVATE_PSC"),
                ("endpoint_id", "Vertex Endpoint ID", "STRING", True, None),
                ("max_tokens", "Max output tokens", "INT", False, 128),
                ("temperature", "Temperature", "DOUBLE", False, 0.2),
                ("topp", "Top-p", "DOUBLE", False, 0.95),
                (
                    "embedding_endpoint_type",
                    "Embedding endpoint type",
                    "SELECT",
                    False,
                    "PRIVATE_PSC",
                ),
                (
                    "embedding_endpoint_id",
                    "Embedding Vertex Endpoint ID",
                    "STRING",
                    False,
                    None,
                ),
                ("embedding_dimensions", "Embedding dimensions", "INT", False, 0),
                (
                    "embedding_timeout_seconds",
                    "Embedding timeout seconds",
                    "DOUBLE",
                    False,
                    60,
                ),
            ],
        ),
        (
            "gpt-oss",
            [
                ("endpoint_type_ui", "Endpoint type", "SELECT", False, "DEDICATED"),
                ("endpoint_id", "Vertex Endpoint ID", "STRING", True, None),
                ("max_tokens", "Max output tokens", "INT", False, 1024),
                ("temperature", "Temperature", "DOUBLE", False, 0.0),
                ("top_p", "Top-p", "DOUBLE", False, None),
                ("reasoning_effort", "Reasoning effort", "SELECT", False, "low"),
                (
                    "bypassPrefixCache",
                    "Bypass prefix cache reuse",
                    "BOOLEAN",
                    False,
                    True,
                ),
            ],
        ),
    ],
)
def test_standardized_configuration_order_labels_types_and_defaults(name, expected):
    params = descriptor(ROOT / "python-llms" / name / "llm.json")["params"]
    assert [
        (p["name"], p["label"], p["type"], p["mandatory"], p.get("defaultValue"))
        for p in params
    ] == expected
    for param in params:
        if param.get("defaultValue") is None:
            assert "defaultValue" not in param


def test_top_p_optional_controls_and_endpoint_controls_match_gemma():
    fields = {
        name: {
            p["name"]: p
            for p in descriptor(ROOT / "python-llms" / name / "llm.json")["params"]
        }
        for name in ("gemini-flash", "gemma-4", "gpt-oss")
    }
    gemma = fields["gemma-4"]
    for name in ("gemini-flash", "gpt-oss"):
        top_p = fields[name]["top_p"]
        assert top_p["type"] == gemma["topp"]["type"] == "DOUBLE"
        assert top_p["label"] == gemma["topp"]["label"] == "Top-p"
        assert top_p["mandatory"] is False
        assert "defaultValue" not in top_p
        assert "top_p_ui" not in fields[name]
        assert "Leave blank" in top_p["description"]
    endpoint = fields["gpt-oss"]["endpoint_type_ui"]
    assert endpoint["selectChoices"] == gemma["endpoint_type"]["selectChoices"]
    assert endpoint["description"] == gemma["endpoint_type"]["description"]
    assert "endpoint_type" not in fields["gpt-oss"]


@pytest.mark.parametrize(
    "name,label",
    [
        ("gemini-flash", "Vertex AI Gemini Flash"),
        ("gemma-4", "Vertex AI Gemma 4"),
        ("gpt-oss", "Vertex AI GPT-OSS (20B / 120B)"),
    ],
)
def test_model_display_labels_preserve_component_paths(name, label):
    assert (
        descriptor(ROOT / "python-llms" / name / "llm.json")["meta"]["label"] == label
    )


@pytest.mark.parametrize(
    "name,expected",
    [
        (
            "gemini-flash",
            {
                "max_output_tokens": 1024,
                "temperature": 0.2,
                "top_p": None,
                "thought_signature_compat_mode": False,
            },
        ),
        (
            "gemma-4",
            {
                "max_tokens": 128,
                "temperature": 0.2,
                "topp": 0.95,
                "endpoint_type": "PRIVATE_PSC",
            },
        ),
        (
            "gpt-oss",
            {
                "max_tokens": 1024,
                "temperature": 0.0,
                "top_p": None,
                "reasoning_effort": "low",
                "bypassPrefixCache": True,
            },
        ),
    ],
)
def test_source_chat_defaults_match_runtime_fallbacks(name, expected, mocker):
    module = provider_module(name)
    mocker.patch.object(module.vertex_auth, "build_credentials", return_value=None)
    if name != "gemini-flash":
        mocker.patch.object(module.vertex_client, "init_aiplatform")
        endpoint = mocker.patch.object(module.vertex_client, "build_endpoint")
        endpoint.return_value.dedicated_endpoint_enabled = True
    if name == "gpt-oss":
        mocker.patch.object(module.gpt_oss, "build_authorized_session")
    model = module.MyLLM()
    model.set_config(
        {"endpoint_id": "test-endpoint"},
        {
            "project_id": "test-project",
            "location": "us-central1",
            "psc_address": "10.0.0.1",
        },
    )
    assert {key: model._config[key] for key in expected} == expected


@pytest.mark.parametrize("name", ["gemini-flash", "gemma-4", "gpt-oss"])
def test_explicit_saved_generation_values_override_schema_defaults(name, mocker):
    module = provider_module(name)
    mocker.patch.object(module.vertex_auth, "build_credentials", return_value=None)
    if name != "gemini-flash":
        mocker.patch.object(module.vertex_client, "init_aiplatform")
        endpoint = mocker.patch.object(module.vertex_client, "build_endpoint")
        endpoint.return_value.dedicated_endpoint_enabled = True
    if name == "gpt-oss":
        mocker.patch.object(module.gpt_oss, "build_authorized_session")
    token_key = "max_output_tokens" if name == "gemini-flash" else "max_tokens"
    model = module.MyLLM()
    model.set_config(
        {"endpoint_id": "test-endpoint", token_key: 8192, "temperature": 0.7},
        {
            "project_id": "test-project",
            "location": "us-central1",
            "psc_address": "10.0.0.1",
        },
    )
    assert model._config[token_key] == 8192
    assert model._config["temperature"] == 0.7


def test_provider_icons_and_embedding_descriptor_defaults():
    assert descriptor(ROOT / "plugin.json")["meta"]["icon"] == "fas fa-brain"
    expected = {
        "gpt-oss": "fas fa-microchip",
        "gemini-flash": "fab fa-google",
        "gemma-4": "fas fa-magic",
        "gemma-legacy": "fas fa-magic",
    }
    for name, icon in expected.items():
        config = descriptor(ROOT / "python-llms" / name / "llm.json")
        assert config["meta"]["icon"] == icon
        params = {p["name"]: p for p in config["params"]}
        if name == "gpt-oss":
            assert "embedding_dimensions" not in params
        else:
            assert params["embedding_dimensions"]["defaultValue"] == 0
            assert params["embedding_dimensions"]["mandatory"] is False
            assert "0" in params["embedding_dimensions"]["description"]


@pytest.mark.parametrize("value", [None, "", "  ", 0])
def test_native_dimensions_normalize_to_none(value):
    assert embeddings.validate_dimensions(value) is None


@pytest.mark.parametrize("value", [-1, -10, True, False, 0.0, 1.5, "0", "2", [], {}])
def test_invalid_dimensions_rejected(value):
    with pytest.raises(TypeError, match="non-negative integer"):
        embeddings.validate_dimensions(value)


@pytest.mark.parametrize("name", ["gemini-flash", "gemma-4", "gemma-legacy"])
@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"embedding_dimensions": None},
        {"embedding_dimensions": ""},
        {"embedding_dimensions": 0},
        {"embedding_dimensions": 2},
    ],
)
def test_embedding_dimensions_through_provider(name, settings, mocker):
    module = provider_module(name)
    credentials = SimpleNamespace(valid=True, token="unit-test-token")
    auth = mocker.patch.object(
        module.vertex_auth, "build_credentials", return_value=credentials
    )
    plugin_config = {"project_id": "test-project", "location": "us-central1"}
    config = dict(settings)
    if name == "gemini-flash":
        invoke = mocker.patch.object(
            module.vertex_gemini,
            "invoke_json",
            return_value={
                "predictions": [{"embeddings": {"values": [1, 2]}}],
            },
        )
    else:
        config.update(
            embedding_endpoint_id="test-endpoint", embedding_endpoint_type="DEDICATED"
        )
        init = mocker.patch.object(module.vertex_client, "init_aiplatform")
        endpoint = mocker.patch.object(module.vertex_client, "build_endpoint")
        invoke = mocker.patch.object(
            module.vertex_client,
            "predict",
            return_value=SimpleNamespace(
                predictions=[{"embedding": [1, 2]}],
            ),
        )
    model = module.MyEmbeddingModel()
    model.set_config(config, plugin_config)
    assert model.process({"text": "example"}, {}, {}) == {"embedding": [1.0, 2.0]}
    assert plugin_config == {"project_id": "test-project", "location": "us-central1"}
    auth.assert_called_once_with(plugin_config)
    if name == "gemini-flash":
        expected = {"autoTruncate": True}
        if settings.get("embedding_dimensions") == 2:
            expected["outputDimensionality"] = 2
        assert invoke.call_args.kwargs["payload"]["parameters"] == expected
    else:
        init.assert_called_once_with(
            project_id="test-project", location="us-central1", credentials=credentials
        )
        endpoint.assert_called_once_with(
            endpoint_id="test-endpoint", endpoint_type="DEDICATED"
        )
        assert invoke.call_args.kwargs["instances"] == [
            {"content": "example", "input_type": "query"}
        ]
    assert model._config["embedding_dimensions"] == (
        2 if settings.get("embedding_dimensions") == 2 else None
    )


@pytest.mark.parametrize(
    "settings,plugin_location,expected",
    [
        ({}, "us-central1", "us-central1"),
        ({"embedding_location": None}, "us-central1", "us-central1"),
        ({"embedding_location": ""}, "us-central1", "us-central1"),
        ({"embedding_location": "  "}, "us-central1", "us-central1"),
        ({"embedding_location": "europe-west4"}, "us-central1", "europe-west4"),
        ({"embedding_location": "europe-west4"}, "global", "europe-west4"),
    ],
)
def test_gemini_embedding_location_inheritance_and_legacy_override(
    settings, plugin_location, expected, mocker
):
    module = provider_module("gemini-flash")
    credentials = SimpleNamespace(valid=True, token="unit-test-token")
    auth = mocker.patch.object(
        module.vertex_auth, "build_credentials", return_value=credentials
    )
    invoke = mocker.patch.object(
        module.vertex_gemini,
        "invoke_json",
        return_value={
            "predictions": [{"embeddings": {"values": [1]}}],
        },
    )
    plugin_config = {"project_id": "test-project", "location": plugin_location}
    model = module.MyEmbeddingModel()
    model.set_config(settings, plugin_config)
    model.process({"text": "example"}, {}, {})
    auth.assert_called_once_with({"project_id": "test-project", "location": expected})
    assert invoke.call_args.kwargs["url"] == (
        f"https://{expected}-aiplatform.googleapis.com/v1/projects/test-project/locations/"
        f"{expected}/publishers/google/models/text-embedding-005:predict"
    )
    assert invoke.call_args.kwargs["bearer_token"] == "unit-test-token"
    assert plugin_config["location"] == plugin_location
