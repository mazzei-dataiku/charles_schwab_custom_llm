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
