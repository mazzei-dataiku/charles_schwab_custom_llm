from copy import deepcopy

import pytest
from vertexai_shared.embeddings import is_document_request


@pytest.mark.parametrize("key", ["purpose", "inputType", "input_type", "type"])
@pytest.mark.parametrize("location", ["query", "settings", "context"])
def test_document_hint_locations_and_keys(key, location):
    hint = {key: "document"}
    query = hint if location == "query" else {"text": "hello"}
    settings = {"context": hint} if location == "context" else hint if location == "settings" else {}
    original = deepcopy((query, settings))

    assert is_document_request(query, settings) is True
    assert (query, settings) == original


@pytest.mark.parametrize("purpose", ["documents", "retrieval_document", " DoCuMeNt "])
def test_nested_document_hint_aliases_and_normalization(purpose):
    assert is_document_request({}, {"context": {"purpose": purpose}}) is True


@pytest.mark.parametrize(
    "context",
    [
        None, "document", [], ["document"], True, 1, {},
        {"purpose": None}, {"purpose": ["document"]}, {"purpose": True},
        {"unrelated": "document"}, {"purpose": "query"},
    ],
)
def test_unrecognized_context_defaults_to_query_without_masking_top_level_hint(context):
    assert is_document_request({"text": "hello"}, {"context": context}) is False
    assert is_document_request({"purpose": "document"}, {"context": context}) is True


@pytest.mark.parametrize(
    "query,settings,expected",
    [
        (None, None, False),
        ([], "document", False),
        ({"purpose": "query"}, {}, False),
        ({"purpose": "unknown"}, {}, False),
        ({"purpose": "document"}, None, True),
        (None, {"context": {"purpose": "document"}}, True),
        ({"purpose": "query"}, {"purpose": "document"}, True),
        ({"purpose": "document"}, {"purpose": "query"}, True),
        ({"purpose": "query"}, {"context": {"purpose": "document"}}, True),
        ({}, {"purpose": "document", "context": {"purpose": "query"}}, True),
    ],
)
def test_default_query_and_any_document_hint_wins(query, settings, expected):
    assert is_document_request(query, settings) is expected
