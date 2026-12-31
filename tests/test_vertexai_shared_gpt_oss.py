import copy
from unittest.mock import ANY

import pytest
from vertexai_shared import gpt_oss


def prediction():
    return {
        "choices": [
            {
                "message": {
                    "content": "Final answer",
                    "reasoning": "PRIVATE_REASONING_MARKER",
                    "reasoning_content": "PRIVATE_REASONING_CONTENT_MARKER",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 7},
    }


@pytest.mark.parametrize("wrapped", [False, True])
def test_response_envelopes_exclude_reasoning_and_preserve_input(wrapped, caplog):
    payload = prediction()
    original = copy.deepcopy(payload)
    result = gpt_oss.normalize_response([payload] if wrapped else payload)
    assert result == {
        "text": "Final answer",
        "promptTokens": 12,
        "completionTokens": 7,
        "finishReason": "stop",
    }
    assert payload == original
    assert "PRIVATE_REASONING" not in repr(result) + caplog.text


@pytest.mark.parametrize("finish", ["stop", "length", "content_filter"])
def test_finish_reason_mapping(finish):
    payload = prediction()
    payload["choices"][0]["finish_reason"] = finish
    assert gpt_oss.normalize_response(payload)["finishReason"] == finish


@pytest.mark.parametrize("usage", [{}, {"prompt_tokens": 3}, {"completion_tokens": 4}])
def test_partial_usage_omits_unavailable_counts(usage):
    payload = prediction()
    payload["usage"] = usage
    result = gpt_oss.normalize_response(payload)
    assert result == {
        "text": "Final answer",
        "finishReason": "stop",
        **(
            {"promptTokens": usage["prompt_tokens"]} if "prompt_tokens" in usage else {}
        ),
        **(
            {"completionTokens": usage["completion_tokens"]}
            if "completion_tokens" in usage
            else {}
        ),
    }


def test_missing_usage_omits_counts():
    payload = prediction()
    del payload["usage"]
    result = gpt_oss.normalize_response(payload)
    assert result == {"text": "Final answer", "finishReason": "stop"}


def test_explicit_zero_usage_is_preserved():
    payload = prediction()
    payload["usage"] = {"prompt_tokens": 0, "completion_tokens": 0}
    assert gpt_oss.normalize_response(payload) == {
        "text": "Final answer",
        "finishReason": "stop",
        "promptTokens": 0,
        "completionTokens": 0,
    }


@pytest.mark.parametrize(
    "payload",
    [
        None,
        "PRIVATE_REASONING_MARKER",
        [],
        [prediction(), prediction()],
        [None],
        {},
        {"choices": None},
        {"choices": {}},
        {"choices": []},
        {"choices": [None]},
        {"choices": [{}]},
        {"choices": [{"message": "PRIVATE_REASONING_MARKER"}]},
    ],
)
def test_malformed_envelopes_are_rejected_without_payload_disclosure(payload, caplog):
    with pytest.raises(gpt_oss.GPTOSSError, match="Invalid GPT-OSS response") as error:
        gpt_oss.normalize_response(payload)
    assert "PRIVATE_REASONING" not in str(error.value) + caplog.text


@pytest.mark.parametrize(
    "field,value",
    [
        ("finish_reason", None),
        ("finish_reason", "PRIVATE_REASONING_MARKER"),
        ("finish_reason", "tool_calls"),
        ("finish_reason", "function_call"),
        ("finish_reason", {}),
        ("message", []),
    ],
)
def test_invalid_choice_fields_are_sanitized(field, value):
    payload = prediction()
    payload["choices"][0][field] = value
    with pytest.raises(gpt_oss.GPTOSSError) as error:
        gpt_oss.normalize_response(payload)
    assert "PRIVATE_REASONING" not in str(error.value)


@pytest.mark.parametrize("content", [None, [], {}, 1, "", "  "])
def test_invalid_or_reasoning_only_answer_is_rejected(content):
    payload = prediction()
    payload["choices"][0]["message"]["content"] = content
    with pytest.raises(gpt_oss.GPTOSSError):
        gpt_oss.normalize_response(payload)


def test_missing_content_does_not_fall_back_to_reasoning():
    payload = prediction()
    del payload["choices"][0]["message"]["content"]
    with pytest.raises(gpt_oss.GPTOSSError, match="final text"):
        gpt_oss.normalize_response(payload)


@pytest.mark.parametrize(
    "finish,content", [("content_filter", ""), ("content_filter", None)]
)
def test_empty_filtered_answer_preserves_termination(finish, content):
    payload = prediction()
    payload["choices"][0].update(finish_reason=finish)
    payload["choices"][0]["message"]["content"] = content
    result = gpt_oss.normalize_response(payload)
    assert result["text"] == ""
    assert result["finishReason"] == finish


@pytest.mark.parametrize(
    "key,value",
    [
        ("tool_calls", [{"function": {"name": "PRIVATE_REASONING_MARKER"}}]),
        ("function_call", {"name": "PRIVATE_REASONING_MARKER"}),
    ],
)
def test_unexpected_returned_tools_are_rejected_even_with_text(key, value):
    payload = prediction()
    payload["choices"][0]["message"][key] = value
    with pytest.raises(gpt_oss.GPTOSSError, match="unsupported tool response") as error:
        gpt_oss.normalize_response(payload)
    assert "PRIVATE_REASONING" not in str(error.value)


@pytest.mark.parametrize("usage", [None, [], "PRIVATE_REASONING_MARKER"])
def test_invalid_usage_object_is_rejected(usage):
    payload = prediction()
    payload["usage"] = usage
    with pytest.raises(gpt_oss.GPTOSSError, match="usage object"):
        gpt_oss.normalize_response(payload)


@pytest.mark.parametrize("key", ["prompt_tokens", "completion_tokens"])
@pytest.mark.parametrize("value", [True, -1, 1.5, "2", None, float("nan")])
def test_invalid_usage_counts_are_rejected(key, value):
    payload = prediction()
    payload["usage"][key] = value
    with pytest.raises(gpt_oss.GPTOSSError, match="token usage"):
        gpt_oss.normalize_response(payload)


def test_request_preserves_roles_history_and_whitespace_without_reasoning():
    query = {
        "messages": [
            {"role": "system", "content": "Be concise"},
            {"role": "user", "content": " First question "},
            {"role": "assistant", "content": "First answer", "reasoning": "private"},
            {"role": "user", "content": "Follow-up"},
        ]
    }
    original = copy.deepcopy(query)
    result = gpt_oss.build_chat_instances(query, {}, max_tokens=99, temperature=0.3)
    assert result == [
        {
            "@requestFormat": "chatCompletions",
            "messages": [
                {"role": m["role"], "content": m["content"]} for m in query["messages"]
            ],
            "max_tokens": 99,
            "temperature": 0.3,
            "reasoning_effort": "low",
            "cache_salt": ANY,
        }
    ]
    assert query == original
    assert "private" not in repr(result)


@pytest.mark.parametrize(
    "query",
    [
        None,
        {},
        {"messages": []},
        {"messages": {}},
        {"messages": [None]},
        {"messages": [{"role": "tool", "content": "PRIVATE_REASONING_MARKER"}]},
        {"messages": [{"role": "developer", "content": "text"}]},
        {"messages": [{"role": "PRIVATE_REASONING_MARKER", "content": "text"}]},
        {"messages": [{"role": "user", "content": None}]},
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}]},
    ],
)
def test_invalid_messages_are_rejected_with_safe_errors(query):
    with pytest.raises(TypeError) as error:
        gpt_oss.build_chat_instances(query, {}, max_tokens=1, temperature=0)
    assert "PRIVATE_REASONING" not in str(error.value)


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("content", [None, "", " \n\t"])
def test_exhausted_budget_without_final_content_is_actionable_and_private(
    wrapped, content, caplog
):
    payload = prediction()
    payload["choices"][0]["finish_reason"] = "length"
    payload["choices"][0]["message"]["content"] = content
    payload["usage"]["completion_tokens"] = 4096
    original = copy.deepcopy(payload)
    with pytest.raises(
        gpt_oss.GPTOSSError, match="exhausted its generation token budget"
    ) as error:
        gpt_oss.normalize_response([payload] if wrapped else payload)
    assert "Reduce reasoning effort" in str(error.value)
    assert "increase the Max output tokens" in str(error.value)
    assert "PRIVATE_REASONING" not in str(error.value) + caplog.text
    assert payload == original


def test_exhausted_budget_with_absent_content_is_actionable():
    payload = prediction()
    payload["choices"][0]["finish_reason"] = "length"
    del payload["choices"][0]["message"]["content"]
    with pytest.raises(gpt_oss.GPTOSSError, match="before producing a final answer"):
        gpt_oss.normalize_response(payload)


def test_exhausted_budget_with_malformed_content_remains_invalid():
    payload = prediction()
    payload["choices"][0]["finish_reason"] = "length"
    payload["choices"][0]["message"]["content"] = []
    with pytest.raises(gpt_oss.GPTOSSError, match="expected final text content"):
        gpt_oss.normalize_response(payload)
