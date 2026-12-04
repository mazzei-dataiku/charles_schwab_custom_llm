import json

import pytest


def test_vertex_api_host_global_and_regional():
    from vertexai_shared import gemini

    assert gemini.vertex_api_host_for_location("global") == "aiplatform.googleapis.com"
    assert (
        gemini.vertex_api_host_for_location("us-central1")
        == "us-central1-aiplatform.googleapis.com"
    )


def test_build_generate_content_url_global():
    from vertexai_shared import gemini

    url = gemini.build_generate_content_url(
        project_id="p",
        location="global",
        model_id="gemini-3.8-flash",
    )
    assert url.startswith("https://aiplatform.googleapis.com/v1/projects/p/locations/global")
    assert url.endswith("/publishers/google/models/gemini-3.8-flash:generateContent")


def test_dataiku_messages_to_gemini_system_and_history():
    from vertexai_shared import gemini

    payload = gemini.dataiku_messages_to_gemini(
        messages=[
            {"role": "system", "content": "Be concise"},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Call a tool"},
        ]
    )
    assert payload["systemInstruction"]["parts"][0]["text"] == "Be concise"
    assert payload["contents"][0]["role"] == "user"
    assert payload["contents"][1]["role"] == "model"
    assert payload["contents"][2]["role"] == "user"


def test_dataiku_messages_to_gemini_tool_calls_and_outputs_single():
    from vertexai_shared import gemini

    payload = gemini.dataiku_messages_to_gemini(
        messages=[
            {
                "role": "assistant",
                "content": "",
                "toolCalls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "t", "arguments": "{\"a\": 1}"},
                    }
                ],
            },
            {
                "role": "tool",
                "toolOutputs": [{"callId": "call_1", "output": "ok"}],
            },
        ]
    )

    assert payload["contents"][0]["role"] == "model"
    assert payload["contents"][0]["parts"][0]["functionCall"]["name"] == "t"
    assert payload["contents"][1]["role"] == "user"
    assert payload["contents"][1]["parts"][0]["functionResponse"]["name"] == "t"


def test_dataiku_messages_to_gemini_thought_signature_compat_disabled_by_default():
    from vertexai_shared import gemini

    payload = gemini.dataiku_messages_to_gemini(
        messages=[
            {
                "role": "assistant",
                "content": "",
                "toolCalls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "t", "arguments": "{}"},
                    }
                ],
            }
        ]
    )
    assert "thoughtSignature" not in payload["contents"][0]["parts"][0]


def test_dataiku_messages_to_gemini_thought_signature_compat_enabled_on_first_parallel_call_only():
    from vertexai_shared import gemini

    payload = gemini.dataiku_messages_to_gemini(
        messages=[
            {
                "role": "assistant",
                "content": "",
                "toolCalls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "t", "arguments": "{}"},
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "u", "arguments": "{}"},
                    },
                ],
            }
        ],
        thought_signature_compat_mode=True,
    )
    parts = payload["contents"][0]["parts"]
    assert parts[0]["thoughtSignature"] == "skip_thought_signature_validator"
    assert "thoughtSignature" not in parts[1]


def test_dataiku_messages_to_gemini_tool_calls_and_outputs_multiple_and_repeated_names():
    from vertexai_shared import gemini

    payload = gemini.dataiku_messages_to_gemini(
        messages=[
            {
                "role": "assistant",
                "content": "",
                "toolCalls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "t", "arguments": "{}"},
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "t", "arguments": "{\"q\":\"x\"}"},
                    },
                    {
                        "id": "c3",
                        "type": "function",
                        "function": {"name": "u", "arguments": "{}"},
                    },
                ],
            },
            {
                "role": "tool",
                "toolOutputs": [
                    {"callId": "c1", "output": "o1"},
                    {"callId": "c2", "output": "o2"},
                    {"callId": "c3", "output": "err: boom"},
                ],
            },
        ]
    )

    # Order preserved
    model_parts = payload["contents"][0]["parts"]
    assert [p["functionCall"]["name"] for p in model_parts] == ["t", "t", "u"]

    user_parts = payload["contents"][1]["parts"]
    assert [p["functionResponse"]["name"] for p in user_parts] == ["t", "t", "u"]
    assert [p["functionResponse"]["response"]["callId"] for p in user_parts] == [
        "c1",
        "c2",
        "c3",
    ]
    assert [p["functionResponse"]["response"]["output"] for p in user_parts] == [
        "o1",
        "o2",
        "err: boom",
    ]


def test_dataiku_messages_to_gemini_groups_separate_tool_result_messages():
    from vertexai_shared import gemini

    payload = gemini.dataiku_messages_to_gemini(
        messages=[
            {
                "role": "assistant",
                "content": "",
                "toolCalls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "first", "arguments": "{}"},
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "second", "arguments": "{}"},
                    },
                ],
            },
            {"role": "tool", "toolOutputs": [{"callId": "c1", "output": "one"}]},
            {"role": "tool", "toolOutputs": [{"callId": "c2", "output": "two"}]},
        ]
    )

    assert len(payload["contents"]) == 2
    assert payload["contents"][1]["role"] == "user"
    response_parts = payload["contents"][1]["parts"]
    assert [p["functionResponse"]["name"] for p in response_parts] == [
        "first",
        "second",
    ]
    assert [p["functionResponse"]["response"]["callId"] for p in response_parts] == [
        "c1",
        "c2",
    ]
    assert [p["functionResponse"]["response"]["output"] for p in response_parts] == [
        "one",
        "two",
    ]


def test_dataiku_messages_to_gemini_orders_reversed_separate_tool_messages_by_call_order():
    from vertexai_shared import gemini

    payload = gemini.dataiku_messages_to_gemini(
        messages=[
            {
                "role": "assistant",
                "content": "",
                "toolCalls": [
                    {
                        "id": "account1_call",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": '{"account":"account1"}',
                        },
                    },
                    {
                        "id": "account2_call",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": '{"account":"account2"}',
                        },
                    },
                ],
            },
            {
                "role": "tool",
                "toolOutputs": [
                    {"callId": "account2_call", "output": "account2 balance"}
                ],
            },
            {
                "role": "tool",
                "toolOutputs": [
                    {"callId": "account1_call", "output": "account1 balance"}
                ],
            },
        ]
    )

    call_parts = payload["contents"][0]["parts"]
    assert [p["functionCall"]["args"]["account"] for p in call_parts] == [
        "account1",
        "account2",
    ]

    response_parts = payload["contents"][1]["parts"]
    assert [p["functionResponse"]["name"] for p in response_parts] == [
        "lookup",
        "lookup",
    ]
    assert [p["functionResponse"]["response"]["callId"] for p in response_parts] == [
        "account1_call",
        "account2_call",
    ]
    assert [p["functionResponse"]["response"]["output"] for p in response_parts] == [
        "account1 balance",
        "account2 balance",
    ]


def test_dataiku_messages_to_gemini_orders_reversed_single_tool_outputs_array_by_call_order():
    from vertexai_shared import gemini

    payload = gemini.dataiku_messages_to_gemini(
        messages=[
            {
                "role": "assistant",
                "content": "",
                "toolCalls": [
                    {
                        "id": "first_call",
                        "type": "function",
                        "function": {"name": "first", "arguments": '{"step":1}'},
                    },
                    {
                        "id": "second_call",
                        "type": "function",
                        "function": {"name": "second", "arguments": '{"step":2}'},
                    },
                ],
            },
            {
                "role": "tool",
                "toolOutputs": [
                    {"callId": "second_call", "output": "second output"},
                    {"callId": "first_call", "output": "first output"},
                ],
            },
        ]
    )

    response_parts = payload["contents"][1]["parts"]
    assert [p["functionResponse"]["name"] for p in response_parts] == [
        "first",
        "second",
    ]
    assert [p["functionResponse"]["response"]["callId"] for p in response_parts] == [
        "first_call",
        "second_call",
    ]
    assert [p["functionResponse"]["response"]["output"] for p in response_parts] == [
        "first output",
        "second output",
    ]


def test_dataiku_messages_to_gemini_preserves_repeated_function_call_ids():
    from vertexai_shared import gemini

    payload = gemini.dataiku_messages_to_gemini(
        messages=[
            {
                "role": "assistant",
                "content": "",
                "toolCalls": [
                    {
                        "id": "same_name_1",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": '{"account":"account1"}',
                        },
                    },
                    {
                        "id": "same_name_2",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": '{"account":"account2"}',
                        },
                    },
                ],
            },
            {
                "role": "tool",
                "toolOutputs": [
                    {"callId": "same_name_2", "output": "account2 result"}
                ],
            },
            {
                "role": "tool",
                "toolOutputs": [
                    {"callId": "same_name_1", "output": "account1 result"}
                ],
            },
        ]
    )

    call_parts = payload["contents"][0]["parts"]
    assert [p["functionCall"]["args"]["account"] for p in call_parts] == [
        "account1",
        "account2",
    ]

    response_parts = payload["contents"][1]["parts"]
    assert [p["functionResponse"]["name"] for p in response_parts] == [
        "lookup",
        "lookup",
    ]
    assert [p["functionResponse"]["response"]["callId"] for p in response_parts] == [
        "same_name_1",
        "same_name_2",
    ]
    assert [p["functionResponse"]["response"]["output"] for p in response_parts] == [
        "account1 result",
        "account2 result",
    ]


def test_dataiku_messages_to_gemini_handles_multiple_tool_rounds():
    from vertexai_shared import gemini

    payload = gemini.dataiku_messages_to_gemini(
        messages=[
            {
                "role": "assistant",
                "content": "",
                "toolCalls": [
                    {
                        "id": "round1_a",
                        "type": "function",
                        "function": {"name": "a", "arguments": "{}"},
                    },
                    {
                        "id": "round1_b",
                        "type": "function",
                        "function": {"name": "b", "arguments": "{}"},
                    },
                ],
            },
            {"role": "tool", "toolOutputs": [{"callId": "round1_b", "output": "b"}]},
            {"role": "tool", "toolOutputs": [{"callId": "round1_a", "output": "a"}]},
            {"role": "assistant", "content": "Need one more"},
            {
                "role": "assistant",
                "content": "",
                "toolCalls": [
                    {
                        "id": "round2_c",
                        "type": "function",
                        "function": {"name": "c", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "toolOutputs": [{"callId": "round2_c", "output": "c"}]},
        ]
    )

    assert [content["role"] for content in payload["contents"]] == [
        "model",
        "user",
        "model",
        "model",
        "user",
    ]
    assert len(payload["contents"][1]["parts"]) == 2
    assert [
        part["functionResponse"]["response"]["callId"]
        for part in payload["contents"][1]["parts"]
    ] == ["round1_a", "round1_b"]
    assert [
        part["functionResponse"]["response"]["output"]
        for part in payload["contents"][1]["parts"]
    ] == ["a", "b"]
    assert len(payload["contents"][4]["parts"]) == 1


def test_dataiku_messages_to_gemini_tool_outputs_requires_matching_call_id():
    from vertexai_shared import gemini

    with pytest.raises(TypeError) as exc:
        gemini.dataiku_messages_to_gemini(
            messages=[
                {
                    "role": "assistant",
                    "content": "",
                    "toolCalls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "t", "arguments": "{}"},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "toolOutputs": [{"callId": "nope", "output": "x"}],
                },
            ]
        )
    assert "Unmatched tool output callId" in str(exc.value)


def test_dataiku_messages_to_gemini_rejects_missing_tool_result_before_next_turn():
    from vertexai_shared import gemini

    with pytest.raises(TypeError) as exc:
        gemini.dataiku_messages_to_gemini(
            messages=[
                {
                    "role": "assistant",
                    "content": "",
                    "toolCalls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "t", "arguments": "{}"},
                        },
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {"name": "u", "arguments": "{}"},
                        },
                    ],
                },
                {"role": "tool", "toolOutputs": [{"callId": "c1", "output": "ok"}]},
                {"role": "user", "content": "continue"},
            ]
        )
    assert "Missing tool result" in str(exc.value)
    assert "c2" in str(exc.value)
    assert "ok" not in str(exc.value)


def test_dataiku_messages_to_gemini_rejects_duplicate_tool_result():
    from vertexai_shared import gemini

    with pytest.raises(TypeError) as exc:
        gemini.dataiku_messages_to_gemini(
            messages=[
                {
                    "role": "assistant",
                    "content": "",
                    "toolCalls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "t", "arguments": "{}"},
                        },
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {"name": "u", "arguments": "{}"},
                        },
                    ],
                },
                {
                    "role": "tool",
                    "toolOutputs": [
                        {"callId": "c1", "output": "first"},
                        {"callId": "c1", "output": "second"},
                    ],
                },
            ]
        )
    assert "Duplicate tool output callId 'c1'" in str(exc.value)
    assert "first" not in str(exc.value)
    assert "second" not in str(exc.value)


def test_dataiku_tools_to_gemini_declarations():
    from vertexai_shared import gemini

    tools = [
        {
            "type": "function",
            "function": {
                "name": "my_tool",
                "description": "desc",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"],
                },
            },
        }
    ]
    out = gemini.dataiku_tools_to_gemini(tools=tools)
    assert out == [
        {
            "functionDeclarations": [
                {
                    "name": "my_tool",
                    "description": "desc",
                    "parameters": tools[0]["function"]["parameters"],
                }
            ]
        }
    ]


def test_dataiku_tools_to_gemini_drops_schema_annotations_without_mutating_input():
    from vertexai_shared import gemini

    parameters = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "abc",
        "type": "object",
        "properties": {"q": {"type": "string"}},
        "required": ["q"],
    }
    tools = [
        {
            "type": "function",
            "function": {"name": "t", "description": "d", "parameters": parameters},
        }
    ]
    out = gemini.dataiku_tools_to_gemini(tools=tools)
    normalized = out[0]["functionDeclarations"][0]["parameters"]
    assert "$schema" not in normalized
    assert "$id" not in normalized
    # ensure original object unchanged
    assert "$schema" in parameters and "$id" in parameters


def test_dataiku_tools_to_gemini_rejects_unsupported_keyword_with_path():
    from vertexai_shared import gemini

    tools = [
        {
            "type": "function",
            "function": {
                "name": "t",
                "description": "d",
                "parameters": {"type": "object", "anyOf": [{"type": "string"}]},
            },
        }
    ]
    with pytest.raises(TypeError) as exc:
        gemini.dataiku_tools_to_gemini(tools=tools)
    assert "anyOf" in str(exc.value)
    assert "tools[t].parameters" in str(exc.value)


def test_dataiku_tools_to_gemini_normalizes_nested_objects_and_arrays():
    from vertexai_shared import gemini

    tools = [
        {
            "type": "function",
            "function": {
                "name": "t",
                "description": "d",
                "parameters": {
                    "$schema": "x",
                    "type": ["object", "null"],
                    "properties": {
                        "items": {
                            "type": "array",
                            "items": {
                                "$id": "y",
                                "type": "object",
                                "properties": {"k": {"type": "string", "enum": ["a", "b"]}},
                                "required": ["k"],
                            },
                        }
                    },
                },
            },
        }
    ]
    out = gemini.dataiku_tools_to_gemini(tools=tools)
    params = out[0]["functionDeclarations"][0]["parameters"]
    assert params["type"] == "object"
    assert params["nullable"] is True
    assert params["properties"]["items"]["type"] == "array"
    assert params["properties"]["items"]["items"]["type"] == "object"


def test_dataiku_tools_to_gemini_omits_max_items_recursively_but_keeps_array_shape():
    from vertexai_shared import gemini

    tools = [
        {
            "type": "function",
            "function": {
                "name": "ask_question_to_user",
                "description": "d",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "predefinedAnswers": {
                            "type": "array",
                            "description": "Allowed answers",
                            "maxItems": 3,
                            "items": {"type": "string", "enum": ["a", "b", "c"]},
                        }
                    },
                    "required": ["predefinedAnswers"],
                },
            },
        }
    ]

    out = gemini.dataiku_tools_to_gemini(tools=tools)
    schema = out[0]["functionDeclarations"][0]["parameters"]
    predefined = schema["properties"]["predefinedAnswers"]

    assert predefined["type"] == "array"
    assert predefined["items"] == {"type": "string", "enum": ["a", "b", "c"]}
    assert predefined["description"] == "Allowed answers"
    assert "maxItems" not in predefined


def test_dataiku_tools_to_gemini_omits_max_length_in_string_property():
    from vertexai_shared import gemini

    tools = [
        {
            "type": "function",
            "function": {
                "name": "ask_question_to_user",
                "description": "d",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {
                            "type": "string",
                            "description": "Question title",
                            "maxLength": 80,
                        }
                    },
                    "required": ["title"],
                },
            },
        }
    ]

    out = gemini.dataiku_tools_to_gemini(tools=tools)
    schema = out[0]["functionDeclarations"][0]["parameters"]
    title_schema = schema["properties"]["title"]

    assert title_schema["type"] == "string"
    assert title_schema["description"] == "Question title"
    assert "maxLength" not in title_schema


def test_dataiku_tools_to_gemini_omits_multiple_validation_constraints_recursively():
    from vertexai_shared import gemini

    tools = [
        {
            "type": "function",
            "function": {
                "name": "t",
                "description": "d",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 80,
                            "pattern": "^[A-Za-z]+$",
                            "format": "uuid",
                        },
                        "answers": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 3,
                            "uniqueItems": True,
                            "items": {
                                "type": "object",
                                "minProperties": 1,
                                "maxProperties": 3,
                                "properties": {
                                    "value": {
                                        "type": "integer",
                                        "minimum": 0,
                                        "maximum": 10,
                                        "multipleOf": 1,
                                    }
                                },
                                "required": ["value"],
                            },
                        },
                    },
                    "required": ["title", "answers"],
                },
            },
        }
    ]

    out = gemini.dataiku_tools_to_gemini(tools=tools)
    schema = out[0]["functionDeclarations"][0]["parameters"]

    title_schema = schema["properties"]["title"]
    assert title_schema["type"] == "string"
    assert "minLength" not in title_schema
    assert "maxLength" not in title_schema
    assert "pattern" not in title_schema
    assert "format" not in title_schema

    answers_schema = schema["properties"]["answers"]
    assert answers_schema["type"] == "array"
    assert "minItems" not in answers_schema
    assert "maxItems" not in answers_schema
    assert "uniqueItems" not in answers_schema

    item_schema = answers_schema["items"]
    assert item_schema["type"] == "object"
    assert "minProperties" not in item_schema
    assert "maxProperties" not in item_schema
    assert item_schema["properties"]["value"]["type"] == "integer"
    assert "minimum" not in item_schema["properties"]["value"]
    assert "maximum" not in item_schema["properties"]["value"]
    assert "multipleOf" not in item_schema["properties"]["value"]


def test_dataiku_tools_to_gemini_translates_string_const_to_single_value_enum():
    from vertexai_shared import gemini

    tools = [
        {
            "type": "function",
            "function": {
                "name": "t",
                "description": "d",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "compatibilityTarget": {
                            "type": "string",
                            "description": "Target",
                            "const": "PYTHON",
                        }
                    },
                    "required": ["compatibilityTarget"],
                },
            },
        }
    ]

    out = gemini.dataiku_tools_to_gemini(tools=tools)
    schema = out[0]["functionDeclarations"][0]["parameters"]
    prop = schema["properties"]["compatibilityTarget"]

    assert prop["type"] == "string"
    assert prop["description"] == "Target"
    assert prop["enum"] == ["PYTHON"]
    assert "const" not in prop
    assert schema["required"] == ["compatibilityTarget"]


def test_dataiku_tools_to_gemini_translates_const_inside_array_items_schema():
    from vertexai_shared import gemini

    tools = [
        {
            "type": "function",
            "function": {
                "name": "t",
                "description": "d",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "targets": {
                            "type": "array",
                            "items": {"type": "string", "const": "PYTHON"},
                        }
                    },
                    "required": ["targets"],
                },
            },
        }
    ]

    out = gemini.dataiku_tools_to_gemini(tools=tools)
    schema = out[0]["functionDeclarations"][0]["parameters"]
    items = schema["properties"]["targets"]["items"]
    assert items["type"] == "string"
    assert items["enum"] == ["PYTHON"]


def test_dataiku_tools_to_gemini_const_and_enum_compatible_results_in_single_value_enum():
    from vertexai_shared import gemini

    tools = [
        {
            "type": "function",
            "function": {
                "name": "t",
                "description": "d",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "x": {"type": "string", "const": "A", "enum": ["A", "B"]}
                    },
                },
            },
        }
    ]

    out = gemini.dataiku_tools_to_gemini(tools=tools)
    schema = out[0]["functionDeclarations"][0]["parameters"]
    x = schema["properties"]["x"]
    assert x["enum"] == ["A"]
    assert "const" not in x


def test_dataiku_tools_to_gemini_const_and_enum_conflict_is_rejected_with_path():
    from vertexai_shared import gemini

    tools = [
        {
            "type": "function",
            "function": {
                "name": "t",
                "description": "d",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "x": {"type": "string", "const": "A", "enum": ["B"]}
                    },
                },
            },
        }
    ]

    with pytest.raises(TypeError) as exc:
        gemini.dataiku_tools_to_gemini(tools=tools)
    assert "Conflicting const and enum" in str(exc.value)
    assert "tools[t].parameters" in str(exc.value)


def test_dataiku_tools_to_gemini_object_const_is_rejected_with_path():
    from vertexai_shared import gemini

    tools = [
        {
            "type": "function",
            "function": {
                "name": "t",
                "description": "d",
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"type": "object", "const": {"k": "v"}}},
                },
            },
        }
    ]

    with pytest.raises(TypeError) as exc:
        gemini.dataiku_tools_to_gemini(tools=tools)
    assert "Unsupported JSON schema const value type" in str(exc.value)
    assert "tools[t].parameters.properties.x.const" in str(exc.value)


def test_parse_generate_content_response_text_and_function_call():
    from vertexai_shared import gemini

    response = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "hello"},
                        {"functionCall": {"name": "t", "args": {"a": 1}}},
                    ]
                }
            }
        ]
    }
    text, tool_calls = gemini.parse_generate_content_response(response)
    assert text == "hello"
    assert tool_calls[0]["type"] == "function"
    assert tool_calls[0]["function"]["name"] == "t"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"a": 1}


def test_parse_or_raise_empty_candidates_raises_diagnostics():
    from vertexai_shared import gemini

    with pytest.raises(gemini.GeminiAPIError) as exc:
        gemini.parse_or_raise_empty({"candidates": []})
    msg = str(exc.value)
    assert "Empty Vertex generateContent response" in msg
    assert "\"candidates\": 0" in msg


def test_parse_or_raise_blocked_prompt_feedback_includes_block_reason():
    from vertexai_shared import gemini

    with pytest.raises(gemini.GeminiAPIError) as exc:
        gemini.parse_or_raise_empty(
            {
                "promptFeedback": {"blockReason": "SAFETY"},
                "candidates": [],
            }
        )
    assert "SAFETY" in str(exc.value)


def test_parse_or_raise_candidate_without_parts_raises_with_finish_reason():
    from vertexai_shared import gemini

    with pytest.raises(gemini.GeminiAPIError) as exc:
        gemini.parse_or_raise_empty({"candidates": [{"finishReason": "STOP"}]})
    assert "STOP" in str(exc.value)


def test_empty_response_diagnostics_includes_usage_metadata_fields_when_present():
    from vertexai_shared import gemini

    diag = gemini.build_empty_response_diagnostics(
        {
            "_diagnostics": {"http_status": 200},
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 20,
                "thoughtsTokenCount": 7,
                "totalTokenCount": 30,
            },
            "candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": []}}],
        }
    )
    assert diag["usage_prompt_token_count"] == 10
    assert diag["usage_candidates_token_count"] == 20
    assert diag["usage_thoughts_token_count"] == 7
    assert diag["usage_total_token_count"] == 30


def test_empty_response_diagnostics_usage_metadata_partial_and_missing():
    from vertexai_shared import gemini

    diag_partial = gemini.build_empty_response_diagnostics(
        {
            "usageMetadata": {"promptTokenCount": 1},
            "candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": []}}],
        }
    )
    assert diag_partial["usage_prompt_token_count"] == 1
    assert diag_partial["usage_candidates_token_count"] is None
    assert diag_partial["usage_thoughts_token_count"] is None
    assert diag_partial["usage_total_token_count"] is None

    diag_missing = gemini.build_empty_response_diagnostics(
        {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": []}}]}
    )
    assert diag_missing["usage_prompt_token_count"] is None
    assert diag_missing["usage_candidates_token_count"] is None
    assert diag_missing["usage_thoughts_token_count"] is None
    assert diag_missing["usage_total_token_count"] is None


def test_extract_usage_metadata_happy_path_and_missing_values():
    from vertexai_shared import gemini

    assert gemini.extract_usage_metadata(
        {"usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 7}}
    ) == {"promptTokens": 4, "completionTokens": 7}
    assert gemini.extract_usage_metadata({}) == {"promptTokens": 0, "completionTokens": 0}


def test_extract_finish_reason_maps_max_tokens_and_tool_calls():
    from vertexai_shared import gemini

    assert (
        gemini.extract_finish_reason(
            {"candidates": [{"finishReason": "MAX_TOKENS"}]}, has_tool_calls=False
        )
        == "length"
    )
    assert (
        gemini.extract_finish_reason(
            {"candidates": [{"finishReason": "STOP"}]}, has_tool_calls=True
    )
        == "tool_calls"
    )


def test_dataiku_tool_choice_to_gemini_string_and_named_function():
    from vertexai_shared import gemini

    tools = [
        {"type": "function", "function": {"name": "t", "description": "d"}},
        {"type": "function", "function": {"name": "u", "description": "d"}},
    ]

    assert gemini.dataiku_tool_choice_to_gemini(tool_choice="auto", declared_tools=tools) == {
        "functionCallingConfig": {"mode": "AUTO"}
    }
    assert gemini.dataiku_tool_choice_to_gemini(tool_choice="none", declared_tools=tools) == {
        "functionCallingConfig": {"mode": "NONE"}
    }
    assert gemini.dataiku_tool_choice_to_gemini(tool_choice="required", declared_tools=tools) == {
        "functionCallingConfig": {"mode": "ANY"}
    }
    assert gemini.dataiku_tool_choice_to_gemini(
        tool_choice={"type": "function", "function": {"name": "u"}},
        declared_tools=tools,
    ) == {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["u"]}}

    assert gemini.dataiku_tool_choice_to_gemini(
        tool_choice={"type": "tool_name", "name": "u"},
        declared_tools=tools,
    ) == {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["u"]}}


def test_dataiku_tool_choice_to_gemini_rejects_unknown_tool():
    from vertexai_shared import gemini

    tools = [{"type": "function", "function": {"name": "t", "description": "d"}}]
    with pytest.raises(TypeError) as exc:
        gemini.dataiku_tool_choice_to_gemini(
            tool_choice={"type": "function", "function": {"name": "nope"}},
            declared_tools=tools,
        )
    assert "Invalid toolChoice tool name" in str(exc.value)


def test_dataiku_tool_choice_to_gemini_tool_name_rejects_missing_name():
    from vertexai_shared import gemini

    tools = [{"type": "function", "function": {"name": "t", "description": "d"}}]
    with pytest.raises(TypeError) as exc:
        gemini.dataiku_tool_choice_to_gemini(
            tool_choice={"type": "tool_name", "name": ""},
            declared_tools=tools,
        )
    assert "Invalid toolChoice.name" in str(exc.value)


def test_get_bearer_token_refreshes_custom_credentials():
    from vertexai_shared import gemini

    class Creds:
        valid = False
        token = None

        def refresh(self, request):
            self.valid = True
            self.token = "refreshed"

    assert gemini.get_bearer_token(credentials=Creds()) == "refreshed"


def test_dataiku_tool_outputs_to_gemini_associates_call_id():
    from vertexai_shared import gemini

    tool_calls = [
        {"id": "call_1", "type": "function", "function": {"name": "t", "arguments": "{}"}}
    ]
    contents = gemini.dataiku_tool_outputs_to_gemini(
        query_messages=[
            {
                "role": "tool",
                "toolOutputs": [{"callId": "call_1", "output": "ok"}],
            }
        ],
        prior_tool_calls=tool_calls,
    )
    assert contents[0]["role"] == "user"
    part = contents[0]["parts"][0]["functionResponse"]
    assert part["name"] == "t"
    assert part["response"]["output"] == "ok"


def test_dataiku_tool_outputs_without_prior_calls_uses_call_id_as_name():
    from vertexai_shared import gemini

    contents = gemini.dataiku_tool_outputs_to_gemini(
        query_messages=[
            {
                "role": "tool",
                "toolOutputs": [{"callId": "call_1", "output": "ok"}],
            }
        ],
        prior_tool_calls=[],
    )
    part = contents[0]["parts"][0]["functionResponse"]
    assert part["name"] == "call_1"


def test_invoke_generate_content_raises_on_http_error(monkeypatch):
    from vertexai_shared import gemini

    class BadResp:
        ok = False
        status_code = 401
        text = "nope"

    class Requests:
        def post(self, url, headers=None, json=None, timeout=None):
            return BadResp()

    monkeypatch.setattr(gemini, "_requests_module", lambda: Requests())

    with pytest.raises(gemini.GeminiAPIError) as exc:
        gemini.invoke_generate_content(
            url="u",
            bearer_token="t",
            payload={},
        )
    assert "Vertex generateContent failed" in str(exc.value)
