import json
import uuid


class GeminiAPIError(RuntimeError):
    pass


def _google_auth_transport_requests_module():
    from google.auth.transport import requests

    return requests


def _google_auth_module():
    import google.auth

    return google.auth


def _requests_module():
    import requests

    return requests


_CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


def vertex_api_host_for_location(location: str) -> str:
    location = (location or "").strip()
    if not location:
        raise TypeError("Missing location")
    if location.lower() == "global":
        return "aiplatform.googleapis.com"
    return f"{location}-aiplatform.googleapis.com"


def build_generate_content_url(*, project_id: str, location: str, model_id: str) -> str:
    if not project_id:
        raise TypeError("Missing project_id")
    if not model_id:
        raise TypeError("Missing model_id")
    host = vertex_api_host_for_location(location)

    # Publisher model resource name.
    # Note: model_id should include the version suffix, e.g. "gemini-3.8-flash".
    return (
        f"https://{host}/v1/projects/{project_id}/locations/{location}"
        f"/publishers/google/models/{model_id}:generateContent"
    )


def get_bearer_token(*, credentials) -> str:
    """Return a valid OAuth2 bearer token for Vertex AI REST calls.

    Supports:
    - Explicit google-auth Credentials passed from vertexai_shared.auth.build_credentials
    - ADC discovery when credentials is None
    """

    if credentials is None:
        google_auth = _google_auth_module()
        credentials, _ = google_auth.default(scopes=[_CLOUD_PLATFORM_SCOPE])

    # Ensure the token is fresh.
    if getattr(credentials, "valid", False) and getattr(credentials, "token", None):
        return credentials.token

    auth_requests = _google_auth_transport_requests_module()
    request = auth_requests.Request()
    credentials.refresh(request)

    token = getattr(credentials, "token", None)
    if not token:
        raise GeminiAPIError("Failed to obtain access token")
    return token


_THOUGHT_SIGNATURE_COMPAT_SENTINEL = "skip_thought_signature_validator"


def dataiku_messages_to_gemini(*, messages, thought_signature_compat_mode: bool = False):
    """Translate Dataiku chat messages into Gemini generateContent payload."""

    if messages is None:
        messages = []
    if not isinstance(messages, list):
        raise TypeError("Invalid messages: must be a list")

    system_chunks = []
    contents = []

    pending_tool_turn = None

    def _describe_missing_tool_results(pending):
        missing_call_ids = [
            call_id
            for call_id in pending["call_ids"]
            if call_id not in pending["seen_call_ids"]
        ]
        return (
            f"Missing tool result(s) for assistant tool call turn at "
            f"{pending['path']}: callIds={missing_call_ids}"
        )

    def _flush_pending_tool_turn(*, require_complete: bool = True):
        nonlocal pending_tool_turn
        if pending_tool_turn is None:
            return
        if len(pending_tool_turn["seen_call_ids"]) != len(pending_tool_turn["call_ids"]):
            if require_complete or pending_tool_turn["tool_messages_seen"]:
                raise TypeError(_describe_missing_tool_results(pending_tool_turn))
            pending_tool_turn = None
            return
        contents.append(
            {
                "role": "user",
                "parts": [
                    pending_tool_turn["parts_by_call_id"][call_id]
                    for call_id in pending_tool_turn["call_ids"]
                ],
            }
        )
        pending_tool_turn = None

    def _parse_tool_calls(message_obj: dict, path: str):
        tool_calls = message_obj.get("toolCalls")
        if tool_calls is None:
            return [], []
        if not isinstance(tool_calls, list):
            raise TypeError(f"Invalid {path}.toolCalls: must be a list")

        parts = []
        pending_calls = []
        call_ids = set()
        for i, tool_call in enumerate(tool_calls):
            if not isinstance(tool_call, dict):
                raise TypeError(f"Invalid {path}.toolCalls[{i}]: must be an object")
            if tool_call.get("type") != "function":
                raise TypeError(
                    f"Unsupported tool call type at {path}.toolCalls[{i}]: {tool_call.get('type')}"
                )
            call_id = tool_call.get("id")
            fn = tool_call.get("function") or {}
            name = fn.get("name")
            arguments = fn.get("arguments")
            if not call_id or not isinstance(call_id, str):
                raise TypeError(f"Invalid {path}.toolCalls[{i}].id")
            if not name or not isinstance(name, str):
                raise TypeError(f"Invalid {path}.toolCalls[{i}].function.name")
            if call_id in call_ids:
                raise TypeError(
                    f"Duplicate assistant tool call id at {path}.toolCalls[{i}]: '{call_id}'"
                )
            call_ids.add(call_id)
            if arguments is None:
                arguments = "{}"
            if not isinstance(arguments, str):
                raise TypeError(f"Invalid {path}.toolCalls[{i}].function.arguments")

            # Parse JSON string arguments to an object for Gemini functionCall args.
            try:
                args_obj = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                raise TypeError(
                    f"Invalid JSON in {path}.toolCalls[{i}].function.arguments"
                ) from exc

            function_call_part = {"functionCall": {"name": name, "args": args_obj}}

            # Compatibility mode for Gemini thought-signature replay.
            # Documentation: https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/thinking/thought-signatures
            # When replaying tool calls, only the first parallel tool call should carry a thought signature.
            if thought_signature_compat_mode and i == 0:
                function_call_part["thoughtSignature"] = _THOUGHT_SIGNATURE_COMPAT_SENTINEL

            parts.append(function_call_part)
            pending_calls.append({"call_id": call_id, "name": name})

        return parts, pending_calls

    def _append_tool_outputs(message_obj: dict, path: str):
        nonlocal pending_tool_turn
        if pending_tool_turn is None:
            raise TypeError(
                f"Unmatched tool output at {path}: missing preceding assistant tool call"
            )

        pending_tool_turn["tool_messages_seen"] = True
        tool_outputs = message_obj.get("toolOutputs") or []
        if not isinstance(tool_outputs, list):
            raise TypeError(f"Invalid {path}.toolOutputs: must be a list")

        for i, tool_output in enumerate(tool_outputs):
            output_path = f"{path}.toolOutputs[{i}]"
            if not isinstance(tool_output, dict):
                raise TypeError(f"Invalid {output_path}: each entry must be an object")
            call_id = tool_output.get("callId")
            output = tool_output.get("output")
            if not call_id or not isinstance(call_id, str):
                raise TypeError(f"Invalid {output_path}.callId")
            if output is None:
                output = ""
            if not isinstance(output, str):
                raise TypeError(f"Invalid {output_path}.output: must be a string")

            fn_name = pending_tool_turn["call_id_to_function_name"].get(call_id)
            if not fn_name:
                raise TypeError(
                    f"Unmatched tool output callId '{call_id}' at {output_path}: "
                    f"not part of assistant tool call turn at {pending_tool_turn['path']}"
                )
            if call_id in pending_tool_turn["seen_call_ids"]:
                raise TypeError(
                    f"Duplicate tool output callId '{call_id}' at {output_path}: "
                    f"already provided for assistant tool call turn at {pending_tool_turn['path']}"
                )

            pending_tool_turn["seen_call_ids"].add(call_id)
            pending_tool_turn["parts_by_call_id"][call_id] = {
                "functionResponse": {
                    "name": fn_name,
                    "response": {"output": output, "callId": call_id},
                }
            }

        if len(pending_tool_turn["seen_call_ids"]) == len(pending_tool_turn["call_ids"]):
            _flush_pending_tool_turn()

    for message_index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise TypeError(f"Invalid messages[{message_index}]: must be an object")
        message_path = f"messages[{message_index}]"
        role = (message.get("role") or "").strip()

        if role in {"system", "user", "assistant"}:
            content = message.get("content")
            if content is None:
                content = ""
            if not isinstance(content, str):
                raise TypeError("Only text message content is supported")

        if role == "system":
            _flush_pending_tool_turn()
            if content.strip():
                system_chunks.append(content)
            continue

        if role == "user":
            _flush_pending_tool_turn()
            contents.append({"role": "user", "parts": [{"text": content}]})
            continue

        if role == "assistant":
            _flush_pending_tool_turn()
            tool_call_parts, pending_calls = _parse_tool_calls(message, message_path)
            parts = []
            if content.strip():
                parts.append({"text": content})
            parts.extend(tool_call_parts)
            contents.append({"role": "model", "parts": parts or [{"text": ""}]})
            if pending_calls:
                pending_tool_turn = {
                    "path": message_path,
                    "call_ids": [call["call_id"] for call in pending_calls],
                    "call_id_to_function_name": {
                        call["call_id"]: call["name"] for call in pending_calls
                    },
                    "seen_call_ids": set(),
                    "parts_by_call_id": {},
                    "tool_messages_seen": False,
                }
            continue

        if role == "tool":
            _append_tool_outputs(message, message_path)
            continue

        raise TypeError(f"Unsupported message role: {role}")

    _flush_pending_tool_turn(require_complete=False)

    payload = {"contents": contents}
    if system_chunks:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_chunks)}]}
    return payload


def dataiku_tools_to_gemini(*, tools):
    def _normalize_schema(schema, path: str):
        if schema is None:
            return None
        if not isinstance(schema, dict):
            raise TypeError(f"Invalid JSON schema at {path}: expected object")

        # Vertex Gemini functionDeclarations.parameters does not support every JSON Schema keyword.
        # We keep strict rejection for unknown keywords / structural constructs, but omit a curated
        # set of validation-only constraints that Cobuild may include (and that Vertex may not
        # accept in OpenAPI-like schema objects).
        #
        # Evidence: Vertex AI function calling documentation examples only demonstrate a small
        # subset of schema keywords (not length/item constraints). See:
        # https://cloud.google.com/vertex-ai/generative-ai/docs/multimodal/function-calling
        OMITTABLE_VALIDATION_KEYWORDS = {
            # Strings
            "minLength",
            "maxLength",
            "pattern",
            "format",
            # Arrays
            "minItems",
            "maxItems",
            "uniqueItems",
            # Numbers
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "multipleOf",
            # Objects
            "minProperties",
            "maxProperties",
            # Annotations
            "examples",
        }

        # Drop annotation-only metadata
        out = {}
        for key, value in schema.items():
            if key in {"$schema", "$id"}:
                continue
            if key in OMITTABLE_VALIDATION_KEYWORDS:
                continue
            out[key] = value

        # Normalize JSON Schema `const` to a single-value `enum`.
        # Cobuild may emit `const` and Vertex's tool schema supports `enum`.
        if "const" in out:
            const_value = out.pop("const")
            if isinstance(const_value, (dict, list)):
                raise TypeError(
                    f"Unsupported JSON schema const value type at {path}.const"
                )

            existing_enum = out.get("enum")
            if existing_enum is None:
                out["enum"] = [const_value]
            else:
                if not isinstance(existing_enum, list):
                    raise TypeError(f"Invalid enum at {path}.enum")
                if const_value not in existing_enum:
                    raise TypeError(
                        f"Conflicting const and enum at {path}: const is not in enum"
                    )
                out["enum"] = [const_value]

        # Validate/normalize supported keywords
        supported = {
            "type",
            "description",
            "properties",
            "required",
            "items",
            "enum",
            "additionalProperties",
            "nullable",
            "title",
            "default",
        }

        # Reject unsupported structural/validation keywords explicitly
        for key in list(out.keys()):
            if key.startswith("$") and key not in {"$ref"}:
                raise TypeError(f"Unsupported JSON schema keyword '{key}' at {path}")
            if key not in supported:
                # Allow common harmless annotations? We choose to reject to avoid silent behavior.
                raise TypeError(f"Unsupported JSON schema keyword '{key}' at {path}")

        schema_type = out.get("type")
        if schema_type is None:
            # Default to object if properties exist
            if "properties" in out:
                schema_type = "object"
                out["type"] = "object"
        if isinstance(schema_type, list):
            # Normalize [T, 'null'] -> T with nullable
            non_null = [t for t in schema_type if t != "null"]
            if len(non_null) == 1 and len(non_null) != len(schema_type):
                out["type"] = non_null[0]
                out["nullable"] = True
            else:
                raise TypeError(f"Unsupported JSON schema type union at {path}: {schema_type}")

        if out.get("type") not in {"object", "array", "string", "number", "integer", "boolean", None}:
            raise TypeError(f"Unsupported JSON schema type at {path}: {out.get('type')}")

        if out.get("type") == "object":
            props = out.get("properties") or {}
            if not isinstance(props, dict):
                raise TypeError(f"Invalid properties at {path}.properties")
            normalized_props = {}
            for prop_name, prop_schema in props.items():
                normalized_props[prop_name] = _normalize_schema(
                    prop_schema, f"{path}.properties.{prop_name}"
                )
            if normalized_props:
                out["properties"] = normalized_props

            req = out.get("required")
            if req is not None and not isinstance(req, list):
                raise TypeError(f"Invalid required at {path}.required")

            ap = out.get("additionalProperties")
            if ap is not None and not isinstance(ap, (bool, dict)):
                raise TypeError(
                    f"Invalid additionalProperties at {path}.additionalProperties"
                )
            if isinstance(ap, dict):
                out["additionalProperties"] = _normalize_schema(
                    ap, f"{path}.additionalProperties"
                )

        if out.get("type") == "array":
            items = out.get("items")
            if items is None:
                raise TypeError(f"Missing items for array schema at {path}")
            out["items"] = _normalize_schema(items, f"{path}.items")

        return out

    if tools is None:
        return None
    if not isinstance(tools, list):
        raise TypeError("Invalid tools setting: tools must be a list")

    declarations = []
    for tool in tools:
        if not isinstance(tool, dict):
            raise TypeError("Invalid tools setting: each tool must be an object")
        if tool.get("type") != "function":
            raise TypeError(f"Unsupported tool type: {tool.get('type')}")
        function = tool.get("function")
        if not isinstance(function, dict):
            raise TypeError("Invalid tools setting: function tool is missing function")
        name = function.get("name")
        if not name or not isinstance(name, str):
            raise TypeError("Invalid tools setting: function name must be a string")

        decl = {
            "name": name,
            "description": function.get("description") or "",
        }

        parameters = function.get("parameters")
        if parameters is not None:
            if not isinstance(parameters, dict):
                raise TypeError("Invalid tools setting: parameters must be an object")
            normalized = _normalize_schema(parameters, f"tools[{name}].parameters")
            if normalized.get("type") not in {"object", None}:
                raise TypeError("Invalid tools setting: parameters.type must be 'object'")
            decl["parameters"] = normalized

        declarations.append(decl)

    if not declarations:
        return None

    return [{"functionDeclarations": declarations}]


def dataiku_tool_choice_to_gemini(*, tool_choice, declared_tools):
    """Translate Dataiku toolChoice to Gemini toolConfig.functionCallingConfig.

    Supported Dataiku values (string or object):
    - "auto" -> mode AUTO
    - "none" -> mode NONE
    - "required" / "any" -> mode ANY
    - {"type":"function", "function":{"name":"<tool>"}} -> mode ANY + allowedFunctionNames
    """

    if tool_choice is None:
        return None

    declared_names = set()
    if isinstance(declared_tools, list):
        for tool in declared_tools:
            if not isinstance(tool, dict):
                continue
            if tool.get("type") != "function":
                continue
            fn = tool.get("function") or {}
            name = fn.get("name")
            if isinstance(name, str) and name.strip():
                declared_names.add(name)

    def _require_declared(name: str):
        if not declared_names:
            raise TypeError(
                "toolChoice requires declared tools, but settings['tools'] is empty"
            )
        if name not in declared_names:
            raise TypeError(
                f"Invalid toolChoice tool name '{name}'; not present in declared tools"
            )

    if isinstance(tool_choice, str):
        choice = tool_choice.strip().lower()
        if choice in {"auto"}:
            return {"functionCallingConfig": {"mode": "AUTO"}}
        if choice in {"none"}:
            return {"functionCallingConfig": {"mode": "NONE"}}
        if choice in {"required", "any"}:
            if not declared_names:
                raise TypeError(
                    "toolChoice='required' requires at least one declared tool"
                )
            return {"functionCallingConfig": {"mode": "ANY"}}
        raise TypeError(f"Unsupported toolChoice string value: {tool_choice}")

    if isinstance(tool_choice, dict):
        choice_type = tool_choice.get("type")

        # Dataiku Product compatibility: {"type":"tool_name", "name":"<tool>"}
        if choice_type == "tool_name":
            name = tool_choice.get("name")
            if not isinstance(name, str) or not name.strip():
                raise TypeError("Invalid toolChoice.name")
            name = name.strip()
            _require_declared(name)
            return {
                "functionCallingConfig": {
                    "mode": "ANY",
                    "allowedFunctionNames": [name],
                }
            }

        # OpenAI-style named function: {"type":"function", "function": {"name": "<tool>"}}
        if choice_type != "function":
            raise TypeError("Unsupported toolChoice object: expected type='function' or type='tool_name'")
        fn = tool_choice.get("function")
        if not isinstance(fn, dict):
            raise TypeError("Invalid toolChoice.function: expected object")
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            raise TypeError("Invalid toolChoice.function.name")
        name = name.strip()
        _require_declared(name)
        return {
            "functionCallingConfig": {
                "mode": "ANY",
                "allowedFunctionNames": [name],
            }
        }

    raise TypeError("Unsupported toolChoice: expected string or object")


def dataiku_tool_outputs_to_gemini(*, query_messages, prior_tool_calls):
    """Convert Dataiku tool output messages into Gemini functionResponse parts.

    Dataiku tool outputs are represented as messages with role=="tool" and a
    "toolOutputs" array with {callId, output}.

    Gemini native API typically uses functionResponse parts, but the exact
    call-id roundtrip semantics are not universally documented across all
    Vertex Gemini publisher models.

    This implementation associates responses by name when possible and includes
    the callId in the response payload for traceability.
    """

    if not query_messages:
        return []

    # Build a callId -> name mapping from prior extracted tool calls.
    call_id_to_name = {}
    for tool_call in prior_tool_calls or []:
        if not isinstance(tool_call, dict):
            continue
        call_id = tool_call.get("id")
        fn = (tool_call.get("function") or {}).get("name")
        if call_id and fn:
            call_id_to_name[call_id] = fn

    parts = []
    for message in query_messages:
        if (message.get("role") or "").strip() != "tool":
            continue
        tool_outputs = message.get("toolOutputs") or []
        if not isinstance(tool_outputs, list):
            raise TypeError("Invalid toolOutputs: must be a list")
        for tool_output in tool_outputs:
            if not isinstance(tool_output, dict):
                raise TypeError("Invalid toolOutputs: each entry must be an object")
            call_id = tool_output.get("callId")
            output = tool_output.get("output")
            if not call_id or not isinstance(call_id, str):
                raise TypeError("Invalid toolOutputs: missing callId")
            if output is None:
                output = ""
            if not isinstance(output, str):
                raise TypeError("Invalid toolOutputs: output must be a string")

            name = call_id_to_name.get(call_id)
            if not name:
                # Unverified behavior: Gemini functionResponse requires a name.
                # Fall back to including callId as name to keep association stable.
                name = call_id

            parts.append(
                {
                    "functionResponse": {
                        "name": name,
                        "response": {"output": output, "callId": call_id},
                    }
                }
            )

    if not parts:
        return []

    # Tool responses must come from the "user" role.
    return [{"role": "user", "parts": parts}]


def validate_top_p(value):
    """Normalize an optional Gemini nucleus sampling probability, including zero."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 <= value <= 1
    ):
        raise TypeError(
            "Invalid model setting: top_p must be a finite number in [0, 1] or unset"
        )
    return float(value)


def build_generation_config(*, max_output_tokens: int, temperature: float, top_p=None):
    top_p = validate_top_p(top_p)
    cfg = {}
    if max_output_tokens is not None:
        cfg["maxOutputTokens"] = int(max_output_tokens)
    if temperature is not None:
        cfg["temperature"] = float(temperature)
    return {**cfg, **({"topP": top_p} if top_p is not None else {})}


def invoke_generate_content(*, url: str, bearer_token: str, payload: dict, timeout_s=60):
    headers = {
        "Authorization": f"Bearer {bearer_token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-Goog-Api-Client": "schwab-llm-plugin/vertex-gemini",
    }

    requests = _requests_module()
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
    if getattr(resp, "ok", False):
        out = resp.json()
        if isinstance(out, dict):
            out.setdefault("_diagnostics", {})
            out["_diagnostics"]["http_status"] = getattr(resp, "status_code", None)
        return out

    text = getattr(resp, "text", "")
    status = getattr(resp, "status_code", "unknown")
    raise GeminiAPIError(f"Vertex generateContent failed ({status}): {text}")


def invoke_json(*, url: str, bearer_token: str, payload: dict, timeout_s=60, timeout=None):
    if timeout is not None:
        timeout_s = timeout
    headers = {
        "Authorization": f"Bearer {bearer_token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-Goog-Api-Client": "schwab-llm-plugin/vertex-json",
    }

    requests = _requests_module()
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
    if getattr(resp, "ok", False):
        return resp.json()

    text = getattr(resp, "text", "")
    status = getattr(resp, "status_code", "unknown")
    raise GeminiAPIError(f"Vertex request failed ({status}): {text}")


def build_empty_response_diagnostics(response_json: dict):
    """Build safe diagnostics for unexpected/empty generateContent responses."""

    if not isinstance(response_json, dict):
        return {
            "top_level_keys": [],
            "candidates": 0,
            "finish_reasons": [],
            "prompt_feedback_block_reason": None,
            "text_parts": 0,
            "function_call_parts": 0,
        }

    candidates = response_json.get("candidates") or []
    if not isinstance(candidates, list):
        candidates = []

    finish_reasons = []
    text_parts = 0
    function_call_parts = 0

    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        fr = cand.get("finishReason")
        if fr is not None:
            finish_reasons.append(fr)
        content = cand.get("content") or {}
        parts = content.get("parts") or []
        if not isinstance(parts, list):
            continue
        for part in parts:
            if not isinstance(part, dict):
                continue
            if part.get("text"):
                text_parts += 1
            if part.get("functionCall"):
                function_call_parts += 1

    prompt_feedback = response_json.get("promptFeedback") or {}
    block_reason = None
    if isinstance(prompt_feedback, dict):
        block_reason = prompt_feedback.get("blockReason")

    usage = response_json.get("usageMetadata") or {}
    if not isinstance(usage, dict):
        usage = {}

    def _usage_int(key: str):
        val = usage.get(key)
        if val is None:
            return None
        try:
            return int(val)
        except (TypeError, ValueError):
            return None

    diagnostics = {
        "http_status": (response_json.get("_diagnostics") or {}).get("http_status"),
        "top_level_keys": sorted([k for k in response_json.keys() if not k.startswith("_")]),
        "candidates": len(candidates),
        "finish_reasons": finish_reasons,
        "prompt_feedback_block_reason": block_reason,
        "text_parts": text_parts,
        "function_call_parts": function_call_parts,
        "usage_prompt_token_count": _usage_int("promptTokenCount"),
        "usage_candidates_token_count": _usage_int("candidatesTokenCount"),
        "usage_thoughts_token_count": _usage_int("thoughtsTokenCount"),
        "usage_total_token_count": _usage_int("totalTokenCount"),
    }
    return diagnostics


def parse_generate_content_response(response_json: dict):
    """Parse Gemini generateContent response into (text, tool_calls).

    Tool calls are returned in Dataiku-compatible schema:
      {"id": ..., "type":"function", "function":{"name":..., "arguments":...}}

    Note: Gemini native functionCall parts do not always expose a stable call id.
    We generate one when absent.
    """

    if not isinstance(response_json, dict):
        raise TypeError("Invalid response: expected object")

    candidates = response_json.get("candidates") or []
    if not isinstance(candidates, list):
        candidates = []

    out_text = ""
    tool_calls = []

    for cand in candidates:
        content = (cand or {}).get("content") or {}
        parts = content.get("parts") or []
        if not isinstance(parts, list):
            continue

        for part in parts:
            if not isinstance(part, dict):
                continue
            if "text" in part and part.get("text"):
                out_text += part.get("text") or ""

            function_call = part.get("functionCall")
            if function_call:
                name = function_call.get("name")
                args = function_call.get("args")
                if args is None:
                    args = {}
                if not isinstance(args, (dict, list, str, int, float, bool)):
                    args = str(args)

                try:
                    arguments = args if isinstance(args, str) else json.dumps(args)
                except TypeError:
                    arguments = json.dumps(str(args))

                tool_calls.append(
                    {
                        "id": function_call.get("id") or f"call_{uuid.uuid4().hex}",
                        "type": "function",
                        "function": {"name": name, "arguments": arguments or "{}"},
                    }
                )

    return out_text, tool_calls


def parse_or_raise_empty(response_json: dict):
    """Parse response and raise a diagnostic error if it is empty."""

    text, tool_calls = parse_generate_content_response(response_json)
    if (text is not None and str(text).strip()) or tool_calls:
        return text, tool_calls

    diag = build_empty_response_diagnostics(response_json)
    raise GeminiAPIError(
        "Empty Vertex generateContent response (no text parts, no function calls). "
        f"Diagnostics: {json.dumps(diag, sort_keys=True)}"
    )


def extract_usage_metadata(response_json: dict):
    """Extract token counts from Vertex AI usageMetadata."""

    if not isinstance(response_json, dict):
        return {"promptTokens": 0, "completionTokens": 0}

    usage = response_json.get("usageMetadata") or {}
    if not isinstance(usage, dict):
        return {"promptTokens": 0, "completionTokens": 0}

    def _to_int(value):
        try:
            if value is None:
                return 0
            return int(value)
        except (TypeError, ValueError):
            return 0

    return {
        "promptTokens": _to_int(usage.get("promptTokenCount")),
        "completionTokens": _to_int(usage.get("candidatesTokenCount")),
    }


def extract_finish_reason(response_json: dict, *, has_tool_calls: bool):
    """Map Vertex finish reasons to Dataiku finishReason."""

    if has_tool_calls:
        return "tool_calls"

    if not isinstance(response_json, dict):
        return "stop"

    candidates = response_json.get("candidates") or []
    finish = None
    if isinstance(candidates, list) and candidates:
        finish = (candidates[0] or {}).get("finishReason")

    finish = (finish or "").strip().upper()
    if finish == "MAX_TOKENS":
        return "length"
    if finish in {"SAFETY", "RECITATION"}:
        return "content_filter"
    return "stop"
