"""Limited GPT-OSS chat contract; never serialize provider responses or reasoning."""

import json
import math
import secrets

from google.auth.credentials import with_scopes_if_required
from google.auth.transport.requests import AuthorizedSession


class GPTOSSAuthorizedSession(AuthorizedSession):
    """Refresh the inference salt even on Google Auth's recursive 401 replay."""

    def request(self, method, url, *args, **kwargs):
        if method.upper() == "POST" and url.endswith(":predict"):
            data = args[0] if args else kwargs.get("data")
            json_body = data is None and "json" in kwargs
            if json_body:
                # The shared timed PSC transport uses Requests' JSON argument.
                # Copy it so auth refresh replays never mutate the caller's data.
                payload = json.loads(json.dumps(kwargs["json"]))
            else:
                if not isinstance(data, (str, bytes, bytearray)):
                    raise ValueError(
                        "GPT-OSS prediction requires a serialized JSON body"
                    )
                payload = json.loads(data)
            for instance in payload["instances"]:
                instance["cache_salt"] = secrets.token_urlsafe(32)
            if json_body:
                kwargs["json"] = payload
            elif args:
                args = (json.dumps(payload), *args[1:])
            else:
                kwargs["data"] = json.dumps(payload)
        return super().request(method, url, *args, **kwargs)


def build_authorized_session(credentials):
    credentials = with_scopes_if_required(
        credentials, scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    return GPTOSSAuthorizedSession(credentials)


class GPTOSSError(RuntimeError):
    """A provider failure whose message is safe to display in DSS."""


def validate_top_p(value):
    """Normalize the optional vLLM sampling value; zero is not supported."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 < value <= 1
    ):
        raise TypeError(
            "Invalid model setting: top_p must be a finite number in (0, 1] or unset"
        )
    return float(value)


def validate_generation_settings(config):
    max_tokens = config.get("max_tokens")
    if max_tokens is None:
        max_tokens = 1024
    if (
        isinstance(max_tokens, bool)
        or not isinstance(max_tokens, int)
        or max_tokens <= 0
    ):
        raise TypeError("Invalid model setting: max_tokens must be a positive integer")

    temperature = config.get("temperature")
    if temperature is None:
        temperature = 0.0
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature < 0
    ):
        raise TypeError("Invalid model setting: temperature must be finite and >= 0")
    reasoning_effort = config.get("reasoning_effort", "low")
    if reasoning_effort not in ("low", "medium", "high"):
        raise TypeError(
            "Invalid model setting: reasoning_effort must be one of low, medium, or high"
        )
    bypass_prefix_cache = config.get("bypassPrefixCache", True)
    if not isinstance(bypass_prefix_cache, bool):
        raise TypeError("Invalid model setting: bypassPrefixCache must be a boolean")
    return {
        "max_tokens": max_tokens,
        "temperature": float(temperature),
        "reasoning_effort": reasoning_effort,
        "bypassPrefixCache": bypass_prefix_cache,
        # Never promote a persisted visual-only top_p_ui value into inference.
        "top_p": validate_top_p(config.get("top_p")),
    }


def build_chat_instances(
    query,
    settings,
    *,
    max_tokens,
    temperature,
    reasoning_effort="low",
    bypassPrefixCache=True,
    top_p=None,
):
    top_p = validate_top_p(top_p)
    if settings is None:
        settings = {}
    if not isinstance(settings, dict):
        raise TypeError("Invalid completion settings: expected an object")
    for key in ("tools", "functions"):
        if settings.get(key) not in (None, []):
            raise TypeError("GPT-OSS Phase 1 does not support tools")
    for key in ("toolChoice", "tool_choice", "function_call"):
        if settings.get(key) not in (None, "none"):
            raise TypeError("GPT-OSS Phase 1 does not support tool choice")

    messages = query.get("messages") if isinstance(query, dict) else None
    if not isinstance(messages, list) or not messages:
        raise TypeError("Invalid messages: expected a non-empty list")
    normalized = []
    for message in messages:
        if not isinstance(message, dict):
            raise TypeError("Invalid message: expected an object")
        if any(
            message.get(key) not in (None, [])
            for key in ("toolCalls", "tool_calls", "toolOutputs", "function_call")
        ):
            raise TypeError("GPT-OSS Phase 1 does not support tool history")
        role = message.get("role")
        if role not in ("system", "user", "assistant"):
            raise TypeError("GPT-OSS supports only system, user, and assistant roles")
        content = message.get("content")
        if not isinstance(content, str):
            raise TypeError("Only text message content is supported")
        normalized.append({"role": role, "content": content})

    return [
        {
            "@requestFormat": "chatCompletions",
            "messages": normalized,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "reasoning_effort": reasoning_effort,
            **({"top_p": top_p} if top_p is not None else {}),
            **({"cache_salt": secrets.token_urlsafe(32)} if bypassPrefixCache else {}),
        }
    ]


def normalize_response(predictions):
    """Accept a dictionary or a single prediction; whitelist all returned fields.

    Missing usage/counts are omitted; Dataiku token metadata is optional.
    Present counts must be non-negative integers, including valid zero counts.
    Unknown finish reasons fail explicitly rather than reporting false success.
    """
    if isinstance(predictions, list):
        if len(predictions) != 1:
            raise GPTOSSError("Invalid GPT-OSS response: expected one prediction")
        predictions = predictions[0]
    if not isinstance(predictions, dict):
        raise GPTOSSError("Invalid GPT-OSS response: expected a prediction object")
    choices = predictions.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise GPTOSSError("Invalid GPT-OSS response: missing completion choice")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise GPTOSSError("Invalid GPT-OSS response: missing assistant message")
    if any(
        message.get(key) not in (None, []) for key in ("tool_calls", "function_call")
    ):
        raise GPTOSSError("GPT-OSS Phase 1 received an unsupported tool response")
    finish = choice.get("finish_reason")
    if finish not in ("stop", "length", "content_filter"):
        raise GPTOSSError("Invalid GPT-OSS response: unsupported finish reason")
    content = message.get("content")
    if finish == "length" and (
        content is None or (isinstance(content, str) and not content.strip())
    ):
        raise GPTOSSError(
            "GPT-OSS exhausted its generation token budget before producing a final answer. "
            "Reduce reasoning effort or increase the Max output tokens setting."
        )
    if content is None and "content" in message and finish == "content_filter":
        content = ""
    if not isinstance(content, str):
        raise GPTOSSError("Invalid GPT-OSS response: expected final text content")
    if not content.strip() and finish == "stop":
        raise GPTOSSError("Invalid GPT-OSS response: empty final answer")

    usage = predictions.get("usage", {})
    if not isinstance(usage, dict):
        raise GPTOSSError("Invalid GPT-OSS response: expected usage object")
    counts = {}
    for source, target in (
        ("prompt_tokens", "promptTokens"),
        ("completion_tokens", "completionTokens"),
    ):
        if source not in usage:
            continue
        value = usage[source]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise GPTOSSError("Invalid GPT-OSS response: invalid token usage")
        counts[target] = value
    return {"text": content, **counts, "finishReason": finish}
