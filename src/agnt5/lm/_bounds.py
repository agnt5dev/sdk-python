"""The most one model call can cost, as a run's cost cap reserves it.

A run with a cost cap reserves each model call before it runs, from the
output-token limit the call sends and the size of what it sends. The worker
reports both on the call's begin, and the runtime refuses a call whose
reservation would pass the cap.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from ..activation import ModelCallBounds
from .types import GenerateRequest, TextPart

try:
    from .._core import default_max_output_tokens as _native_default_max_output_tokens
except ImportError:  # pragma: no cover - only without the native extension
    _native_default_max_output_tokens = None


def default_max_output_tokens(provider: str, model: str) -> Optional[int]:
    """The output-token limit sdk-core sends when the caller sets none, or
    None where it leaves the limit to the provider (OpenAI, Google)."""
    if _native_default_max_output_tokens is None or not provider or not model:
        return None
    value = _native_default_max_output_tokens(provider, model)
    return int(value) if value is not None else None


def call_max_output_tokens(provider: str, model: str, max_tokens: Optional[int]) -> int:
    """The output-token limit a call will send: the caller's, else sdk-core's
    default for the model, else 0, which leaves it to the provider."""
    if max_tokens is not None:
        return max(int(max_tokens), 0)
    return default_max_output_tokens(provider, model) or 0


def _utf8_len(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    return len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8"))


def _content_bytes(content: Any) -> int:
    if not isinstance(content, (list, tuple)):
        return _utf8_len(content)
    total = 0
    for part in content:
        if isinstance(part, TextPart):
            total += _utf8_len(part.text)
        elif isinstance(part, dict) and part.get("type") == "text":
            total += _utf8_len(part.get("text"))
        # A file's tokens don't follow its bytes: base64 of an image would
        # reserve far more than the provider bills. The runtime's check
        # after the call catches a file that costs more than its reservation.
    return total


def input_bytes(request: GenerateRequest) -> int:
    """UTF-8 bytes of the text a call sends: the system prompt, the messages
    and their tool calls, the tool schemas and the response schema. A token
    is at least one byte of text, so this bounds the input tokens."""
    total = _utf8_len(request.system_prompt)
    for message in request.messages:
        total += _content_bytes(message.content)
        total += _utf8_len(message.tool_calls)
        total += _utf8_len(message.tool_call_id)
    for tool in request.tools:
        total += _utf8_len(
            {"name": tool.name, "description": tool.description, "parameters": tool.parameters}
        )
    total += _utf8_len(request.response_schema)
    return total


def model_call_bounds(request: GenerateRequest, provider: str) -> ModelCallBounds:
    """The bounds a model call's begin carries. ``provider`` and the model
    are the ones its usage is reported under, so the runtime prices the
    reservation and the booking alike."""
    return ModelCallBounds(
        provider=provider,
        model=request.model,
        max_output_tokens=call_max_output_tokens(
            provider, request.model, request.config.max_tokens
        ),
        input_bytes=input_bytes(request),
    )
