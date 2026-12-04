"""File parts in model calls: TextPart, FilePart and the media errors.

The provider request shapes and capability rules are sdk-core's, tested
there against the shared fixture in ``tests/fixtures/lm/media_requests.json``.
These tests cover what the Python SDK adds: the types, how they reach the
native layer, and the errors they raise. The tests that call lm.generate run the
built extension, so a file part goes through the real binding and the core's
checks; none of them reaches a real provider.
"""

from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import agnt5
from agnt5 import lm
from agnt5.exceptions import (
    AGNT5Error,
    FileTooLargeError,
    InvalidDataContentError,
    UnsupportedFunctionalityError,
)
from agnt5.lm import FilePart, GenerateRequest, LMClient, Message, MessageRole, TextPart
from agnt5.lm.client import _model_activation_input, _model_started_input

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "lm"
MEDIA_REQUESTS = FIXTURES / "media_requests.json"
# sdk-core's copy, present when this repository is checked out beside it.
CORE_MEDIA_REQUESTS = (
    Path(__file__).resolve().parents[2].parent
    / "sdk-core"
    / "test-fixtures"
    / "lm"
    / "media_requests.json"
)

PNG = b"\x89PNG\r\n\x1a\n"
PDF = b"%PDF-"

ERROR_TYPES = {
    "invalid_data_content": InvalidDataContentError,
    "unsupported_functionality": UnsupportedFunctionalityError,
    "file_too_large": FileTooLargeError,
}

# The fixture's provider names, as the model prefix lm.generate takes.
PROVIDER_PREFIX = {
    "openai_responses": "openai",
    "openai_chat": "openai",
    "anthropic": "anthropic",
    "google": "google",
    "unsupported": "mistral",
}


def _cases() -> list[dict]:
    return json.loads(MEDIA_REQUESTS.read_text())["cases"]


@pytest.fixture
def mock_rust_lm():
    response = MagicMock()
    response.content = "ok"
    response.usage = MagicMock(prompt_tokens=1, completion_tokens=1, total_tokens=2)
    response.object = None
    response.tool_calls = None
    response.citations = []
    with patch("agnt5.lm.client.RustLanguageModel") as rust_class:
        instance = MagicMock()
        instance.generate = AsyncMock(return_value=response)
        rust_class.return_value = instance
        yield instance


@pytest.fixture
def provider_keys(monkeypatch):
    """Keys the providers need to start. No request may reach a provider:
    every call here fails in the core's checks first, and the base URLs point
    nowhere in case one doesn't."""
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "MISTRAL_API_KEY"):
        monkeypatch.setenv(name, "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("GOOGLE_BASE_URL", "http://127.0.0.1:9")


# --- Types and exports -------------------------------------------------------


def test_parts_are_exported_from_agnt5_and_agnt5_lm():
    assert agnt5.TextPart is lm.TextPart is TextPart
    assert agnt5.FilePart is lm.FilePart is FilePart
    assert "Content" in lm.__all__
    for name in ("TextPart", "FilePart"):
        assert name in agnt5.__all__ and name in lm.__all__


def test_parts_follow_the_ai_sdk_shape():
    text = TextPart("hello")
    file = FilePart(PNG, "image/png", filename="shot.png")

    assert (text.type, text.text) == ("text", "hello")
    assert (file.type, file.data, file.media_type, file.filename) == (
        "file",
        PNG,
        "image/png",
        "shot.png",
    )
    assert FilePart("aGk=", "text/plain").filename is None
    with pytest.raises(AttributeError):
        text.text = "changed"  # type: ignore[misc]


def test_errors_carry_code_retryable_and_fields():
    for error_type, code in (
        (InvalidDataContentError, "invalid_data_content"),
        (UnsupportedFunctionalityError, "unsupported_functionality"),
        (FileTooLargeError, "file_too_large"),
    ):
        assert issubclass(error_type, AGNT5Error)
        assert error_type.code == code
        assert error_type.retryable is False
        assert getattr(agnt5, error_type.__name__) is error_type

    error = UnsupportedFunctionalityError(
        "no", functionality="image/png input", provider="Mistral", model=None
    )
    assert (error.functionality, error.provider, error.model, error.tool_name) == (
        "image/png input",
        "Mistral",
        None,
        None,
    )


def test_message_user_takes_content_and_keeps_strings_unchanged():
    assert Message.user("hi").content == "hi"
    parts = (TextPart("look"), FilePart(PNG, "image/png"))
    message = Message.user(parts)
    assert message.content == list(parts)
    assert Message.assistant([TextPart("seen")]).content == [TextPart("seen")]
    assert Message.assistant().content == ""


# --- What reaches the native layer --------------------------------------------


@pytest.mark.asyncio
async def test_parts_reach_the_native_layer_as_dicts_with_raw_bytes(mock_rust_lm):
    await lm.generate(
        model="anthropic/claude-sonnet-5-5",
        prompt=[
            TextPart("Compare these."),
            FilePart(PNG, "image/png"),
            FilePart(bytearray(PDF), "application/pdf", filename="spec.pdf"),
        ],
    )

    prompt = mock_rust_lm.generate.call_args.kwargs["prompt"]
    assert prompt == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare these."},
                {"type": "file", "data": PNG, "mediaType": "image/png"},
                {
                    "type": "file",
                    "data": PDF,
                    "mediaType": "application/pdf",
                    "filename": "spec.pdf",
                },
            ],
        }
    ]
    # Bytes, not base64 text: no encode and decode on the way to the core.
    assert type(prompt[0]["content"][2]["data"]) is bytes


@pytest.mark.asyncio
async def test_message_dicts_take_parts_and_serialized_part_dicts(mock_rust_lm):
    serialized = {"type": "file", "data": "iVBORw0KGgo=", "mediaType": "image/png"}
    await lm.generate(
        model="openai/gpt-5",
        messages=[
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": [TextPart("What is this?"), serialized]},
        ],
    )

    prompt = mock_rust_lm.generate.call_args.kwargs["prompt"]
    assert prompt == [
        {"role": "system", "content": "Be brief."},
        {
            "role": "user",
            "content": [{"type": "text", "text": "What is this?"}, serialized],
        },
    ]


@pytest.mark.asyncio
async def test_string_prompts_are_sent_exactly_as_before(mock_rust_lm):
    await lm.generate(model="openai/gpt-5", prompt="Hello")
    assert mock_rust_lm.generate.call_args.kwargs["prompt"] == [
        {"role": "user", "content": "Hello"}
    ]


def test_string_messages_keep_their_record_and_display_form():
    request = GenerateRequest(model="openai/gpt-5", messages=[Message.user("Hello")])
    assert _model_activation_input(request)["messages"][0]["content"] == "Hello"
    assert _model_started_input(request)["messages"][0]["content"] == "Hello"


def test_file_bytes_are_recorded_as_base64_and_shown_without_bytes():
    request = GenerateRequest(
        model="openai/gpt-5",
        messages=[Message.user([TextPart("Look"), FilePart(PNG, "image/png", filename="a.png")])],
    )

    recorded = _model_activation_input(request)["messages"][0]["content"]
    assert recorded == [
        {"type": "text", "text": "Look"},
        {
            "type": "file",
            "data": base64.b64encode(PNG).decode("ascii"),
            "mediaType": "image/png",
            "filename": "a.png",
        },
    ]

    shown = _model_started_input(request)["messages"][0]["content"]
    assert shown == [
        {"type": "text", "text": "Look"},
        {"type": "file", "mediaType": "image/png", "size": len(PNG), "filename": "a.png"},
    ]
    json.dumps(shown)  # A trace payload must serialize.


# --- Through the native binding and the core's checks ---------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [case for case in _cases() if case.get("expect_error")],
    ids=lambda case: case["name"],
)
async def test_fixture_errors_raise_before_any_provider_call(case, provider_keys):
    message = case["message"]
    model = f"{PROVIDER_PREFIX[case['provider']]}/{case['model']}"
    expected = ERROR_TYPES[case["expect_error"]]

    with pytest.raises(expected) as raised:
        await lm.generate(
            model=model,
            messages=[{"role": message["role"], "content": message["parts"]}],
        )

    assert raised.value.code == case["expect_error"]
    assert raised.value.retryable is False
    if isinstance(raised.value, UnsupportedFunctionalityError):
        assert raised.value.functionality
        assert raised.value.provider


@pytest.mark.asyncio
async def test_stream_raises_the_same_errors(provider_keys):
    with pytest.raises(UnsupportedFunctionalityError) as raised:
        async for _ in lm.stream(
            model="mistral/mistral-large",
            prompt=[TextPart("Describe."), FilePart(PNG, "image/png")],
        ):
            pass
    assert raised.value.functionality == "image/png input"


@pytest.mark.asyncio
async def test_unsupported_model_names_the_model(provider_keys):
    with pytest.raises(UnsupportedFunctionalityError) as raised:
        await lm.generate(
            model="anthropic/claude-sonnet-4-6",
            prompt=[TextPart("Transcribe."), FilePart(b"RIFF", "audio/wav")],
        )
    assert raised.value.functionality == "audio/wav input"
    assert raised.value.model == "anthropic/claude-sonnet-4-6"
    assert raised.value.tool_name is None


@pytest.mark.asyncio
async def test_bare_string_in_a_content_list_is_invalid_data_content(provider_keys):
    with pytest.raises(InvalidDataContentError) as raised:
        await lm.generate(
            model="openai/gpt-5", prompt=["Describe this", FilePart(PNG, "image/png")]
        )
    assert raised.value.content == "Describe this"


@pytest.mark.asyncio
async def test_url_data_is_not_supported_yet(provider_keys):
    with pytest.raises(UnsupportedFunctionalityError) as raised:
        await lm.generate(
            model="openai/gpt-5",
            prompt=[FilePart("https://example.com/cat.png", "image/png")],
        )
    assert "URL" in raised.value.functionality


@pytest.mark.asyncio
async def test_file_over_the_per_file_limit_raises_file_too_large(provider_keys):
    limit = 20 * 1024 * 1024
    with pytest.raises(FileTooLargeError) as raised:
        await lm.generate(
            model="anthropic/claude-sonnet-4-6",
            prompt=[FilePart(bytes(limit + 1), "image/png")],
        )
    assert (raised.value.limit, raised.value.limit_bytes, raised.value.size_bytes) == (
        "per-file",
        limit,
        limit + 1,
    )


class _RecordingGemini(BaseHTTPRequestHandler):
    bodies: list = []

    def do_POST(self):  # noqa: N802 (the stdlib's name)
        length = int(self.headers.get("Content-Length", 0))
        type(self).bodies.append(json.loads(self.rfile.read(length)))
        reply = json.dumps(
            {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "ok"}]},
                        "finishReason": "STOP",
                    }
                ]
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args):
        pass


@pytest.mark.asyncio
async def test_python_parts_with_bytes_send_the_fixture_request(monkeypatch):
    """Python's TextPart and FilePart, with raw bytes, become the same Gemini
    request the shared fixture gives for the base64 form."""
    case = next(case for case in _cases() if case["name"] == "google_text_image_pdf")
    parts = []
    for part in case["message"]["parts"]:
        if part["type"] == "text":
            parts.append(TextPart(part["text"]))
        else:
            parts.append(
                FilePart(base64.b64decode(part["data"]), part["mediaType"], part.get("filename"))
            )

    _RecordingGemini.bodies = []
    server = HTTPServer(("127.0.0.1", 0), _RecordingGemini)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        monkeypatch.setenv("GOOGLE_BASE_URL", f"http://127.0.0.1:{server.server_port}")
        response = await lm.generate(model=f"google/{case['model']}", prompt=parts)
    finally:
        server.shutdown()
        thread.join()

    assert response.text == "ok"
    assert len(_RecordingGemini.bodies) == 1
    assert _RecordingGemini.bodies[0]["contents"] == [case["expect"]]


# --- The shared fixture ----------------------------------------------------------


def test_vendored_fixture_matches_sdk_core():
    if not CORE_MEDIA_REQUESTS.exists():
        pytest.skip("sdk-core is not checked out beside this repository")
    assert MEDIA_REQUESTS.read_bytes() == CORE_MEDIA_REQUESTS.read_bytes()


def test_message_role_of_a_file_part_prompt_is_user():
    assert Message.user([FilePart(PNG, "image/png")]).role is MessageRole.USER


def test_lm_client_builds_part_dicts():
    with patch("agnt5.lm.client.RustLanguageModel"):
        client = LMClient(provider="openai")
    request = GenerateRequest(
        model="openai/gpt-5",
        messages=[Message.user([FilePart("aGk=", "text/plain", filename="hi.txt")])],
    )
    assert client._build_prompt_messages(request) == [
        {
            "role": "user",
            "content": [
                {"type": "file", "data": "aGk=", "mediaType": "text/plain", "filename": "hi.txt"}
            ],
        }
    ]
