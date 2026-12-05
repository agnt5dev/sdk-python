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
import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import agnt5
from agnt5 import lm
from agnt5.activation import (
    ActivationClient,
    ActivationCompletionReceipt,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationFailureReceipt,
    activation_id,
)
from agnt5.context import Context, set_current_context
from agnt5.exceptions import (
    AGNT5Error,
    FileTooLargeError,
    InvalidDataContentError,
    UnsupportedFunctionalityError,
)
from agnt5.lm import (
    FilePart,
    GenerateRequest,
    GenerationConfig,
    LMClient,
    Message,
    MessageRole,
    TextPart,
)
from agnt5.lm.client import _model_activation_input, _model_started_input
from agnt5.memoization import MemoizationManager

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "lm"
# Vendored from agnt5dev/sdk-core test-fixtures/lm/ at 161fd4e3fac1f938e149089c8c6d361f82fd659f.
# Re-copy them when the sdk-core pin in Cargo.toml moves.
MEDIA_REQUESTS = FIXTURES / "media_requests.json"
# sdk-core's copy, present when this repository is checked out beside it, as
# in the monorepo's sdk/ directory. Standalone CI has no sibling, so the
# equality test skips there.
CORE_MEDIA_REQUESTS = (
    Path(__file__).resolve().parents[2].parent
    / "sdk-core"
    / "test-fixtures"
    / "lm"
    / "media_requests.json"
)

PNG = b"\x89PNG\r\n\x1a\n"
# Nothing listens on the discard port, so a request that slips past the
# core's checks fails to connect instead of reaching a real API.
DEAD_URL = "http://127.0.0.1:9"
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
    for name in ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL", "GOOGLE_BASE_URL", "MISTRAL_BASE_URL"):
        monkeypatch.setenv(name, DEAD_URL)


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


def test_file_parts_are_recorded_by_digest_and_shown_without_bytes():
    request = GenerateRequest(
        model="openai/gpt-5",
        messages=[
            Message.user(
                [
                    TextPart("Look"),
                    FilePart(PNG, "Image/PNG; charset=binary", filename="a.png"),
                    FilePart(base64.b64encode(PDF).decode(), "application/pdf"),
                ]
            )
        ],
    )

    recorded = _model_activation_input(request)["messages"][0]["content"]
    assert recorded == [
        {"type": "text", "text": "Look"},
        {
            "type": "file",
            "mediaType": "image/png",
            "sha256": hashlib.sha256(PNG).hexdigest(),
            "size": len(PNG),
            "filename": "a.png",
        },
        {
            "type": "file",
            "mediaType": "application/pdf",
            "sha256": hashlib.sha256(PDF).hexdigest(),
            "size": len(PDF),
        },
    ]

    shown = _model_started_input(request)["messages"][0]["content"]
    assert shown == [
        {"type": "text", "text": "Look"},
        {"type": "file", "mediaType": "image/png", "size": len(PNG), "filename": "a.png"},
        {"type": "file", "mediaType": "application/pdf", "size": len(PDF)},
    ]
    json.dumps(shown)  # A trace payload must serialize.


def _record(content) -> list:
    request = GenerateRequest(model="openai/gpt-5", messages=[Message.user(content)])
    return _model_activation_input(request)["messages"][0]["content"]


def test_every_form_of_the_same_file_has_one_canonical_form():
    encoded = base64.b64encode(PNG).decode()
    forms = [
        FilePart(PNG, "image/png"),
        FilePart(bytearray(PNG), "image/png"),
        FilePart(memoryview(PNG), "image/png"),
        FilePart(encoded, "image/png"),
        FilePart(f"data:image/png;base64,{encoded}", "image/png"),
        FilePart(f"data:image/png;base64,{encoded}", ""),
        {"type": "file", "data": PNG, "mediaType": "IMAGE/PNG"},
    ]
    records = [_record([form]) for form in forms]
    assert all(record == records[0] for record in records)
    assert "data" not in records[0][0]


def test_media_type_aliases_are_normalized_as_in_sdk_core():
    for alias, name in (
        ("image/jpg", "image/jpeg"),
        ("audio/mp3", "audio/mpeg"),
        ("audio/x-wav", "audio/wav"),
    ):
        assert _record([FilePart(PNG, alias)])[0]["mediaType"] == name


def test_memo_key_hashes_parts_canonically_and_strings_as_before():
    def key(messages):
        return MemoizationManager(MagicMock())._content_hash(
            {"model": "m", "messages": messages, "temperature": None, "max_tokens": None}
        )

    manager = MemoizationManager(MagicMock())
    _, text_hash = manager.lm_call_key("m", [Message.user("Hello")], {})
    # A string hashes exactly as it did before parts existed.
    assert text_hash == key([{"role": "user", "content": "Hello"}])

    _, from_bytes = MemoizationManager(MagicMock()).lm_call_key(
        "m", [Message.user([FilePart(memoryview(PNG), "image/png")])], {}
    )
    _, from_base64 = MemoizationManager(MagicMock()).lm_call_key(
        "m", [Message.user([FilePart(base64.b64encode(PNG).decode(), "image/png")])], {}
    )
    # A memoryview's repr holds its address, so a repr-based key changed on
    # every run; the canonical form doesn't.
    assert from_bytes == from_base64
    assert from_bytes == key(
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file",
                        "mediaType": "image/png",
                        "sha256": hashlib.sha256(PNG).hexdigest(),
                        "size": len(PNG),
                    }
                ],
            }
        ]
    )


def test_single_part_is_content_and_bytes_are_not():
    assert Message.user(FilePart(PNG, "image/png")).content == [FilePart(PNG, "image/png")]
    assert Message.assistant(TextPart("ok")).content == [TextPart("ok")]
    for value in (b"hi", bytearray(b"hi")):
        with pytest.raises(InvalidDataContentError) as raised:
            Message.user(value)
        assert raised.value.content == value


def test_memo_key_tells_files_apart_whatever_base64_alphabet_they_use():
    def file_key(data):
        return MemoizationManager(MagicMock()).lm_call_key(
            "m", [Message.user([FilePart(data, "image/png")])], {}
        )[1]

    raw = b"abc\xfb\xef\xbe"
    # URL-safe base64 of raw. A lenient decoder drops the "-" characters,
    # reads b"abc", and gives two different files one key.
    assert file_key("YWJj----") == file_key(raw)
    assert file_key("YWJj----") != file_key(b"abc")
    assert file_key(base64.urlsafe_b64encode(PNG).decode()) == file_key(PNG)
    # Neither form decodes to bytes, so neither may share a key with a file.
    assert file_key("YWJj+-") != file_key(b"abc")
    assert file_key("YWI=") != file_key("YWJ=")


def test_memo_key_of_a_refused_file_matches_no_accepted_file():
    def file_key(data, media_type):
        return MemoizationManager(MagicMock()).lm_call_key(
            "m", [Message.user([FilePart(data, media_type)])], {}
        )[1]

    png = b"\x89PNG\r\n\x1a\n"
    # The call refuses a data URL naming another media type, so it must not
    # replay the answer for the same bytes sent as JPEG.
    assert file_key("data:image/png;base64,iVBORw0KGgo=", "image/jpeg") != file_key(
        png, "image/jpeg"
    )
    assert file_key("data:image/png;base64,iVBORw0KGgo=", "image/png") == file_key(png, "image/png")
    assert file_key("data:image/jpg;base64,iVBORw0KGgo=", "image/jpeg") == file_key(
        png, "image/jpeg"
    )
    # Data that doesn't decode keys apart from an empty file.
    assert file_key("not base64!", "image/png") != file_key(b"", "image/png")


@pytest.mark.asyncio
async def test_single_file_part_as_prompt(mock_rust_lm):
    await lm.generate(model="openai/gpt-5", prompt=FilePart(PNG, "image/png"))
    assert mock_rust_lm.generate.call_args.kwargs["prompt"] == [
        {"role": "user", "content": [{"type": "file", "data": PNG, "mediaType": "image/png"}]}
    ]


@pytest.mark.asyncio
async def test_dict_parts_with_bytearray_data_are_sent_as_bytes(mock_rust_lm):
    await lm.generate(
        model="openai/gpt-5",
        prompt=[{"type": "file", "data": bytearray(PNG), "mediaType": "image/png"}],
    )
    sent = mock_rust_lm.generate.call_args.kwargs["prompt"][0]["content"][0]
    assert type(sent["data"]) is bytes and sent["data"] == PNG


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
async def test_unreadable_string_data_carries_the_part(provider_keys):
    part = {"type": "file", "data": "data:image/gif;base64,R0lGOD", "mediaType": "image/png"}
    with pytest.raises(InvalidDataContentError) as raised:
        await lm.generate(model="openai/gpt-5", prompt=[part])
    assert raised.value.content == part


@pytest.mark.asyncio
async def test_native_layer_reads_bytearray_data_in_a_dict_part(provider_keys):
    from agnt5._core import check_prompt

    # Passes the reader; only an unreadable part would raise.
    check_prompt(
        [
            {
                "role": "user",
                "content": [{"type": "file", "data": bytearray(PNG), "mediaType": "image/png"}],
            }
        ]
    )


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


@pytest.mark.asyncio
async def test_files_over_the_per_call_limit_raise_file_too_large(provider_keys):
    file_size = 18 * 1024 * 1024  # under the per-file limit; three are over 50 MiB
    with pytest.raises(FileTooLargeError) as raised:
        await lm.generate(
            model="anthropic/claude-sonnet-4-6",
            prompt=[FilePart(bytes(file_size), "image/png") for _ in range(3)],
        )
    assert (raised.value.limit, raised.value.limit_bytes, raised.value.size_bytes) == (
        "per-call",
        50 * 1024 * 1024,
        3 * file_size,
    )


_REPLIES = {
    # Anthropic Messages
    "/messages": {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    },
    # OpenAI Responses
    "/responses": {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": "gpt-5",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    },
    # OpenAI Chat Completions
    "/chat/completions": {
        "id": "chat_1",
        "object": "chat.completion",
        "model": "gpt-4o",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    },
    # Gemini
    ":generateContent": {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}
        ]
    },
}


class _Recorder(BaseHTTPRequestHandler):
    """Records each request body and answers as the provider would."""

    bodies: list = []

    def do_POST(self):  # noqa: N802 (the stdlib's name)
        length = int(self.headers.get("Content-Length", 0))
        type(self).bodies.append(json.loads(self.rfile.read(length)))
        path = self.path.split("?", 1)[0]
        body = next(reply for suffix, reply in _REPLIES.items() if path.endswith(suffix))
        reply = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args):
        pass


@pytest.fixture
def recorder(monkeypatch):
    """A local stand-in for every provider, recording request bodies."""
    _Recorder.bodies = []
    server = HTTPServer(("127.0.0.1", 0), _Recorder)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(name, "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", f"{url}/v1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    monkeypatch.setenv("GOOGLE_BASE_URL", url)
    try:
        yield _Recorder.bodies
    finally:
        server.shutdown()
        thread.join()


@pytest.mark.asyncio
async def test_python_parts_with_bytes_send_the_fixture_request(recorder):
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

    response = await lm.generate(model=f"google/{case['model']}", prompt=parts)

    assert response.text == "ok"
    assert len(recorder) == 1
    assert recorder[0]["contents"] == [case["expect"]]


def _conversation(text) -> list:
    """System, user, assistant tool call and tool result messages, with
    ``text`` building each message's content from its words."""
    return [
        Message(role=MessageRole.SYSTEM, content=text("Be brief.", "Answer in English.")),
        Message.user("What's the weather in Paris?"),
        Message.assistant(
            text("Let me look.", "One moment."),
            tool_calls=[{"id": "call_1", "name": "weather", "arguments": '{"city":"Paris"}'}],
        ),
        Message(role=MessageRole.USER, content=text("Sunny,", "21C"), tool_call_id="call_1"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        "anthropic/claude-sonnet-4-6",
        "google/gemini-2.5-flash",
        "openai/gpt-5",
    ],
)
async def test_text_parts_send_what_the_joined_string_sends(model, recorder):
    """Text-only parts in a system message, an assistant tool call turn and
    a tool result reach the provider as the same request a string does, so
    no role drops them."""
    provider = model.split("/", 1)[0]
    client = LMClient(provider=provider)
    tools = [lm.ToolDefinition(name="weather", parameters={"type": "object", "properties": {}})]

    as_string = _conversation(lambda *words: "\n".join(words))
    as_parts = _conversation(lambda *words: [TextPart(word) for word in words])
    for messages in (as_string, as_parts):
        await client.generate(GenerateRequest(model=model, messages=messages, tools=tools))

    assert len(recorder) == 2
    assert recorder[1] == recorder[0]
    sent = json.dumps(recorder[1])
    for word in ("Answer in English.", "One moment.", "21C"):
        assert word in sent


# --- Durable model calls -----------------------------------------------------------


class _Transport:
    def __init__(self):
        self.begin_requests = []
        self.fail_requests = []

    async def begin(self, request):
        self.begin_requests.append(request)
        return ActivationDecision(
            kind=ActivationDecisionKind.EXECUTE,
            activation_id=activation_id(
                request.project_id,
                request.run_id,
                request.parent_activation_id,
                request.kind,
                request.stable_key,
            ),
            attempt=1,
            accepted_journal_offset=7,
            fence_token=b"fence",
            replay_output=None,
        )

    async def complete(self, **request):
        return ActivationCompletionReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=8,
        )

    async def fail(self, **request):
        self.fail_requests.append(request)
        return ActivationFailureReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=8,
            status="FAILED",
        )


@pytest.fixture
def durable_context():
    transport = _Transport()
    ctx = Context(
        run_id="run-1",
        correlation_id="cid-1",
        parent_correlation_id="",
        trace_metadata={
            "durable_activation_v1": "true",
            "project_id": "project-1",
            "component_name": "reviewer",
            "worker_session_id": "worker-session-1",
            "run_authority": "run-authority-1",
            "lease_authority": "lease-authority-1",
            "activation_definition_version": "v1",
            "activation_artifact_sha256": "00" * 32,
            "activation_definition_config": '["object",[]]',
        },
    )
    ctx._activation_client = ActivationClient(transport)
    token = set_current_context(ctx)
    try:
        yield transport
    finally:
        token.var.reset(token)


def _durable_request(content) -> GenerateRequest:
    return GenerateRequest(
        model="mistral/mistral-large",
        messages=[Message.user(content)],
        config=GenerationConfig(recovery_policy="idempotent_retry"),
    )


@pytest.mark.asyncio
async def test_durable_refusal_is_not_retryable_and_keeps_its_fields(
    provider_keys, durable_context
):
    with pytest.raises(UnsupportedFunctionalityError):
        await LMClient(provider="mistral").generate(
            _durable_request([TextPart("Describe."), FilePart(PNG, "image/png")])
        )

    failed = durable_context.fail_requests[0]
    assert failed["retryable"] is False
    data = json.loads(failed["error_data"])
    assert data["code"] == "unsupported_functionality"
    assert data["functionality"] == "image/png input"
    # The test points Mistral at another URL, so the core names it by kind.
    assert data["provider"] in {"mistral", "openai-compatible"}


@pytest.mark.asyncio
async def test_durable_stream_refusal_is_not_retryable(provider_keys, durable_context):
    with pytest.raises(UnsupportedFunctionalityError):
        async for _ in LMClient(provider="mistral").stream(
            _durable_request([TextPart("Describe."), FilePart(PNG, "image/png")])
        ):
            pass

    failed = durable_context.fail_requests[0]
    assert failed["retryable"] is False
    assert json.loads(failed["error_data"])["code"] == "unsupported_functionality"


@pytest.mark.asyncio
async def test_unreadable_parts_fail_before_a_durable_activation_begins(
    provider_keys, durable_context
):
    with pytest.raises(InvalidDataContentError):
        await LMClient(provider="mistral").generate(
            _durable_request(["a bare string", FilePart(PNG, "image/png")])
        )
    with pytest.raises(InvalidDataContentError):
        await LMClient(provider="mistral").generate(
            _durable_request([FilePart("not base64!", "image/png")])
        )
    assert durable_context.begin_requests == []
    assert durable_context.fail_requests == []


# --- The shared fixture ----------------------------------------------------------


@pytest.mark.parametrize("name", ["media_requests.json", "media_caps.json"])
def test_vendored_fixtures_match_sdk_core(name):
    core_copy = CORE_MEDIA_REQUESTS.parent / name
    if not core_copy.exists():
        pytest.skip("sdk-core is not checked out beside this repository")
    assert (FIXTURES / name).read_bytes() == core_copy.read_bytes()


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
