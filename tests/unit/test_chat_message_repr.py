"""`repr` of a chat message shortens long text without splitting a character."""

import json

import pytest
from agnt5._core import chat

LIMIT = 50


def _message(text: str):
    body = {
        "type": "event_callback",
        "event_id": "E1",
        "event_time": 1,
        "event": {
            "type": "message",
            "channel": "D1",
            "channel_type": "im",
            "user": "U1",
            "text": text,
            "ts": "1.1",
        },
    }
    event = chat.parse_event(
        chat.Platform.slack(), json.dumps(body, ensure_ascii=False).encode()
    )
    return event.message


def _shown(text: str) -> str:
    return repr(_message(text)).partition("content='")[2].removesuffix("')")


@pytest.mark.parametrize("character", ["é", "日", "🙂"])
def test_a_long_message_is_cut_on_a_whole_character(character):
    size = len(character.encode())
    # `inside` bytes of the character come before the limit: none to all of it.
    for inside in range(size + 1):
        start = "x" * (LIMIT - inside)
        kept = start + character if inside == size else start
        assert _shown(f"{start}{character}end") == f"{kept}..."


def test_a_message_within_the_limit_is_shown_whole():
    for text in ["", "hello", "x" * LIMIT, "x" * (LIMIT - 3) + "日"]:
        assert _shown(text) == text
    assert _shown("x" * (LIMIT + 1)) == "x" * LIMIT + "..."
