"""The customer's backend lists, retries and discards an instance's dead-lettered
events through ``dead_letters`` on ``client.agent(name).instance(key)`` and
``.user(user_id)``."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Callable

import httpx
import pytest

import agnt5
from agnt5 import AsyncDeadLetterQueue, DeadLetter, DeadLetterQueue
from agnt5.client import AsyncClient, Client
from agnt5.exceptions import (
    AgentInstanceError,
    AgentInstancesUnavailableError,
    DeadLetterNotFoundError,
    InboxFullError,
)

MODES = ["sync", "async"]

Handler = Callable[[httpx.Request], httpx.Response]


def dead_letter_body(event_id: str = "evt-1", **overrides: Any) -> dict:
    body = {
        "event_id": event_id,
        "thread_id": "pr-42",
        "channel": "api",
        "run_id": "run-1",
        "reason": "run_failed",
        "error_code": "TOOL_ERROR",
        "error_message": "the tool broke",
        "dead_lettered_at": "2026-12-11T10:00:00.250Z",
        "expires_at": "2027-01-10T10:00:00.250Z",
    }
    body.update(overrides)
    return body


def _call(mode: str, handler: Handler, pick: Callable[[Any], Any], method: str, *args, **kwargs):
    """Pick a handle from a sync or async client and call its dead letters."""
    if mode == "sync":
        client = Client("http://gateway.test")
        client.close()
        client._client = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            return getattr(pick(client).dead_letters, method)(*args, **kwargs)
        finally:
            client.close()

    async def go():
        client = AsyncClient("http://gateway.test")
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            return await getattr(pick(client).dead_letters, method)(*args, **kwargs)
        finally:
            await client.close()

    return asyncio.run(go())


def _repo(client: Any) -> Any:
    return client.agent("triager").instance("acme/api")


def _user(client: Any) -> Any:
    return client.agent("support").user("u_123")


def _answering(status: int, body: Any, seen: list[httpx.Request]) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if status == 204:
            return httpx.Response(204)
        return httpx.Response(status, json=body)

    return handler


def test_the_handles_are_exported_and_typed_per_client():
    assert agnt5.DeadLetterQueue is DeadLetterQueue
    assert agnt5.AsyncDeadLetterQueue is AsyncDeadLetterQueue
    assert agnt5.DeadLetterNotFoundError is DeadLetterNotFoundError
    assert agnt5.InboxFullError is InboxFullError
    assert isinstance(_repo(Client("http://gateway.test")).dead_letters, DeadLetterQueue)
    assert isinstance(_user(AsyncClient("http://gateway.test")).dead_letters, AsyncDeadLetterQueue)


@pytest.mark.parametrize("mode", MODES)
def test_list_reads_the_queue_newest_first(mode):
    seen: list[httpx.Request] = []
    body = {"dead_letters": [dead_letter_body("evt-2"), dead_letter_body()], "next_before": None}
    dead = _call(mode, _answering(200, body, seen), _repo, "list", limit=2, before="evt-3")
    assert [d.event_id for d in dead] == ["evt-2", "evt-1"]
    assert dead[1] == DeadLetter(
        event_id="evt-1",
        thread_id="pr-42",
        channel="api",
        run_id="run-1",
        reason="run_failed",
        dead_lettered_at=datetime(2026, 12, 11, 10, 0, 0, 250_000, tzinfo=timezone.utc),
    )
    request = seen[0]
    assert request.method == "GET"
    assert request.url.raw_path.decode().split("?")[0] == (
        "/v1/agents/triager/instances/acme%2Fapi/dead-letters"
    )
    assert request.url.params["limit"] == "2"
    assert request.url.params["before"] == "evt-3"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("limit", [0, 201])
def test_list_refuses_a_limit_outside_1_to_200(mode, limit):
    with pytest.raises(ValueError):
        _call(mode, _answering(200, {"dead_letters": []}, []), _repo, "list", limit=limit)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("action", ["retry", "discard"])
def test_retry_and_discard_post_once_with_a_key(mode, action):
    seen: list[httpx.Request] = []
    assert _call(mode, _answering(204, None, seen), _user, action, "evt/1") is None
    request = seen[0]
    assert request.method == "POST"
    assert request.url.raw_path.decode() == (
        f"/v1/agents/support/users/u_123/dead-letters/evt%2F1/{action}"
    )
    assert request.headers["Idempotency-Key"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("action", ["retry", "discard"])
def test_a_missing_dead_letter_raises_dead_letter_not_found(mode, action):
    body = {
        "error": "no dead-lettered event evt-1 in this instance's queue",
        "error_code": "DEAD_LETTER_NOT_FOUND",
        "event_id": "evt-1",
    }
    with pytest.raises(DeadLetterNotFoundError) as raised:
        _call(mode, _answering(404, body, []), _repo, action, "evt-1")
    assert raised.value.event_id == "evt-1"
    assert raised.value.code == "DEAD_LETTER_NOT_FOUND"
    assert not raised.value.retryable
    assert isinstance(raised.value, AgentInstanceError)


@pytest.mark.parametrize("mode", MODES)
def test_a_retry_into_a_full_inbox_raises_inbox_full(mode):
    body = {"error": "full", "error_code": "INBOX_FULL", "waiting_limit": 1000}
    with pytest.raises(InboxFullError) as raised:
        _call(mode, _answering(429, body, []), _repo, "retry", "evt-1")
    assert raised.value.waiting_limit == 1000
    assert raised.value.retryable
    assert raised.value.code == "INBOX_FULL"


@pytest.mark.parametrize("mode", MODES)
def test_other_refusals_map_as_the_instance_routes_do(mode):
    body = {"error": "agent helper declares no key kind", "error_code": "NOT_A_PER_USER_AGENT"}
    with pytest.raises(AgentInstancesUnavailableError):
        _call(mode, _answering(400, body, []), _repo, "list")
    body = {"error": "off", "error_code": "DEAD_LETTERS_NOT_ENABLED"}
    with pytest.raises(AgentInstanceError) as raised:
        _call(mode, _answering(404, body, []), _repo, "retry", "evt-1")
    assert raised.value.code == "DEAD_LETTERS_NOT_ENABLED"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(("event_id", "segment"), [(".", "%2E"), ("..", "%2E%2E")])
def test_a_dot_only_event_id_stays_one_segment(mode, event_id, segment):
    seen: list[httpx.Request] = []
    _call(mode, _answering(204, None, seen), _user, "discard", event_id)
    assert seen[0].url.raw_path.decode() == (
        f"/v1/agents/support/users/u_123/dead-letters/{segment}/discard"
    )


@pytest.mark.parametrize("bad", ["", None])
def test_an_empty_event_id_is_refused_before_sending(bad):
    with pytest.raises(ValueError):
        _call("sync", _answering(204, None, []), _repo, "retry", bad)
