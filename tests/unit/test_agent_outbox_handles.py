"""The customer's backend reads an instance's messages and retries a failed one
through ``outbox`` on ``client.agent(name).instance(key)`` and ``.user(user_id)``."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from typing import Any, Callable

import httpx
import pytest

import agnt5
from agnt5 import (
    AsyncOutbox,
    Message,
    MessageAttempt,
    MessageDelivery,
    Outbox,
)
from agnt5.client import AsyncClient, Client
from agnt5.exceptions import (
    AgentInstanceError,
    AgentInstancesUnavailableError,
    AgentOutboxError,
    MessageNotFoundError,
    MessageNotRetryableError,
)

MODES = ["sync", "async"]
CREATED_MS = 1_765_400_000_000  # 2025-12-10T20:53:20Z

Handler = Callable[[httpx.Request], httpx.Response]


def message_body(message_id: str = "msg-1", **overrides: Any) -> dict:
    body = {
        "message_id": message_id,
        "key": "welcome",
        "thread_id": "pr-42",
        "recipient": "u_123",
        "text": "hi",
        "status": "failed",
        "reason": "retry_budget_exhausted",
        "sender_run_id": "run-1",
        "created_at_ms": CREATED_MS,
        "delivered_at_ms": None,
        "ended_at_ms": CREATED_MS + 5_000,
        "retained_until_ms": None,
        "deliveries": [
            {
                "delivery_id": "dlv-1",
                "subscription_id": "app-webhook",
                "status": "failed",
                "reason": "retry_budget_exhausted",
                "attempts": [
                    {
                        "at_ms": CREATED_MS + 100,
                        "result": "retry",
                        "status_code": 503,
                        "reason": None,
                    },
                    {
                        "at_ms": CREATED_MS + 5_000,
                        "result": "exhausted",
                        "status_code": None,
                        "reason": "connection refused",
                    },
                ],
            }
        ],
    }
    body.update(overrides)
    return body


def _call(mode: str, handler: Handler, pick: Callable[[Any], Any], method: str, *args, **kwargs):
    """Pick a handle from a sync or async client and call its outbox."""
    if mode == "sync":
        client = Client("http://gateway.test")
        client.close()
        client._client = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            return getattr(pick(client).outbox, method)(*args, **kwargs)
        finally:
            client.close()

    async def go():
        client = AsyncClient("http://gateway.test")
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            return await getattr(pick(client).outbox, method)(*args, **kwargs)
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
        return httpx.Response(status, json=body)

    return handler


EXPECTED = Message(
    message_id="msg-1",
    key="welcome",
    thread_id="pr-42",
    recipient="u_123",
    text="hi",
    status="failed",
    reason="retry_budget_exhausted",
    sender_run_id="run-1",
    created_at=datetime(2025, 12, 10, 20, 53, 20, tzinfo=timezone.utc),
    delivered_at=None,
    deliveries=(
        MessageDelivery(
            delivery_id="dlv-1",
            subscription_id="app-webhook",
            status="failed",
            reason="retry_budget_exhausted",
            attempts=(
                MessageAttempt(
                    at=datetime(2025, 12, 10, 20, 53, 20, 100_000, tzinfo=timezone.utc),
                    result="retry",
                    status_code=503,
                    reason=None,
                ),
                MessageAttempt(
                    at=datetime(2025, 12, 10, 20, 53, 25, tzinfo=timezone.utc),
                    result="exhausted",
                    status_code=None,
                    reason="connection refused",
                ),
            ),
        ),
    ),
)


@pytest.mark.parametrize("mode", MODES)
def test_outbox_list_get_and_retry(mode):
    seen: list[httpx.Request] = []

    listed = _call(
        mode,
        _answering(200, {"messages": [message_body()]}, seen),
        _repo,
        "list",
        thread_id="pr-42",
        status="failed",
        recipient="u_123",
        limit=20,
        before="msg-9",
    )
    got = _call(mode, _answering(200, message_body(), seen), _repo, "get", "msg-1")
    retried = _call(
        mode,
        _answering(200, message_body(status="queued", reason=None), seen),
        _repo,
        "retry",
        "msg-1",
    )

    assert listed == [EXPECTED]
    assert got == EXPECTED
    assert retried.status == "queued" and retried.reason is None
    list_request, get_request, retry_request = seen
    # The key holds "/", so it travels as one encoded segment.
    assert list_request.method == "GET"
    assert list_request.url.raw_path.decode() == (
        "/v1/agents/triager/instances/acme%2Fapi/messages"
        "?thread_id=pr-42&status=failed&recipient=u_123&limit=20&before=msg-9"
    )
    assert get_request.method == "GET"
    assert get_request.url.raw_path.decode() == (
        "/v1/agents/triager/instances/acme%2Fapi/messages/msg-1"
    )
    assert retry_request.method == "POST"
    assert retry_request.url.raw_path.decode() == (
        "/v1/agents/triager/instances/acme%2Fapi/messages/msg-1/retry"
    )


@pytest.mark.parametrize("mode", MODES)
def test_a_user_handles_outbox_uses_the_users_route_and_lists_all_by_default(mode):
    seen: list[httpx.Request] = []

    listed = _call(mode, _answering(200, {"messages": []}, seen), _user, "list")

    assert listed == []
    assert seen[0].url.raw_path.decode() == "/v1/agents/support/users/u_123/messages?limit=50"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("code", ["MESSAGE_NOT_FOUND", "MESSAGE_EXPIRED"])
def test_an_unknown_or_expired_message_raises_message_not_found(mode, code):
    seen: list[httpx.Request] = []
    answer = _answering(404, {"error": "no such message", "error_code": code}, seen)

    with pytest.raises(MessageNotFoundError) as raised:
        _call(mode, answer, _repo, "get", "msg-old")
    with pytest.raises(MessageNotFoundError):
        _call(mode, answer, _repo, "retry", "msg-old")

    error = raised.value
    assert isinstance(error, AgentOutboxError)
    assert error.message_id == "msg-old"
    assert error.code == code
    assert error.retryable is False


@pytest.mark.parametrize("mode", MODES)
def test_retrying_a_message_that_cant_be_retried_raises_not_retryable(mode):
    seen: list[httpx.Request] = []
    answer = _answering(
        409,
        {
            "error": "a delivered message can't be retried",
            "error_code": "MESSAGE_NOT_RETRYABLE",
            "status": "delivered",
        },
        seen,
    )

    with pytest.raises(MessageNotRetryableError) as raised:
        _call(mode, answer, _repo, "retry", "msg-1")

    assert raised.value.message_id == "msg-1"
    assert raised.value.status == "delivered"
    assert raised.value.code == "MESSAGE_NOT_RETRYABLE"


@pytest.mark.parametrize("mode", MODES)
def test_the_instance_routes_refusals_keep_their_errors(mode):
    seen: list[httpx.Request] = []

    with pytest.raises(AgentInstancesUnavailableError) as not_keyed:
        _call(
            mode,
            _answering(400, {"error": "x", "error_code": "NOT_A_PER_USER_AGENT"}, seen),
            _repo,
            "list",
        )
    # A runtime older than the messages route answers its bare not-found.
    with pytest.raises(AgentInstancesUnavailableError) as older:
        _call(mode, _answering(404, {}, seen), _repo, "get", "msg-1")
    with pytest.raises(AgentInstanceError) as other:
        _call(mode, _answering(503, {"error": "busy"}, seen), _repo, "list")

    assert not_keyed.value.reason == "not_keyed"
    assert older.value.reason == "unsupported_runtime"
    assert other.value.retryable is True


@pytest.mark.parametrize("limit", [0, 201])
def test_a_limit_outside_1_to_200_is_refused_before_asking(limit):
    seen: list[httpx.Request] = []

    with pytest.raises(ValueError, match="limit"):
        _call("sync", _answering(200, {"messages": []}, seen), _repo, "list", limit=limit)

    assert seen == []


def test_the_outbox_types_are_exported():
    client = Client("http://gateway.test")
    try:
        assert isinstance(_repo(client).outbox, Outbox)
    finally:
        client.close()
    assert isinstance(AsyncClient("http://gateway.test").agent("a").user("u").outbox, AsyncOutbox)
    for name in (
        "Outbox",
        "AsyncOutbox",
        "Message",
        "MessageDelivery",
        "MessageAttempt",
        "MessageStatus",
        "MessageNotFoundError",
        "MessageNotRetryableError",
    ):
        assert name in agnt5.__all__, name
    assert json.dumps(EXPECTED.message_id) == '"msg-1"'
