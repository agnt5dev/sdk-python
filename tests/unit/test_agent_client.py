"""The customer's backend sends an event to one agent instance through
``client.agent(name).instance(key)`` or ``.user(user_id)``."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from types import MappingProxyType
from typing import Any, Callable

import httpx
import pytest

import agnt5
from agnt5._agent_client import (
    AcceptedEvent,
    AgentInstanceProxy,
    AgentProxy,
    AgentUserProxy,
    AsyncAgentInstanceProxy,
    AsyncAgentProxy,
    AsyncAgentUserProxy,
)
from agnt5.client import AsyncClient, Client
from agnt5.exceptions import (
    AgentInstanceError,
    AgentInstancesUnavailableError,
    InvalidInstanceRequestError,
    KeyKindMismatchError,
)

ACCEPTED = {"event_id": "evt-1", "item_id": "item-1", "status": "accepted"}
MODES = ["sync", "async"]

Handler = Callable[[httpx.Request], httpx.Response]


def _accepting(seen: list[httpx.Request]) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(202, json=ACCEPTED)

    return handler


def _answering(response: httpx.Response) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        return response

    return handler


def _send(
    mode: str,
    handler: Handler,
    pick: Callable[[Any], Any],
    *args: Any,
    client_kwargs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> AcceptedEvent:
    """Pick a handle from a sync or async client and send through it."""
    client_kwargs = client_kwargs or {}
    if mode == "sync":
        client = Client("http://gateway.test", **client_kwargs)
        client.close()
        client._client = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            return pick(client).send(*args, **kwargs)
        finally:
            client.close()

    async def go() -> AcceptedEvent:
        client = AsyncClient("http://gateway.test", **client_kwargs)
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            return await pick(client).send(*args, **kwargs)
        finally:
            await client.close()

    return asyncio.run(go())


def _repo(client: Any) -> Any:
    return client.agent("triager").instance("acme/api")


def _user(client: Any) -> Any:
    return client.agent("support").user("u_123")


# The handles


def test_the_handles_are_the_specs_classes() -> None:
    sync_agent = Client("http://gateway.test").agent("triager")
    async_agent = AsyncClient("http://gateway.test").agent("triager")
    assert type(sync_agent) is AgentProxy
    assert type(sync_agent.instance("acme/api")) is AgentInstanceProxy
    assert type(sync_agent.user("u_1")) is AgentUserProxy
    assert type(async_agent) is AsyncAgentProxy
    assert type(async_agent.instance("acme/api")) is AsyncAgentInstanceProxy
    assert type(async_agent.user("u_1")) is AsyncAgentUserProxy


def test_a_user_handle_is_an_instance_handle() -> None:
    assert issubclass(AgentUserProxy, AgentInstanceProxy)
    assert issubclass(AsyncAgentUserProxy, AsyncAgentInstanceProxy)
    assert isinstance(Client("http://gateway.test").agent("a").user("u_1"), AgentInstanceProxy)
    assert isinstance(
        AsyncClient("http://gateway.test").agent("a").user("u_1"), AsyncAgentInstanceProxy
    )


def test_getting_a_handle_sends_nothing() -> None:
    seen: list[httpx.Request] = []
    client = Client("http://gateway.test")
    client.close()
    client._client = httpx.Client(transport=httpx.MockTransport(_accepting(seen)))
    agent = client.agent("triager")
    agent.instance("acme/api")
    agent.user("u_1")
    client.close()
    assert seen == []


@pytest.mark.asyncio
async def test_getting_an_async_handle_sends_nothing() -> None:
    seen: list[httpx.Request] = []
    client = AsyncClient("http://gateway.test")
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(_accepting(seen)))
    agent = client.agent("triager")
    agent.instance("acme/api")
    agent.user("u_1")
    await client.close()
    assert seen == []


@pytest.mark.parametrize("client_cls", [Client, AsyncClient])
@pytest.mark.parametrize("key", ["", "   ", "\t\n"])
def test_an_empty_key_is_a_value_error(client_cls: Any, key: str) -> None:
    agent = client_cls("http://gateway.test").agent("triager")
    with pytest.raises(ValueError):
        agent.instance(key)
    with pytest.raises(ValueError):
        agent.user(key)


# The request


@pytest.mark.parametrize("mode", MODES)
def test_an_instance_handle_posts_to_the_instances_events_route(mode: str) -> None:
    seen: list[httpx.Request] = []
    _send(mode, _accepting(seen), lambda c: c.agent("triager").instance("acme"), "hello")
    assert len(seen) == 1
    assert seen[0].method == "POST"
    assert seen[0].url.raw_path == b"/v1/agents/triager/instances/acme/events"


@pytest.mark.parametrize("mode", MODES)
def test_a_user_handle_posts_to_the_users_events_route(mode: str) -> None:
    seen: list[httpx.Request] = []
    _send(mode, _accepting(seen), _user, "hello")
    assert seen[0].url.raw_path == b"/v1/agents/support/users/u_123/events"


@pytest.mark.parametrize("mode", MODES)
def test_a_key_with_a_slash_is_one_path_segment(mode: str) -> None:
    seen: list[httpx.Request] = []
    _send(mode, _accepting(seen), _repo, "hello")
    assert seen[0].url.raw_path == b"/v1/agents/triager/instances/acme%2Fapi/events"


@pytest.mark.parametrize("mode", MODES)
def test_every_reserved_character_in_a_key_is_encoded(mode: str) -> None:
    seen: list[httpx.Request] = []
    _send(mode, _accepting(seen), lambda c: c.agent("a").user("u 1?x#y%z"), "hello")
    assert seen[0].url.raw_path == b"/v1/agents/a/users/u%201%3Fx%23y%25z/events"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("pick", "path"),
    [
        (lambda c: c.agent("triager").instance("."), b"/v1/agents/triager/instances/%2E/events"),
        (
            lambda c: c.agent("triager").instance(".."),
            b"/v1/agents/triager/instances/%2E%2E/events",
        ),
        (lambda c: c.agent("support").user(".."), b"/v1/agents/support/users/%2E%2E/events"),
    ],
)
def test_a_dot_only_key_stays_its_own_segment(mode: str, pick: Any, path: bytes) -> None:
    seen: list[httpx.Request] = []
    _send(mode, _accepting(seen), pick, "hello")
    assert seen[0].url.raw_path == path


@pytest.mark.parametrize("mode", MODES)
def test_a_keys_surrounding_whitespace_is_trimmed(mode: str) -> None:
    seen: list[httpx.Request] = []
    _send(mode, _accepting(seen), lambda c: c.agent("triager").instance("  acme/api \n"), "hi")
    assert seen[0].url.raw_path == b"/v1/agents/triager/instances/acme%2Fapi/events"


@pytest.mark.parametrize("mode", MODES)
def test_the_route_keeps_the_gateway_urls_path(mode: str) -> None:
    seen: list[httpx.Request] = []

    def pick(client: Any) -> Any:
        client.gateway_url = "http://gateway.test/edge"
        return _repo(client)

    _send(mode, _accepting(seen), pick, "hello")
    assert seen[0].url.raw_path == b"/edge/v1/agents/triager/instances/acme%2Fapi/events"


@pytest.mark.parametrize("mode", MODES)
def test_a_string_is_sent_as_a_json_string(mode: str) -> None:
    seen: list[httpx.Request] = []
    _send(mode, _accepting(seen), _repo, "hello")
    assert json.loads(seen[0].content) == "hello"
    assert seen[0].headers["Content-Type"] == "application/json"


@pytest.mark.parametrize("mode", MODES)
def test_a_mapping_is_sent_as_a_json_object(mode: str) -> None:
    seen: list[httpx.Request] = []
    _send(mode, _accepting(seen), _repo, MappingProxyType({"issue": 7, "title": "Broken"}))
    assert json.loads(seen[0].content) == {"issue": 7, "title": "Broken"}


@pytest.mark.parametrize("mode", MODES)
def test_content_that_is_neither_a_string_nor_a_mapping_is_a_type_error(mode: str) -> None:
    seen: list[httpx.Request] = []
    with pytest.raises(TypeError):
        _send(mode, _accepting(seen), _repo, ["hello"])
    assert seen == []


@pytest.mark.parametrize("mode", MODES)
def test_the_clients_auth_and_tenant_headers_are_sent(mode: str) -> None:
    seen: list[httpx.Request] = []
    _send(
        mode,
        _accepting(seen),
        _repo,
        "hello",
        client_kwargs={"api_key": "agnt5_sk_test", "tenant_id": "tenant-1"},
    )
    assert seen[0].headers["X-API-KEY"] == "agnt5_sk_test"
    assert seen[0].headers["X-TENANT-ID"] == "tenant-1"


@pytest.mark.parametrize("mode", MODES)
def test_the_thread_id_is_sent_as_the_session_id(mode: str) -> None:
    seen: list[httpx.Request] = []
    _send(mode, _accepting(seen), _repo, "hello", thread_id="issue-7")
    _send(mode, _accepting(seen), _repo, "hello")
    assert seen[0].headers["X-Session-ID"] == "issue-7"
    assert "X-Session-ID" not in seen[1].headers


# The idempotency key


@pytest.mark.parametrize("mode", MODES)
def test_the_callers_idempotency_key_is_sent(mode: str) -> None:
    seen: list[httpx.Request] = []
    _send(mode, _accepting(seen), _repo, "hello", idempotency_key="order-42")
    assert seen[0].headers.get_list("Idempotency-Key") == ["order-42"]


@pytest.mark.parametrize("mode", MODES)
def test_one_send_generates_one_key_and_sends_it(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import uuid

    import agnt5._agent_client as agent_client

    made: list[str] = []

    def uuid4() -> uuid.UUID:
        made.append(uuid.uuid4().hex)
        return uuid.UUID(made[-1])

    monkeypatch.setattr(agent_client, "uuid4", uuid4)
    seen: list[httpx.Request] = []
    _send(mode, _accepting(seen), _repo, "hello")
    assert len(made) == 1
    assert seen[0].headers.get_list("Idempotency-Key") == [made[0]]


@pytest.mark.parametrize("mode", MODES)
def test_a_generated_key_is_a_uuid4_hex_and_new_for_each_send(mode: str) -> None:
    seen: list[httpx.Request] = []
    _send(mode, _accepting(seen), _repo, "hello")
    _send(mode, _accepting(seen), _repo, "hello")
    first, second = (request.headers["Idempotency-Key"] for request in seen)
    assert len(first) == 32 and int(first, 16) >= 0
    assert first != second


@pytest.mark.parametrize("mode", MODES)
def test_a_callers_key_generates_none(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import agnt5._agent_client as agent_client

    def uuid4() -> None:
        raise AssertionError("a caller's key must not be replaced")

    monkeypatch.setattr(agent_client, "uuid4", uuid4)
    seen: list[httpx.Request] = []
    _send(mode, _accepting(seen), _repo, "hello", idempotency_key="order-42")
    assert seen[0].headers["Idempotency-Key"] == "order-42"


# The answer


@pytest.mark.parametrize("mode", MODES)
def test_an_accepted_event_answers_with_its_id(mode: str) -> None:
    accepted = _send(mode, _accepting([]), _repo, "hello")
    assert accepted == AcceptedEvent(event_id="evt-1")


def test_accepted_event_is_frozen_and_has_only_the_event_id() -> None:
    accepted = AcceptedEvent(event_id="evt-1")
    assert [field.name for field in dataclasses.fields(AcceptedEvent)] == ["event_id"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        accepted.event_id = "evt-2"  # type: ignore[misc]


def test_the_new_types_are_exported_from_agnt5() -> None:
    assert agnt5.AcceptedEvent is AcceptedEvent
    assert agnt5.KeyKindMismatchError is KeyKindMismatchError
    assert "AcceptedEvent" in agnt5.__all__
    assert "KeyKindMismatchError" in agnt5.__all__


# The errors


def _refusal(status: int, **body: Any) -> httpx.Response:
    return httpx.Response(status, json={"error": "refused", **body})


@pytest.mark.parametrize("mode", MODES)
def test_a_key_kind_mismatch_raises_key_kind_mismatch_error(mode: str) -> None:
    response = _refusal(400, error_code="KEY_KIND_MISMATCH", key_kind="resource")
    with pytest.raises(KeyKindMismatchError) as raised:
        _send(mode, _answering(response), lambda c: c.agent("triager").user("u_1"), "hello")
    error = raised.value
    assert isinstance(error, AgentInstanceError)
    assert error.key_kind == "resource"
    assert error.code == "KEY_KIND_MISMATCH"
    assert error.retryable is False
    assert "'triager'" in str(error)
    assert "'u_1'" in str(error)
    assert "'resource'" in str(error)


def test_key_kind_mismatch_error_names_what_it_is_given() -> None:
    error = KeyKindMismatchError("user", agent="support", key="acme/api")
    assert error.key_kind == "user"
    assert "'support'" in str(error) and "'acme/api'" in str(error) and "'user'" in str(error)
    bare = KeyKindMismatchError("resource")
    assert bare.key_kind == "resource"
    assert "'resource'" in str(bare)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("status", "code", "reason"),
    [
        (404, "INSTANCES_NOT_ENABLED", "instances_not_enabled"),
        (400, "NOT_A_PER_USER_AGENT", "not_keyed"),
        (501, "AGENT_INSTANCES_UNSUPPORTED", "unsupported_runtime"),
    ],
)
def test_an_unavailable_code_raises_agent_instances_unavailable_error(
    mode: str, status: int, code: str, reason: str
) -> None:
    with pytest.raises(AgentInstancesUnavailableError) as raised:
        _send(mode, _answering(_refusal(status, error_code=code)), _repo, "hello")
    assert raised.value.reason == reason
    assert raised.value.code == code
    assert raised.value.retryable is False


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "body",
    [{"text": "Not Found"}, {}, {"json": ["not", "an", "object"]}, {"json": {"path": "/v1"}}],
    ids=["text", "empty", "json-not-an-object", "json-without-error"],
)
def test_a_bare_404_for_the_route_is_an_unsupported_runtime(
    mode: str, body: dict[str, Any]
) -> None:
    with pytest.raises(AgentInstancesUnavailableError) as raised:
        _send(mode, _answering(httpx.Response(404, **body)), _repo, "hello")
    assert raised.value.reason == "unsupported_runtime"


@pytest.mark.parametrize("mode", MODES)
def test_a_404_for_an_unknown_agent_is_component_not_found(mode: str) -> None:
    response = _refusal(404, error_code="COMPONENT_NOT_FOUND")
    with pytest.raises(AgentInstanceError) as raised:
        _send(mode, _answering(response), _repo, "hello")
    assert type(raised.value) is AgentInstanceError
    assert raised.value.code == "COMPONENT_NOT_FOUND"
    assert raised.value.retryable is False


@pytest.mark.parametrize("mode", MODES)
def test_a_404_with_an_error_but_no_code_is_a_plain_refusal(mode: str) -> None:
    response = httpx.Response(404, json={"error": "agent 'triagr' not found"})
    with pytest.raises(AgentInstanceError) as raised:
        _send(mode, _answering(response), _repo, "hello")
    assert type(raised.value) is AgentInstanceError
    assert raised.value.code == AgentInstanceError.code
    assert raised.value.retryable is False
    assert "agent 'triagr' not found" in str(raised.value)


# INST-10: a key or event the runtime refuses raises InvalidInstanceRequestError
# with the API's own code, not retryable.
@pytest.mark.parametrize("mode", MODES)
def test_a_refused_key_or_event_raises_invalid_instance_request_error(mode: str) -> None:
    response = httpx.Response(
        400,
        json={
            "error": "key must not contain control characters",
            "error_code": "INVALID_INBOX_ITEM",
        },
    )
    with pytest.raises(InvalidInstanceRequestError) as raised:
        _send(mode, _answering(response), _repo, "hello")
    error = raised.value
    assert error.code == "INVALID_INBOX_ITEM"
    assert error.reason == "invalid_inbox_item"
    assert error.retryable is False
    assert "control characters" in str(error)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("status", "code", "retryable"),
    [
        (409, "IDEMPOTENCY_KEY_CONFLICT", False),
        (413, "REQUEST_TOO_LARGE", False),
        (429, "INBOX_FULL", True),
        (503, "INBOX_UNAVAILABLE", True),
        (503, "AGENT_INSTANCES_SETTING_UNAVAILABLE", True),
        (500, "INBOX_APPEND_FAILED", True),
    ],
)
def test_another_refusal_raises_agent_instance_error_with_its_code(
    mode: str, status: int, code: str, retryable: bool
) -> None:
    response = httpx.Response(status, json={"error": "the gateway says why", "error_code": code})
    with pytest.raises(AgentInstanceError) as raised:
        _send(mode, _answering(response), _repo, "hello")
    error = raised.value
    assert type(error) is AgentInstanceError
    assert error.code == code
    assert error.retryable is retryable
    assert "the gateway says why" in str(error)
    assert "'triager'" in str(error)
    assert "'acme/api'" in str(error)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(("status", "retryable"), [(502, True), (401, False)])
def test_a_refusal_without_a_json_body_raises_agent_instance_error(
    mode: str, status: int, retryable: bool
) -> None:
    with pytest.raises(AgentInstanceError) as raised:
        _send(mode, _answering(httpx.Response(status, text="Bad Gateway")), _repo, "hello")
    assert type(raised.value) is AgentInstanceError
    assert raised.value.retryable is retryable
    assert str(status) in str(raised.value)
