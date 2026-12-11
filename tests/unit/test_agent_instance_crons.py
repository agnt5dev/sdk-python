"""The customer's backend sets, lists and cancels an agent instance's crons
through ``client.agent(name).instance(key).crons`` or ``.user(user_id).crons``."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from typing import Any, Callable

import httpx
import pytest

from agnt5._agent_client import AsyncCrons, Crons
from agnt5.agent import Cron
from agnt5.client import AsyncClient, Client
from agnt5.exceptions import (
    AgentInstanceError,
    AgentInstancesUnavailableError,
    CronLimitError,
    CronNotFoundError,
    CronTooLargeError,
    InvalidCronError,
    KeyKindMismatchError,
)

MODES = ["sync", "async"]

CRON_JSON = {
    "key": "weekly-summary",
    "cron": "0 9 * * 1",
    "timezone": "Europe/Berlin",
    "content": {"message": "summarize"},
    "thread_id": None,
    "missed": "fire_once",
    "version": 2,
    "state": "active",
    "next_occurrence_at": "2026-01-05T08:00:00Z",
    "last_fired_at": "2025-12-29T08:00:00Z",
    "set_at": "2025-12-28T10:00:00Z",
    "set_by_run_id": None,
}

CRON = Cron(
    key="weekly-summary",
    cron="0 9 * * 1",
    timezone="Europe/Berlin",
    content={"message": "summarize"},
    thread_id=None,
    missed="fire_once",
    version=2,
    next_occurrence_at=datetime(2026, 1, 5, 8, tzinfo=timezone.utc),
    last_fired_at=datetime(2025, 12, 29, 8, tzinfo=timezone.utc),
    set_by_run_id=None,
)

Handler = Callable[[httpx.Request], httpx.Response]


def _answering(response: httpx.Response, seen: list[httpx.Request] | None = None) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return response

    return handler


def _ok(seen: list[httpx.Request], body: Any = None) -> Handler:
    return _answering(httpx.Response(200, json=CRON_JSON if body is None else body), seen)


def _call(
    mode: str,
    handler: Handler,
    pick: Callable[[Any], Any],
    method: str,
    *args: Any,
    client_kwargs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Pick an instance handle from a sync or async client and call one of
    its crons methods."""
    client_kwargs = client_kwargs or {}
    if mode == "sync":
        client = Client("http://gateway.test", **client_kwargs)
        client.close()
        client._client = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            return getattr(pick(client).crons, method)(*args, **kwargs)
        finally:
            client.close()

    async def go() -> Any:
        client = AsyncClient("http://gateway.test", **client_kwargs)
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            return await getattr(pick(client).crons, method)(*args, **kwargs)
        finally:
            await client.close()

    return asyncio.run(go())


def _repo(client: Any) -> Any:
    return client.agent("reviewer").instance("acme/api")


def _user(client: Any) -> Any:
    return client.agent("support").user("u_123")


def _set(mode: str, handler: Handler, pick: Callable[[Any], Any] = _repo, **kwargs: Any) -> Cron:
    arguments: dict[str, Any] = {
        "cron": "0 9 * * 1",
        "timezone": "Europe/Berlin",
        "content": "summarize",
    }
    arguments.update(kwargs)
    return _call(mode, handler, pick, "set", "weekly-summary", **arguments)


# The handles


def test_crons_is_the_specs_class_on_each_client() -> None:
    assert type(Client("http://gateway.test").agent("a").instance("k").crons) is Crons
    assert type(Client("http://gateway.test").agent("a").user("u").crons) is Crons
    assert type(AsyncClient("http://gateway.test").agent("a").instance("k").crons) is AsyncCrons
    assert type(AsyncClient("http://gateway.test").agent("a").user("u").crons) is AsyncCrons


# set


@pytest.mark.parametrize("mode", MODES)
def test_set_puts_the_definition_to_the_instances_cron_route(mode: str) -> None:
    seen: list[httpx.Request] = []

    cron = _set(mode, _ok(seen))

    assert cron == CRON
    (request,) = seen
    assert request.method == "PUT"
    assert request.url.raw_path == b"/v1/agents/reviewer/instances/acme%2Fapi/crons/weekly-summary"
    assert json.loads(request.content) == {
        "cron": "0 9 * * 1",
        "timezone": "Europe/Berlin",
        "content": "summarize",
        "missed": "fire_once",
    }


@pytest.mark.parametrize("mode", MODES)
def test_a_user_handle_uses_the_users_cron_route(mode: str) -> None:
    seen: list[httpx.Request] = []
    _set(mode, _ok(seen), _user)
    assert seen[0].url.raw_path == b"/v1/agents/support/users/u_123/crons/weekly-summary"


@pytest.mark.parametrize("mode", MODES)
def test_set_sends_a_mapping_thread_and_missed_setting(mode: str) -> None:
    seen: list[httpx.Request] = []
    _set(
        mode,
        _ok(seen),
        content={"report": "weekly"},
        thread_id="standup",
        missed="skip",
    )
    body = json.loads(seen[0].content)
    assert body["content"] == {"report": "weekly"}
    assert body["thread_id"] == "standup"
    assert body["missed"] == "skip"


@pytest.mark.parametrize("mode", MODES)
def test_a_cron_key_is_one_encoded_path_segment(mode: str) -> None:
    seen: list[httpx.Request] = []
    _call(
        mode,
        _ok(seen),
        _repo,
        "set",
        "daily/report ?",
        cron="0 9 * * *",
        timezone="UTC",
        content="x",
    )
    assert seen[0].url.raw_path == (
        b"/v1/agents/reviewer/instances/acme%2Fapi/crons/daily%2Freport%20%3F"
    )


@pytest.mark.parametrize("mode", MODES)
def test_set_sends_the_callers_idempotency_key_or_one_of_its_own(mode: str) -> None:
    seen: list[httpx.Request] = []
    _set(mode, _ok(seen), idempotency_key="signup-u_123")
    _set(mode, _ok(seen))
    _set(mode, _ok(seen))
    assert seen[0].headers.get_list("Idempotency-Key") == ["signup-u_123"]
    generated = [request.headers["Idempotency-Key"] for request in seen[1:]]
    assert all(len(key) == 32 for key in generated)
    assert generated[0] != generated[1]


@pytest.mark.parametrize("mode", MODES)
def test_the_clients_auth_headers_are_sent(mode: str) -> None:
    seen: list[httpx.Request] = []
    _set(
        mode,
        _ok(seen),
        client_kwargs={"api_key": "agnt5_sk_test", "tenant_id": "tenant-1"},
    )
    assert seen[0].headers["X-API-KEY"] == "agnt5_sk_test"
    assert seen[0].headers["X-TENANT-ID"] == "tenant-1"


@pytest.mark.parametrize("mode", MODES)
def test_bad_arguments_are_refused_before_sending(mode: str) -> None:
    seen: list[httpx.Request] = []
    with pytest.raises(ValueError):
        _call(mode, _ok(seen), _repo, "set", "", cron="* * * * *", timezone="UTC", content="x")
    with pytest.raises(ValueError):
        _set(mode, _ok(seen), missed="later")
    with pytest.raises(ValueError):
        _set(mode, _ok(seen), thread_id="")
    with pytest.raises(TypeError):
        _set(mode, _ok(seen), content=["x"])
    with pytest.raises(TypeError):
        _set(mode, _ok(seen), timezone=None)
    with pytest.raises(ValueError):
        _call(mode, _ok(seen), _repo, "cancel", "")
    assert seen == []


@pytest.mark.parametrize("mode", MODES)
def test_a_cron_with_nothing_ahead_or_never_fired_reads_as_none(mode: str) -> None:
    body = {**CRON_JSON, "next_occurrence_at": None, "last_fired_at": None, "thread_id": "t"}
    cron = _set(mode, _ok([], body))
    assert cron.next_occurrence_at is None
    assert cron.last_fired_at is None
    assert cron.thread_id == "t"


# list


@pytest.mark.parametrize("mode", MODES)
def test_list_gets_the_instances_crons(mode: str) -> None:
    seen: list[httpx.Request] = []
    other = {**CRON_JSON, "key": "daily", "set_by_run_id": "run-1"}

    crons = _call(mode, _ok(seen, {"crons": [CRON_JSON, other]}), _repo, "list")

    assert crons[0] == CRON
    assert crons[1].key == "daily"
    assert crons[1].set_by_run_id == "run-1"
    assert seen[0].method == "GET"
    assert seen[0].url.raw_path == b"/v1/agents/reviewer/instances/acme%2Fapi/crons"
    assert "Idempotency-Key" not in seen[0].headers


@pytest.mark.parametrize("mode", MODES)
def test_a_user_handle_lists_on_the_users_route(mode: str) -> None:
    seen: list[httpx.Request] = []
    assert _call(mode, _ok(seen, {"crons": []}), _user, "list") == []
    assert seen[0].url.raw_path == b"/v1/agents/support/users/u_123/crons"


# cancel


@pytest.mark.parametrize("mode", MODES)
def test_cancel_deletes_the_cron_and_returns_it(mode: str) -> None:
    seen: list[httpx.Request] = []
    body = {**CRON_JSON, "state": "cancelled", "next_occurrence_at": None}

    cron = _call(mode, _ok(seen, body), _repo, "cancel", "weekly-summary")

    assert cron.key == "weekly-summary"
    assert cron.next_occurrence_at is None
    assert seen[0].method == "DELETE"
    assert seen[0].url.raw_path == (
        b"/v1/agents/reviewer/instances/acme%2Fapi/crons/weekly-summary"
    )


@pytest.mark.parametrize("mode", MODES)
def test_cancel_of_an_unknown_key_raises_cron_not_found(mode: str) -> None:
    response = httpx.Response(
        404, json={"error": "no cron", "error_code": "CRON_NOT_FOUND", "key": "nope"}
    )
    with pytest.raises(CronNotFoundError) as raised:
        _call(mode, _answering(response), _repo, "cancel", "nope")
    assert raised.value.key == "nope"
    assert raised.value.code == "CRON_NOT_FOUND"


# The errors


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("status", "body", "error_type", "fields"),
    [
        (
            400,
            {"error_code": "INVALID_CRON", "reason": "unknown time zone"},
            InvalidCronError,
            {"reason": "unknown time zone"},
        ),
        (
            409,
            {"error_code": "CRON_LIMIT_REACHED", "limit": 20},
            CronLimitError,
            {"limit": 20},
        ),
        (
            413,
            {"error_code": "CRON_TOO_LARGE", "size_bytes": 70_000, "limit_bytes": 65_536},
            CronTooLargeError,
            {"size_bytes": 70_000, "limit_bytes": 65_536},
        ),
    ],
)
def test_a_refused_set_raises_its_typed_error(
    mode: str, status: int, body: dict[str, Any], error_type: type, fields: dict[str, Any]
) -> None:
    response = httpx.Response(status, json={"error": "refused", **body})
    with pytest.raises(error_type) as raised:
        _set(mode, _answering(response))
    assert raised.value.code == body["error_code"]
    assert raised.value.retryable is False
    for name, value in fields.items():
        assert getattr(raised.value, name) == value


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("method", ["set", "list", "cancel"])
def test_a_runtime_with_crons_off_raises_unsupported_runtime(mode: str, method: str) -> None:
    response = httpx.Response(404, json={"error": "off", "error_code": "CRONS_NOT_ENABLED"})
    with pytest.raises(AgentInstancesUnavailableError) as raised:
        if method == "set":
            _set(mode, _answering(response))
        elif method == "list":
            _call(mode, _answering(response), _repo, "list")
        else:
            _call(mode, _answering(response), _repo, "cancel", "weekly-summary")
    assert raised.value.reason == "unsupported_runtime"
    assert "Crons" in str(raised.value)


@pytest.mark.parametrize("mode", MODES)
def test_a_runtime_without_the_route_raises_unsupported_runtime(mode: str) -> None:
    with pytest.raises(AgentInstancesUnavailableError) as raised:
        _call(mode, _answering(httpx.Response(404, text="Not Found")), _repo, "list")
    assert raised.value.reason == "unsupported_runtime"


@pytest.mark.parametrize("mode", MODES)
def test_the_instance_refusals_map_as_send_maps_them(mode: str) -> None:
    mismatch = httpx.Response(
        400, json={"error": "x", "error_code": "KEY_KIND_MISMATCH", "key_kind": "resource"}
    )
    with pytest.raises(KeyKindMismatchError):
        _set(mode, _answering(mismatch), _user)

    not_keyed = httpx.Response(400, json={"error": "x", "error_code": "NOT_A_PER_USER_AGENT"})
    with pytest.raises(AgentInstancesUnavailableError) as raised:
        _call(mode, _answering(not_keyed), _repo, "list")
    assert raised.value.reason == "not_keyed"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("status", "code", "retryable"),
    [
        (403, "INSUFFICIENT_SCOPES", False),
        (409, "IDEMPOTENCY_KEY_CONFLICT", False),
        (503, "INSTANCE_CRONS_UNAVAILABLE", True),
    ],
)
def test_another_refusal_raises_agent_instance_error_with_its_code(
    mode: str, status: int, code: str, retryable: bool
) -> None:
    response = httpx.Response(status, json={"error": "the gateway says why", "error_code": code})
    with pytest.raises(AgentInstanceError) as raised:
        _set(mode, _answering(response))
    error = raised.value
    assert type(error) is AgentInstanceError
    assert error.code == code
    assert error.retryable is retryable
    assert "the gateway says why" in str(error)
    assert "'weekly-summary'" in str(error)
    assert "'reviewer'" in str(error) and "'acme/api'" in str(error)
