"""The customer's backend creates an agent instance with its principals and
replaces them, through ``client.agent(name).instance(key)``."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from typing import Any, Callable

import httpx
import pytest

import agnt5
from agnt5._agent_client import Instance, Principal
from agnt5.client import AsyncClient, Client
from agnt5.exceptions import (
    AgentInstanceError,
    AgentInstancesUnavailableError,
    InstanceExistsError,
    InstanceNotFoundError,
    InvalidInstanceRequestError,
    KeyKindMismatchError,
)

MODES = ["sync", "async"]
DANA = Principal(user_id="u_dana", role="maintainer")
LEE = Principal(user_id="u_lee", role="maintainer")
WIRE = [
    {"user_id": "u_dana", "role": "maintainer"},
    {"user_id": "u_lee", "role": "maintainer"},
]

Handler = Callable[[httpx.Request], httpx.Response]


def _call(
    mode: str,
    handler: Handler,
    pick: Callable[[Any], Any],
    method: str,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Pick a handle from a sync or async client and call ``method`` on it."""
    if mode == "sync":
        client = Client("http://gateway.test")
        client.close()
        client._client = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            return getattr(pick(client), method)(*args, **kwargs)
        finally:
            client.close()

    async def go() -> Any:
        client = AsyncClient("http://gateway.test")
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            return await getattr(pick(client), method)(*args, **kwargs)
        finally:
            await client.close()

    return asyncio.run(go())


def _repo(client: Any) -> Any:
    return client.agent("triager").instance("acme/billing")


def _user(client: Any) -> Any:
    return client.agent("support").user("u_1")


def _recording(seen: list[httpx.Request], response: httpx.Response) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return response

    return handler


def _created(principals: list[dict[str, str]] = WIRE) -> httpx.Response:
    return httpx.Response(
        201,
        json={
            "key": "acme/billing",
            "key_kind": "resource",
            "generation": 1,
            "principals": principals,
        },
    )


def _refusal(status: int, **body: Any) -> httpx.Response:
    return httpx.Response(status, json=body)


# --- create -----------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_create_posts_the_principals_to_the_instance(mode: str) -> None:
    seen: list[httpx.Request] = []
    _call(mode, _recording(seen, _created()), _repo, "create", principals=[DANA, LEE])
    (request,) = seen
    assert request.method == "POST"
    assert request.url.raw_path == b"/v1/agents/triager/instances/acme%2Fbilling"
    assert json.loads(request.content) == {"principals": WIRE}


@pytest.mark.parametrize("mode", MODES)
def test_create_returns_the_new_instance(mode: str) -> None:
    instance = _call(mode, _answering(_created()), _repo, "create", principals=(DANA, LEE))
    assert instance == Instance(
        key="acme/billing", key_kind="resource", generation=1, principals=(DANA, LEE)
    )


@pytest.mark.parametrize("mode", MODES)
def test_create_without_principals_sends_an_empty_list(mode: str) -> None:
    seen: list[httpx.Request] = []
    instance = _call(mode, _recording(seen, _created([])), _repo, "create")
    assert json.loads(seen[0].content) == {"principals": []}
    assert instance.principals == ()


@pytest.mark.parametrize("mode", MODES)
def test_a_user_handle_creates_through_the_users_route(mode: str) -> None:
    seen: list[httpx.Request] = []
    response = httpx.Response(
        201,
        json={
            "key": "u_1",
            "key_kind": "user",
            "generation": 1,
            "principals": [{"user_id": "u_1", "role": "user"}],
        },
    )
    instance = _call(mode, _recording(seen, response), _user, "create")
    assert seen[0].url.raw_path == b"/v1/agents/support/users/u_1"
    assert instance.principals == (Principal(user_id="u_1", role="user"),)


@pytest.mark.parametrize("mode", MODES)
def test_a_user_handle_replaces_through_the_users_route(mode: str) -> None:
    seen: list[httpx.Request] = []
    refused = _refusal(
        400,
        error="its one principal is its user",
        error_code="INVALID_INSTANCE_REQUEST",
        reason="user_instance_principals",
    )
    with pytest.raises(InvalidInstanceRequestError):
        _call(mode, _recording(seen, refused), _user, "set_principals", [DANA])
    assert seen[0].url.raw_path == b"/v1/agents/support/users/u_1/principals"


# INST-58: a user handle on an agent keyed by anything else is refused, and
# creates nothing, rather than reaching the instance its user id would key.
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("method", ["create", "set_principals"])
def test_a_user_handle_on_a_resource_agent_raises_key_kind_mismatch(mode: str, method: str) -> None:
    response = _refusal(
        400, error="keyed per resource", error_code="KEY_KIND_MISMATCH", key_kind="resource"
    )
    args = ([DANA],) if method == "set_principals" else ()
    pick = lambda client: client.agent("triager").user("u_1")  # noqa: E731
    with pytest.raises(KeyKindMismatchError) as raised:
        _call(mode, _answering(response), pick, method, *args)
    assert raised.value.key_kind == "resource"


@pytest.mark.parametrize("mode", MODES)
def test_one_create_sends_one_idempotency_key(mode: str) -> None:
    seen: list[httpx.Request] = []
    _call(mode, _recording(seen, _created()), _repo, "create", principals=[DANA])
    _call(mode, _recording(seen, _created()), _repo, "create", principals=[DANA])
    keys = [request.headers["Idempotency-Key"] for request in seen]
    assert all(keys) and keys[0] != keys[1]


@pytest.mark.parametrize("mode", MODES)
def test_a_principal_that_isnt_a_principal_is_a_type_error(mode: str) -> None:
    with pytest.raises(TypeError, match="Principal"):
        _call(mode, _answering(_created()), _repo, "create", principals=[{"user_id": "u"}])


# INST-60: a second create for a live instance is refused with its
# generation, and is not retryable.
@pytest.mark.parametrize("mode", MODES)
def test_a_live_instance_raises_instance_exists_error(mode: str) -> None:
    response = _refusal(409, error="exists", error_code="INSTANCE_EXISTS", generation=1)
    with pytest.raises(InstanceExistsError) as raised:
        _call(mode, _answering(response), _repo, "create", principals=[DANA])
    assert raised.value.generation == 1
    assert raised.value.code == "INSTANCE_EXISTS"
    assert raised.value.retryable is False
    assert "acme/billing" in str(raised.value)


# INST-61, INST-62: a list the runtime refuses, or principals on a user
# instance, raise with the runtime's reason.
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("method", ["create", "set_principals"])
def test_a_refused_list_raises_invalid_instance_request_error(mode: str, method: str) -> None:
    response = _refusal(
        400,
        error="principal 'u_dana' is named twice",
        error_code="INVALID_INSTANCE_REQUEST",
        reason="invalid_principals",
    )
    args = ([DANA, DANA],) if method == "set_principals" else ()
    kwargs = {} if method == "set_principals" else {"principals": [DANA, DANA]}
    with pytest.raises(InvalidInstanceRequestError) as raised:
        _call(mode, _answering(response), _repo, method, *args, **kwargs)
    assert raised.value.reason == "invalid_principals"
    assert raised.value.code == "INVALID_INSTANCE_REQUEST"
    assert "named twice" in str(raised.value)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("method", ["create", "set_principals"])
def test_the_events_routes_refusals_raise_as_send_does(mode: str, method: str) -> None:
    args = ([DANA],) if method == "set_principals" else ()
    mismatch = _refusal(400, error="no", error_code="KEY_KIND_MISMATCH", key_kind="resource")
    with pytest.raises(KeyKindMismatchError):
        _call(mode, _answering(mismatch), _repo, method, *args)
    not_keyed = _refusal(400, error="no", error_code="NOT_A_PER_USER_AGENT")
    with pytest.raises(AgentInstancesUnavailableError) as raised:
        _call(mode, _answering(not_keyed), _repo, method, *args)
    assert raised.value.reason == "not_keyed"
    unknown = _refusal(404, error="no deployment", error_code="COMPONENT_NOT_FOUND")
    with pytest.raises(AgentInstanceError) as other:
        _call(mode, _answering(unknown), _repo, method, *args)
    assert other.value.code == "COMPONENT_NOT_FOUND"


# A runtime older than these routes answers a create with the events route's
# not-found, and a replace with 405: neither serves the call.
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("method", "response"),
    [
        ("create", lambda: _refusal(404, error="no such route: an instance's events are ...")),
        ("set_principals", lambda: httpx.Response(405)),
        ("set_principals", lambda: httpx.Response(404)),
    ],
)
def test_an_older_runtime_is_an_unsupported_runtime(
    mode: str, method: str, response: Callable[[], httpx.Response]
) -> None:
    args = ([DANA],) if method == "set_principals" else ()
    with pytest.raises(AgentInstancesUnavailableError) as raised:
        _call(mode, _answering(response()), _repo, method, *args)
    assert raised.value.reason == "unsupported_runtime"


# --- set_principals ---------------------------------------------------------


# INST-10: a key the runtime refuses raises InvalidInstanceRequestError with
# the events route's code, from create and from a replace.
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("method", ["create", "set_principals"])
def test_a_refused_key_raises_invalid_instance_request_error(mode: str, method: str) -> None:
    response = _refusal(
        400, error="key must not contain control characters", error_code="INVALID_INBOX_ITEM"
    )
    args = ([DANA],) if method == "set_principals" else ()
    with pytest.raises(InvalidInstanceRequestError) as raised:
        _call(mode, _answering(response), _repo, method, *args)
    assert raised.value.code == "INVALID_INBOX_ITEM"
    assert raised.value.reason == "invalid_inbox_item"


# INST-65: a replace sends the whole new list.
@pytest.mark.parametrize("mode", MODES)
def test_set_principals_puts_the_whole_list(mode: str) -> None:
    seen: list[httpx.Request] = []
    response = httpx.Response(200, json={"principals": WIRE})
    result = _call(mode, _recording(seen, response), _repo, "set_principals", [DANA, LEE])
    assert result is None
    (request,) = seen
    assert request.method == "PUT"
    assert request.url.raw_path == b"/v1/agents/triager/instances/acme%2Fbilling/principals"
    assert json.loads(request.content) == {"principals": WIRE}


@pytest.mark.parametrize("mode", MODES)
def test_set_principals_for_a_missing_instance_raises_instance_not_found(mode: str) -> None:
    response = _refusal(404, error="no instance", error_code="INSTANCE_NOT_FOUND")
    with pytest.raises(InstanceNotFoundError) as raised:
        _call(mode, _answering(response), _repo, "set_principals", [DANA])
    assert raised.value.code == "INSTANCE_NOT_FOUND"
    assert "acme/billing" in str(raised.value)


@pytest.mark.parametrize("mode", MODES)
def test_set_principals_takes_an_empty_list(mode: str) -> None:
    seen: list[httpx.Request] = []
    _call(mode, _recording(seen, httpx.Response(200, json={})), _repo, "set_principals", [])
    assert json.loads(seen[0].content) == {"principals": []}


# --- types ------------------------------------------------------------------


def test_principal_and_instance_are_frozen_dataclasses() -> None:
    assert [f.name for f in dataclasses.fields(Principal)] == ["user_id", "role"]
    assert [f.name for f in dataclasses.fields(Instance)] == [
        "key",
        "key_kind",
        "generation",
        "principals",
    ]
    with pytest.raises(dataclasses.FrozenInstanceError):
        DANA.role = "owner"  # type: ignore[misc]


def test_the_new_names_are_exported_from_agnt5() -> None:
    for name in (
        "Principal",
        "Instance",
        "InstanceExistsError",
        "InstanceNotFoundError",
        "InvalidInstanceRequestError",
    ):
        assert name in agnt5.__all__
        assert getattr(agnt5, name) is not None
    assert issubclass(InstanceExistsError, AgentInstanceError)
    assert issubclass(InstanceNotFoundError, AgentInstanceError)
    assert issubclass(InvalidInstanceRequestError, AgentInstanceError)


def _answering(response: httpx.Response) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        return response

    return handler
