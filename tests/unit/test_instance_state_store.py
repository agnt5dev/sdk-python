"""The customer's backend reads and changes an instance's durable state
through ``client.agent(name).instance(key).state`` or ``.user(user_id).state``."""

import asyncio
import json
from datetime import datetime, timezone
from typing import Any, Callable

import httpx
import pytest

from agnt5._agent_client import AsyncInstanceStateStore, InstanceStateStore
from agnt5.client import AsyncClient, Client
from agnt5.exceptions import (
    AgentInstanceError,
    AgentInstancesUnavailableError,
    AgentStateError,
    StateConflictError,
    StateRefusedError,
)
from agnt5.state import StateChange, StateEntry, StateKeyInfo, StateVersion

MODES = ["sync", "async"]

Handler = Callable[[httpx.Request], httpx.Response]

ENTRY = {
    "key": "notes",
    "value": "the customer is on the pro plan",
    "version": 2,
    "label": "unknown",
    "size": 33,
    "model_proposed": False,
    "named_key": None,
}
PREFS = {
    "key": "prefs",
    "value": {"tone": "brief"},
    "version": 1,
    "label": "trusted",
    "size": 16,
    "model_proposed": False,
    "named_key": None,
}


def _call(mode: str, handler: Handler, pick: Callable[[Any], Any], method: str, *args, **kwargs):
    """Pick a store from a sync or async client and call one method on it."""
    if mode == "sync":
        client = Client("http://gateway.test", api_key="agnt5_sk_test")
        client.close()
        client._client = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            return getattr(pick(client), method)(*args, **kwargs)
        finally:
            client.close()

    async def go():
        client = AsyncClient("http://gateway.test", api_key="agnt5_sk_test")
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            return await getattr(pick(client), method)(*args, **kwargs)
        finally:
            await client.close()

    return asyncio.run(go())


def _answer(status: int, body: Any, seen: list[httpx.Request] | None = None) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return httpx.Response(status, json=body)

    return handler


def _instance(client):
    return client.agent("account-health").instance("acme/northwind").state


def _user(client):
    return client.agent("support").user("u_123").state


def test_the_handles_have_a_state_store():
    assert isinstance(Client("http://gateway.test").agent("a").user("u").state, InstanceStateStore)
    assert isinstance(
        Client("http://gateway.test").agent("a").instance("k").state, InstanceStateStore
    )
    assert isinstance(
        AsyncClient("http://gateway.test").agent("a").user("u").state, AsyncInstanceStateStore
    )
    assert isinstance(
        AsyncClient("http://gateway.test").agent("a").instance("k").state,
        AsyncInstanceStateStore,
    )


@pytest.mark.parametrize("mode", MODES)
def test_get_entry_reads_one_durable_value(mode):
    seen: list[httpx.Request] = []
    entry = _call(
        mode,
        _answer(200, {"state_version": 3, "entry": ENTRY}, seen),
        _instance,
        "get_entry",
        "notes",
    )

    assert entry == StateEntry(
        key="notes",
        value="the customer is on the pro plan",
        version=2,
        label="unknown",
        ephemeral=False,
        named_key=None,
    )
    (request,) = seen
    assert request.method == "GET"
    # A key with "/" is one encoded path segment, as on the events route.
    assert (
        request.url.raw_path.split(b"?")[0]
        == b"/v1/agents/account-health/instances/acme%2Fnorthwind/state/value"
    )
    assert request.url.params["key"] == "notes"
    assert request.headers["X-API-KEY"] == "agnt5_sk_test"


@pytest.mark.parametrize("mode", MODES)
def test_a_missing_key_reads_as_none(mode):
    assert (
        _call(mode, _answer(200, {"state_version": 0, "entry": None}), _user, "get_entry", "x")
        is None
    )


@pytest.mark.parametrize("mode", MODES)
def test_get_all_and_entries_read_under_a_prefix(mode):
    seen: list[httpx.Request] = []
    body = {"state_version": 3, "entries": [ENTRY, PREFS]}

    values = _call(mode, _answer(200, body, seen), _user, "get_all", prefix="")
    infos = _call(mode, _answer(200, body, seen), _user, "entries", "pr")

    assert list(values) == ["notes", "prefs"]
    assert values["prefs"].value == {"tone": "brief"}
    assert values["prefs"].label == "trusted"
    assert infos == [
        StateKeyInfo(key="notes", size=33, version=2, label="unknown", ephemeral=False),
        StateKeyInfo(key="prefs", size=16, version=1, label="trusted", ephemeral=False),
    ]
    assert seen[0].url.path == "/v1/agents/support/users/u_123/state"
    assert seen[0].url.params["prefix"] == ""
    assert seen[1].url.params["prefix"] == "pr"


@pytest.mark.parametrize("mode", MODES)
def test_set_names_the_version_it_read_and_its_edit_id(mode):
    seen: list[httpx.Request] = []
    change = _call(
        mode,
        _answer(
            200,
            {"outcome": "applied", "key": "notes", "value_version": 3, "state_version": 7},
            seen,
        ),
        _user,
        "set",
        "notes",
        {"plan": "pro"},
        expect_version=2,
        edit_id="e-123",
        cause="support fixed the plan",
    )

    assert change == StateChange(state_version=7, value_version=3, changed=True)
    (request,) = seen
    assert request.method == "PUT"
    assert request.url.path == "/v1/agents/support/users/u_123/state/value"
    assert request.headers["Content-Type"] == "application/json"
    assert json.loads(request.content) == {
        "key": "notes",
        "value": {"plan": "pro"},
        "expect_version": 2,
        "edit_id": "e-123",
        "cause": "support fixed the plan",
    }


@pytest.mark.parametrize("mode", MODES)
def test_set_new_creates_a_key_and_an_equal_value_is_unchanged(mode):
    seen: list[httpx.Request] = []
    change = _call(
        mode,
        _answer(
            200,
            {"outcome": "unchanged", "key": "notes", "value_version": 1, "state_version": 4},
            seen,
        ),
        _user,
        "set",
        "notes",
        "hi",
        expect_version="new",
        edit_id="e-1",
    )

    assert change == StateChange(state_version=4, value_version=1, changed=False)
    assert json.loads(seen[0].content) == {
        "key": "notes",
        "value": "hi",
        "expect_version": "new",
        "edit_id": "e-1",
        "cause": None,
    }


@pytest.mark.parametrize("mode", MODES)
def test_delete_sends_its_version_in_the_body(mode):
    seen: list[httpx.Request] = []
    change = _call(
        mode,
        _answer(
            200,
            {"outcome": "applied", "key": "notes", "value_version": None, "state_version": 8},
            seen,
        ),
        _instance,
        "delete",
        "notes",
        expect_version=3,
        edit_id="e-124",
    )

    assert change == StateChange(state_version=8, value_version=None, changed=True)
    (request,) = seen
    assert request.method == "DELETE"
    assert json.loads(request.content) == {
        "key": "notes",
        "expect_version": 3,
        "edit_id": "e-124",
        "cause": None,
    }


@pytest.mark.parametrize("client_cls", [Client, AsyncClient])
@pytest.mark.parametrize("method", ["set", "delete"])
def test_a_change_needs_expect_version_and_edit_id(client_cls, method):
    store = client_cls("http://gateway.test").agent("a").user("u").state
    args = ("notes", "v") if method == "set" else ("notes",)

    with pytest.raises(TypeError):
        getattr(store, method)(*args, edit_id="e-1")
    with pytest.raises(TypeError):
        getattr(store, method)(*args, expect_version=1)


@pytest.mark.parametrize("mode", MODES)
def test_a_stale_version_raises_state_conflict_error(mode):
    with pytest.raises(StateConflictError) as raised:
        _call(
            mode,
            _answer(
                409,
                {
                    "error": "notes changed since version 2",
                    "error_code": "STATE_CONFLICT",
                    "reason": "stale_version",
                    "key": "notes",
                    "current_version": 3,
                },
            ),
            _user,
            "set",
            "notes",
            "v",
            expect_version=2,
            edit_id="e-1",
        )

    assert raised.value.reason == "stale_version"
    assert raised.value.key == "notes"
    assert raised.value.current_version == 3
    assert "notes changed since version 2" in str(raised.value)
    assert isinstance(raised.value, AgentStateError)


@pytest.mark.parametrize("mode", MODES)
def test_a_rule_or_limit_raises_state_refused_error(mode):
    with pytest.raises(StateRefusedError) as raised:
        _call(
            mode,
            _answer(
                422,
                {
                    "error": "the value is over 65536 bytes",
                    "error_code": "STATE_REFUSED",
                    "reason": "value_limit",
                    "key": "notes",
                    "limit": "value_limit",
                },
            ),
            _user,
            "set",
            "notes",
            "v",
            expect_version=2,
            edit_id="e-1",
        )

    assert raised.value.reason == "value_limit"
    assert raised.value.key == "notes"
    assert raised.value.limit == "value_limit"


@pytest.mark.parametrize("mode", MODES)
def test_a_value_json_cant_carry_is_refused_before_it_is_sent(mode):
    seen: list[httpx.Request] = []
    with pytest.raises(StateRefusedError) as raised:
        _call(
            mode,
            _answer(200, {}, seen),
            _user,
            "set",
            "notes",
            float("nan"),
            expect_version=1,
            edit_id="e-1",
        )

    assert raised.value.reason == "not_json"
    assert seen == []


@pytest.mark.parametrize("mode", MODES)
def test_state_turned_off_is_unavailable(mode):
    with pytest.raises(AgentInstancesUnavailableError) as raised:
        _call(
            mode,
            _answer(
                404,
                {"error": "instance state is off", "error_code": "INSTANCE_STATE_NOT_ENABLED"},
            ),
            _user,
            "get_entry",
            "notes",
        )

    assert raised.value.reason == "unsupported_runtime"


@pytest.mark.parametrize("mode", MODES)
def test_any_other_refusal_is_an_agent_instance_error(mode):
    with pytest.raises(AgentInstanceError) as raised:
        _call(
            mode,
            _answer(403, {"error": "viewers can't change state", "error_code": "FORBIDDEN"}),
            _user,
            "delete",
            "notes",
            expect_version=1,
            edit_id="e-1",
        )

    assert raised.value.code == "FORBIDDEN"
    assert raised.value.retryable is False
    assert "viewers can't change state" in str(raised.value)


@pytest.mark.parametrize("mode", MODES)
def test_history_lists_the_change_log_newest_first(mode):
    seen: list[httpx.Request] = []
    body = {
        "state_version": 8,
        "versions": [
            {
                "number": 8,
                "keys": ["notes"],
                "actor": "api:key-1",
                "cause": "support fixed the plan",
                "created_at": "2026-12-11T10:00:00.123Z",
                "edit_id": "e-124",
                "model_proposed": False,
                "run_id": None,
                "step": None,
            },
            {
                "number": 7,
                "keys": ["notes", "prefs"],
                "actor": "run:r-1/state:set:notes:abc:0",
                "cause": None,
                "created_at": "2026-12-11T09:59:00Z",
                "edit_id": None,
                "model_proposed": True,
                "run_id": "r-1",
                "step": "tool:note:call_1",
            },
        ],
    }

    versions = _call(
        mode, _answer(200, body, seen), _user, "history", "notes", run="r-1", limit=10, before=9
    )

    assert versions == [
        StateVersion(
            number=8,
            keys=("notes",),
            actor="api:key-1",
            cause="support fixed the plan",
            created_at=datetime(2026, 12, 11, 10, 0, 0, 123000, tzinfo=timezone.utc),
            edit_id="e-124",
            model_proposed=False,
        ),
        StateVersion(
            number=7,
            keys=("notes", "prefs"),
            actor="run:r-1/state:set:notes:abc:0",
            cause="",
            created_at=datetime(2026, 12, 11, 9, 59, tzinfo=timezone.utc),
            edit_id=None,
            model_proposed=True,
        ),
    ]
    params = seen[0].url.params
    assert seen[0].url.path == "/v1/agents/support/users/u_123/state/history"
    assert (params["key"], params["run"], params["limit"], params["before"]) == (
        "notes",
        "r-1",
        "10",
        "9",
    )


@pytest.mark.parametrize("mode", MODES)
def test_history_of_every_key_sends_only_the_limit(mode):
    seen: list[httpx.Request] = []
    _call(mode, _answer(200, {"state_version": 0, "versions": []}, seen), _user, "history")

    assert dict(seen[0].url.params) == {"limit": "50"}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("reason", ["key_rule", "not_json", "no_value", "expect_version_required"])
def test_a_bad_request_for_a_rule_of_state_raises_state_refused_error(mode, reason):
    with pytest.raises(StateRefusedError) as raised:
        _call(
            mode,
            _answer(400, {"error": "refused", "error_code": "INVALID_REQUEST", "reason": reason}),
            _user,
            "set",
            "notes",
            "v",
            expect_version=1,
            edit_id="e-1",
        )

    assert (raised.value.reason, raised.value.key) == (reason, "notes")
    assert (raised.value.code, raised.value.retryable) == ("STATE_REFUSED", False)


@pytest.mark.parametrize("mode", MODES)
def test_a_bad_request_that_isnt_a_rule_of_state_stays_an_agent_instance_error(mode):
    with pytest.raises(AgentInstanceError) as raised:
        _call(
            mode,
            _answer(
                400,
                {
                    "error": "edit_id is required",
                    "error_code": "INVALID_REQUEST",
                    "reason": "edit_id_required",
                },
            ),
            _user,
            "delete",
            "notes",
            expect_version=1,
            edit_id="e-1",
        )

    assert not isinstance(raised.value, AgentStateError)
    assert (raised.value.code, raised.value.retryable) == ("INVALID_REQUEST", False)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("method", ["set", "delete"])
def test_a_key_the_runtime_would_refuse_is_refused_before_it_is_sent(mode, method):
    seen: list[httpx.Request] = []
    args = ("../notes", "v") if method == "set" else ("../notes",)
    with pytest.raises(StateRefusedError) as raised:
        _call(mode, _answer(200, {}, seen), _user, method, *args, expect_version=1, edit_id="e-1")

    assert (raised.value.reason, raised.value.key) == ("key_rule", "../notes")
    assert seen == []


@pytest.mark.parametrize("mode", MODES)
def test_an_outage_is_a_retryable_agent_instance_error_not_a_refusal(mode):
    with pytest.raises(AgentInstanceError) as raised:
        _call(
            mode,
            _answer(503, {"error": "the engine is unavailable", "error_code": "UNAVAILABLE"}),
            _user,
            "get_entry",
            "notes",
        )

    assert not isinstance(raised.value, AgentStateError)
    assert (raised.value.code, raised.value.retryable) == ("UNAVAILABLE", True)
