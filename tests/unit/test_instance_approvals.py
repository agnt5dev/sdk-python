"""The customer's backend lists and answers an agent instance's approval
requests through ``client.agent(name).instance(key).approvals`` or
``.user(user_id).approvals``."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from datetime import datetime, timezone
from typing import Any, Callable

import httpx
import pytest

import agnt5
from agnt5._approvals import (
    ApprovalOutcome,
    ApprovalRequest,
    AsyncInstanceApprovals,
    InstanceApprovals,
)
from agnt5.client import AsyncClient, Client
from agnt5.exceptions import (
    ApprovalConflictError,
    ApprovalNotFoundError,
    ApproverNotAllowedError,
    ToolPolicyError,
)

MODES = ["sync", "async"]

Handler = Callable[[httpx.Request], httpx.Response]

WAITING = {
    "approval_id": "apr-1",
    "token": "tok-1",
    "run_id": "run-1",
    "thread_id": "thread-1",
    "step_id": "step-1",
    "tool": "request_review",
    "arguments": {"pr": 42, "reviewer": "sam"},
    "untrusted_by": None,
    "asked": ["principals", "approvers"],
    "expires_at": "2026-12-14T10:00:00Z",
    "state": "waiting",
    "call": None,
    "wait_id": "wait-1",
}

OUTCOME = {
    "approval_id": "apr-1",
    "state": "approved",
    "decided_by": "u_123",
    "channel": "api",
    "replayed": False,
}


def _answering(response: httpx.Response, seen: list[httpx.Request] | None = None) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return response

    return handler


def _call(
    mode: str,
    handler: Handler,
    pick: Callable[[Any], Any],
    method: str,
    *args: Any,
    client_kwargs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Pick a handle from a sync or async client and call one of its
    ``approvals`` methods."""
    client_kwargs = client_kwargs or {}
    if mode == "sync":
        client = Client("http://gateway.test", **client_kwargs)
        client.close()
        client._client = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            return getattr(pick(client).approvals, method)(*args, **kwargs)
        finally:
            client.close()

    async def go() -> Any:
        client = AsyncClient("http://gateway.test", **client_kwargs)
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            return await getattr(pick(client).approvals, method)(*args, **kwargs)
        finally:
            await client.close()

    return asyncio.run(go())


def _repo(client: Any) -> Any:
    return client.agent("triager").instance("acme/api")


def _user(client: Any) -> Any:
    return client.agent("support").user("u_123")


# The handles


def test_every_instance_handle_has_the_specs_approvals() -> None:
    sync_agent = Client("http://gateway.test").agent("triager")
    async_agent = AsyncClient("http://gateway.test").agent("triager")
    assert type(sync_agent.instance("acme/api").approvals) is InstanceApprovals
    assert type(sync_agent.user("u_1").approvals) is InstanceApprovals
    assert type(async_agent.instance("acme/api").approvals) is AsyncInstanceApprovals
    assert type(async_agent.user("u_1").approvals) is AsyncInstanceApprovals


def test_getting_approvals_sends_nothing() -> None:
    seen: list[httpx.Request] = []
    client = Client("http://gateway.test")
    client.close()
    client._client = httpx.Client(
        transport=httpx.MockTransport(_answering(httpx.Response(200), seen))
    )
    _repo(client).approvals
    _user(client).approvals
    client.close()
    assert seen == []


# pending


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("pick", "path"),
    [
        (_repo, b"/v1/agents/triager/instances/acme%2Fapi/approvals?state=waiting"),
        (_user, b"/v1/agents/support/users/u_123/approvals?state=waiting"),
    ],
)
def test_pending_asks_for_the_waiting_requests(mode: str, pick: Any, path: bytes) -> None:
    seen: list[httpx.Request] = []
    _call(mode, _answering(httpx.Response(200, json={"approvals": []}), seen), pick, "pending")
    assert len(seen) == 1
    assert seen[0].method == "GET"
    assert seen[0].url.raw_path == path


@pytest.mark.parametrize("mode", MODES)
def test_pending_returns_the_requests_in_the_gateways_order(mode: str) -> None:
    second = {**WAITING, "approval_id": "apr-2", "token": "tok-2"}
    response = httpx.Response(200, json={"approvals": [WAITING, second]})
    pending = _call(mode, _answering(response), _user, "pending")
    assert [request.approval_id for request in pending] == ["apr-1", "apr-2"]
    assert all(type(request) is ApprovalRequest for request in pending)


@pytest.mark.parametrize("mode", MODES)
def test_pending_with_nothing_waiting_is_empty(mode: str) -> None:
    response = httpx.Response(200, json={"approvals": []})
    assert _call(mode, _answering(response), _user, "pending") == []


@pytest.mark.parametrize("mode", MODES)
def test_the_clients_auth_and_tenant_headers_are_sent(mode: str) -> None:
    seen: list[httpx.Request] = []
    _call(
        mode,
        _answering(httpx.Response(200, json={"approvals": []}), seen),
        _repo,
        "pending",
        client_kwargs={"api_key": "agnt5_sk_test", "tenant_id": "tenant-1"},
    )
    assert seen[0].headers["X-API-KEY"] == "agnt5_sk_test"
    assert seen[0].headers["X-TENANT-ID"] == "tenant-1"


# A request's fields


def test_a_request_reads_every_field() -> None:
    request = ApprovalRequest._from_json(WAITING)
    assert request == ApprovalRequest(
        approval_id="apr-1",
        token="tok-1",
        run_id="run-1",
        thread_id="thread-1",
        step_id="step-1",
        tool="request_review",
        arguments={"pr": 42, "reviewer": "sam"},
        untrusted_by=None,
        asked=("principals", "approvers"),
        expires_at=datetime(2026, 12, 14, 10, 0, tzinfo=timezone.utc),
        state="waiting",
        call=None,
    )


def test_a_request_no_longer_waiting_has_an_empty_token() -> None:
    request = ApprovalRequest._from_json(
        {**WAITING, "token": None, "state": "approved", "call": "ran"}
    )
    assert request.token == ""
    assert request.state == "approved"
    assert request.call == "ran"


def test_a_request_made_before_expiry_existed_has_no_expiry() -> None:
    assert ApprovalRequest._from_json({**WAITING, "expires_at": None}).expires_at is None


def test_an_expiry_with_nanoseconds_or_an_offset_is_read() -> None:
    nanos = ApprovalRequest._from_json({**WAITING, "expires_at": "2026-12-14T10:00:00.123456789Z"})
    assert nanos.expires_at == datetime(2026, 12, 14, 10, 0, 0, 123456, tzinfo=timezone.utc)
    offset = ApprovalRequest._from_json({**WAITING, "expires_at": "2026-12-14T12:00:00+02:00"})
    assert offset.expires_at == datetime(2026, 12, 14, 10, 0, tzinfo=timezone.utc)


def test_a_request_ignores_fields_it_doesnt_know() -> None:
    request = ApprovalRequest._from_json({**WAITING, "something_new": {"x": 1}})
    assert request.approval_id == "apr-1"
    assert not hasattr(request, "wait_id")


def test_the_types_are_frozen_and_have_the_specs_fields() -> None:
    assert [field.name for field in dataclasses.fields(ApprovalRequest)] == [
        "approval_id",
        "token",
        "run_id",
        "thread_id",
        "step_id",
        "tool",
        "arguments",
        "untrusted_by",
        "asked",
        "expires_at",
        "state",
        "call",
    ]
    assert [field.name for field in dataclasses.fields(ApprovalOutcome)] == [
        "approval_id",
        "state",
        "decided_by",
        "channel",
    ]
    request = ApprovalRequest._from_json(WAITING)
    with pytest.raises(dataclasses.FrozenInstanceError):
        request.token = "other"  # type: ignore[misc]
    outcome = ApprovalOutcome._from_json(OUTCOME)
    with pytest.raises(dataclasses.FrozenInstanceError):
        outcome.state = "rejected"  # type: ignore[misc]


def test_the_new_names_are_exported_from_agnt5() -> None:
    for name, value in [
        ("ApprovalRequest", ApprovalRequest),
        ("ApprovalOutcome", ApprovalOutcome),
        ("ApprovalNotFoundError", ApprovalNotFoundError),
        ("ApprovalConflictError", ApprovalConflictError),
        ("ApproverNotAllowedError", ApproverNotAllowedError),
    ]:
        assert getattr(agnt5, name) is value
        assert name in agnt5.__all__


# get


@pytest.mark.parametrize("mode", MODES)
def test_get_reads_one_request(mode: str) -> None:
    seen: list[httpx.Request] = []
    response = httpx.Response(200, json={**WAITING, "state": "approved", "token": None})
    request = _call(mode, _answering(response, seen), _repo, "get", "apr-1")
    assert seen[0].method == "GET"
    assert seen[0].url.raw_path == b"/v1/agents/triager/instances/acme%2Fapi/approvals/apr-1"
    assert request.approval_id == "apr-1"
    assert request.state == "approved"


@pytest.mark.parametrize("mode", MODES)
def test_an_approval_id_is_one_path_segment(mode: str) -> None:
    seen: list[httpx.Request] = []
    _call(mode, _answering(httpx.Response(200, json=WAITING), seen), _user, "get", "a/b?c")
    assert seen[0].url.raw_path == b"/v1/agents/support/users/u_123/approvals/a%2Fb%3Fc"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("method", ["get", "answer"])
def test_an_empty_approval_id_is_a_value_error(mode: str, method: str) -> None:
    seen: list[httpx.Request] = []
    kwargs = {"approve": True, "token": "tok-1"} if method == "answer" else {}
    with pytest.raises(ValueError):
        _call(
            mode, _answering(httpx.Response(200, json=WAITING), seen), _user, method, " ", **kwargs
        )
    assert seen == []


# answer


@pytest.mark.parametrize("mode", MODES)
def test_answer_posts_the_decision_and_token(mode: str) -> None:
    seen: list[httpx.Request] = []
    outcome = _call(
        mode,
        _answering(httpx.Response(200, json=OUTCOME), seen),
        _user,
        "answer",
        "apr-1",
        approve=True,
        token="tok-1",
    )
    assert seen[0].method == "POST"
    assert seen[0].url.raw_path == b"/v1/agents/support/users/u_123/approvals/apr-1/answer"
    assert json.loads(seen[0].content) == {"approve": True, "token": "tok-1"}
    assert outcome == ApprovalOutcome(
        approval_id="apr-1", state="approved", decided_by="u_123", channel="api"
    )


@pytest.mark.parametrize("mode", MODES)
def test_answer_names_the_principal_only_when_given(mode: str) -> None:
    seen: list[httpx.Request] = []
    _call(
        mode,
        _answering(httpx.Response(200, json={**OUTCOME, "state": "rejected"}), seen),
        _repo,
        "answer",
        "apr-1",
        approve=False,
        token="tok-1",
        principal="u_sam",
    )
    assert json.loads(seen[0].content) == {"approve": False, "token": "tok-1", "principal": "u_sam"}


@pytest.mark.parametrize("mode", MODES)
def test_each_answer_sends_a_new_idempotency_key(mode: str) -> None:
    seen: list[httpx.Request] = []
    for _ in range(2):
        _call(
            mode,
            _answering(httpx.Response(200, json=OUTCOME), seen),
            _user,
            "answer",
            "apr-1",
            approve=True,
            token="tok-1",
        )
    first, second = (request.headers.get_list("Idempotency-Key") for request in seen)
    assert len(first) == 1 and len(second) == 1
    assert first[0] and first[0] != second[0]


@pytest.mark.parametrize("mode", MODES)
def test_a_replayed_answer_returns_the_same_outcome(mode: str) -> None:
    response = httpx.Response(200, json={**OUTCOME, "replayed": True})
    outcome = _call(mode, _answering(response), _user, "answer", "apr-1", approve=True, token="t")
    assert outcome == ApprovalOutcome._from_json(OUTCOME)


# The errors


def _refusal(status: int, code: str | None, **extra: Any) -> httpx.Response:
    body: dict[str, Any] = {"error": "the gateway says why", **extra}
    if code is not None:
        body["code"] = code
    return httpx.Response(status, json=body)


ANSWER = ("answer", ("apr-1",), {"approve": True, "token": "tok-1"})
GET = ("get", ("apr-1",), {})


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(("method", "args", "kwargs"), [GET, ANSWER])
def test_an_unknown_request_raises_approval_not_found_error(
    mode: str, method: str, args: tuple, kwargs: dict
) -> None:
    with pytest.raises(ApprovalNotFoundError) as raised:
        _call(mode, _answering(_refusal(404, "not_found")), _user, method, *args, **kwargs)
    error = raised.value
    assert isinstance(error, ToolPolicyError)
    assert error.approval_id == "apr-1"
    assert error.code == "not_found"
    assert error.retryable is False
    assert "apr-1" in str(error)


@pytest.mark.parametrize("mode", MODES)
def test_a_not_found_listing_is_the_clients_http_error(mode: str) -> None:
    # The listing names no request, so a 404 there is about the agent or the
    # instance, not a request.
    with pytest.raises(httpx.HTTPStatusError) as raised:
        _call(mode, _answering(_refusal(404, "not_found")), _user, "pending")
    assert raised.value.response.status_code == 404


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(("method", "args", "kwargs"), [GET, ANSWER])
def test_a_404_without_the_not_found_code_is_the_clients_http_error(
    mode: str, method: str, args: tuple, kwargs: dict
) -> None:
    # Such as a runtime with the approvals routes turned off.
    for response in (httpx.Response(404, text="Not Found"), _refusal(404, None)):
        with pytest.raises(httpx.HTTPStatusError):
            _call(mode, _answering(response), _user, method, *args, **kwargs)


@pytest.mark.parametrize("mode", MODES)
def test_a_lost_race_raises_approval_conflict_error_with_the_winner(mode: str) -> None:
    winner = {
        "approval_id": "apr-1",
        "state": "expired",
        "decided_by": "agnt5",
        "channel": "expiry",
    }
    response = _refusal(409, "conflict", winner=winner)
    with pytest.raises(ApprovalConflictError) as raised:
        _call(mode, _answering(response), _user, "answer", "apr-1", approve=True, token="tok-1")
    error = raised.value
    assert isinstance(error, ToolPolicyError)
    assert error.winner == ApprovalOutcome(
        approval_id="apr-1", state="expired", decided_by="agnt5", channel="expiry"
    )
    assert error.code == "conflict"
    assert error.retryable is False
    assert "expired" in str(error)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(("method", "args", "kwargs"), [("pending", (), {}), GET, ANSWER])
def test_a_caller_who_cant_answer_raises_approver_not_allowed_error(
    mode: str, method: str, args: tuple, kwargs: dict
) -> None:
    response = _refusal(403, "approver_not_allowed")
    with pytest.raises(ApproverNotAllowedError) as raised:
        _call(mode, _answering(response), _user, method, *args, **kwargs)
    error = raised.value
    assert isinstance(error, ToolPolicyError)
    assert error.code == "approver_not_allowed"
    assert error.retryable is False
    assert "approvals" in str(error)


@pytest.mark.parametrize("mode", MODES)
def test_a_wrong_token_raises_a_tool_policy_error_with_its_code(mode: str) -> None:
    response = _refusal(403, "invalid_token")
    with pytest.raises(ToolPolicyError) as raised:
        _call(mode, _answering(response), _user, "answer", "apr-1", approve=True, token="nope")
    error = raised.value
    assert type(error) is ToolPolicyError
    assert error.code == "invalid_token"
    assert error.retryable is False
    assert "token" in str(error)
    assert "nope" not in str(error)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "make",
    [
        lambda: _refusal(409, "idempotency_conflict"),
        lambda: _refusal(500, "internal"),
        lambda: httpx.Response(502, text="Bad Gateway"),
    ],
    ids=["other-409", "500", "502-text"],
)
def test_any_other_refusal_is_the_clients_http_error(
    mode: str, make: Callable[[], httpx.Response]
) -> None:
    response = make()
    with pytest.raises(httpx.HTTPStatusError) as raised:
        _call(mode, _answering(response), _user, "answer", "apr-1", approve=True, token="tok-1")
    assert raised.value.response.status_code == response.status_code
