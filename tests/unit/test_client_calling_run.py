"""A call made from inside a run names that run, and a per-user agent's
answer keeps the id of the message it accepted."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from agnt5._telemetry import run_scope
from agnt5.batch import BatchItemInput
from agnt5.client import AsyncClient, Client
from agnt5.context import Context, _current_context, set_current_context
from agnt5.responses import RunStatus, parse_run_response

RUN_ANSWER = {"run_id": "run-2", "status": "completed", "output": "ok"}
SUBMIT_ANSWER = {"run_id": "run-2", "status": "queued"}
BATCH_ANSWER = {"batch_id": "batch-1", "status": "queued", "run_ids": ["run-2"]}
STREAM_BODY = 'event: run.completed\nid: done\ndata: {"output_data": "ok"}\n\n'


def _gateway(seen: list[httpx.Request]):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path
        if path.endswith("/submit"):
            return httpx.Response(202, json=SUBMIT_ANSWER)
        if path.endswith("/batch"):
            return httpx.Response(202, json=BATCH_ANSWER)
        if path.endswith("/stream"):
            return httpx.Response(
                200, text=STREAM_BODY, headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(200, json=RUN_ANSWER)

    return handler


def _sync_client(seen: list[httpx.Request]) -> Client:
    client = Client("http://gateway.test")
    client.close()
    client._client = httpx.Client(transport=httpx.MockTransport(_gateway(seen)))
    return client


def _calls(client: Client) -> None:
    client.run("support", {"message": "hi"}, component_type="agent")
    client.submit("support", {"message": "hi"}, component_type="agent")
    list(client.stream_events("support", {"message": "hi"}, component_type="agent"))
    client.batch("support", [{"message": "hi"}])


class _InRun:
    """Make the calls inside a run's context, as a handler would."""

    def __init__(self, run_id: str, root_run_id: str | None = None) -> None:
        metadata = {"root_run_id": root_run_id} if root_run_id else {}
        self._ctx = Context(
            run_id=run_id,
            correlation_id="corr-1",
            parent_correlation_id="",
            trace_metadata=metadata,
        )

    def __enter__(self) -> None:
        self._token = set_current_context(self._ctx)

    def __exit__(self, *_: object) -> None:
        _current_context.reset(self._token)


def test_a_call_from_inside_a_run_names_the_run_and_its_root() -> None:
    seen: list[httpx.Request] = []
    client = _sync_client(seen)
    try:
        with _InRun("run-1", root_run_id="run-0"):
            _calls(client)
    finally:
        client.close()
    assert len(seen) == 4
    for request in seen:
        assert request.headers["X-Parent-Run-ID"] == "run-1", request.url
        assert request.headers["X-Root-Run-ID"] == "run-0", request.url


def test_a_batchs_own_parent_wins() -> None:
    seen: list[httpx.Request] = []
    client = _sync_client(seen)
    named = {"parent_run_id": "run-9"}
    try:
        with _InRun("run-1"):
            client.batch("support", [{"message": "hi"}], metadata=named)
            client.batch("support", [{}, BatchItemInput(input={}, metadata=named)])
    finally:
        client.close()
    for request in seen:
        assert "X-Parent-Run-ID" not in request.headers
        assert "run-9" in request.content.decode()


def test_a_batch_items_own_parent_leaves_the_others_the_calling_run() -> None:
    seen: list[httpx.Request] = []
    client = _sync_client(seen)
    kept = BatchItemInput(input={}, metadata={"tag": "a"})
    try:
        with _InRun("run-1", "run-0"):
            client.batch(
                "support",
                [BatchItemInput(input={}, metadata={"parent_run_id": "run-9"}), kept, {}],
            )
    finally:
        client.close()
    assert "X-Parent-Run-ID" not in seen[0].headers
    calling = {"parent_run_id": "run-1", "root_run_id": "run-0"}
    assert [item.get("metadata") for item in json.loads(seen[0].content)["items"]] == [
        {"parent_run_id": "run-9"},
        {"tag": "a", **calling},
        calling,
    ]
    assert kept.metadata == {"tag": "a"}


def test_a_run_with_no_known_root_is_its_own_root() -> None:
    seen: list[httpx.Request] = []
    client = _sync_client(seen)
    try:
        with run_scope("run-1"):
            client.run("support", {"message": "hi"}, component_type="agent")
    finally:
        client.close()
    assert seen[0].headers["X-Parent-Run-ID"] == "run-1"
    assert seen[0].headers["X-Root-Run-ID"] == "run-1"


def test_a_call_from_outside_a_run_names_none() -> None:
    seen: list[httpx.Request] = []
    client = _sync_client(seen)
    try:
        _calls(client)
    finally:
        client.close()
    for request in seen:
        assert "X-Parent-Run-ID" not in request.headers
        assert "X-Root-Run-ID" not in request.headers


def test_headers_the_caller_sets_win() -> None:
    seen: list[httpx.Request] = []
    client = _sync_client(seen)
    try:
        with _InRun("run-1"):
            client.run(
                "support",
                {"message": "hi"},
                component_type="agent",
                headers={"X-Parent-Run-ID": "run-9"},
            )
    finally:
        client.close()
    assert seen[0].headers["X-Parent-Run-ID"] == "run-9"


def test_headers_the_caller_sets_win_whatever_their_case() -> None:
    seen: list[httpx.Request] = []
    client = _sync_client(seen)
    try:
        with _InRun("run-1"):
            client.run(
                "support",
                {"message": "hi"},
                component_type="agent",
                headers={"x-parent-run-id": "run-9", "x-root-run-id": "run-8"},
            )
    finally:
        client.close()
    assert seen[0].headers.get_list("x-parent-run-id") == ["run-9"]
    assert seen[0].headers.get_list("x-root-run-id") == ["run-8"]


@pytest.mark.asyncio
async def test_an_async_call_from_inside_a_run_names_the_run() -> None:
    seen: list[httpx.Request] = []
    client = AsyncClient("http://gateway.test")
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(_gateway(seen)))
    try:
        with _InRun("run-1", root_run_id="run-0"):
            await client.run("support", {"message": "hi"}, component_type="agent")
            await client.submit("support", {"message": "hi"}, component_type="agent")
            async for _ in client.stream_events(
                "support", {"message": "hi"}, component_type="agent"
            ):
                pass
    finally:
        await client.close()
    assert len(seen) == 3
    for request in seen:
        assert request.headers["X-Parent-Run-ID"] == "run-1", request.url
        assert request.headers["X-Root-Run-ID"] == "run-0", request.url


def test_a_per_user_agents_answer_keeps_its_message_id() -> None:
    queued = parse_run_response({"status": "queued", "item_id": "item-1"})
    assert queued.item_id == "item-1"
    assert queued.run_id == ""
    assert queued.status == RunStatus.QUEUED
    assert queued.is_pending

    pending = parse_run_response({"status": "pending", "item_id": "item-1", "run_id": "run-2"})
    assert (pending.item_id, pending.run_id) == ("item-1", "run-2")
    assert pending.is_pending

    # A gateway from before keyed runs waited answered `accepted`: it is a
    # message still in progress, not a failure or an empty success.
    accepted = parse_run_response({"status": "accepted", "item_id": "item-1"})
    assert accepted.status == RunStatus.ACCEPTED
    assert accepted.status_code == 202
    assert accepted.is_pending
    assert not accepted.is_success

    plain = parse_run_response(json.loads(json.dumps(RUN_ANSWER)))
    assert plain.item_id is None


def test_a_call_from_a_users_run_carries_its_lease_and_no_other_call_does(monkeypatch) -> None:
    """Quality: high. Without the lease a child run acts for nobody, and one sent
    from another run would make it act for somebody else."""
    from agnt5 import _connected_accounts

    monkeypatch.setattr(_connected_accounts, "_run_lease", {"run-1": "signed-lease"}.get)
    seen: list[httpx.Request] = []
    client = _sync_client(seen)
    try:
        with _InRun("run-1"):
            _calls(client)
        with _InRun("run-2"):
            _calls(client)
        _calls(client)
    finally:
        client.close()
    leases = [request.headers.get("X-Agnt5-Run-Lease") for request in seen]
    assert leases == ["signed-lease"] * 4 + [None] * 8


def test_a_batch_from_a_users_run_carries_its_lease(monkeypatch) -> None:
    """Quality: high. A batch's runs act for the user too, and only for theirs."""
    from agnt5 import _connected_accounts
    from agnt5.batch import BatchResult

    monkeypatch.setattr(_connected_accounts, "_run_lease", {"run-1": "signed-lease"}.get)
    monkeypatch.setattr(BatchResult, "from_dict", lambda body: body)
    seen: list[httpx.Request] = []
    client = _sync_client(seen)

    async def async_batch() -> None:
        async_client = AsyncClient("http://gateway.test")
        async_client._client = httpx.AsyncClient(transport=httpx.MockTransport(_gateway(seen)))
        await async_client.batch("add", [{}])
        await async_client.close()

    try:
        for run_id in ("run-1", "run-2"):
            with _InRun(run_id):
                client.batch("add", [{}])
                asyncio.run(async_batch())
    finally:
        client.close()
    leases = [request.headers.get("X-Agnt5-Run-Lease") for request in seen]
    assert leases == ["signed-lease"] * 2 + [None] * 2


@pytest.mark.parametrize("kind", ["tool", "function", "scorer"])
async def test_a_call_from_a_plain_def_handler_names_its_run_and_carries_the_lease(
    monkeypatch, kind
) -> None:
    from agnt5 import _connected_accounts, scorer, tool
    from agnt5.function import FunctionRegistry, function
    from agnt5.scorer import ScorerRegistry

    monkeypatch.setattr(_connected_accounts, "_run_lease", {"run-1": "signed-lease"}.get)
    seen: list[httpx.Request] = []
    client = _sync_client(seen)
    name = f"plain_{kind}"

    def starts_a_child(ctx):
        client.run("child", {})

    if kind == "tool":
        handler = tool(name=name, durable=False)(starts_a_child).handler
    elif kind == "function":
        function(name=name)(starts_a_child)
        handler = FunctionRegistry.get(name).handler
    else:
        scorer(name=name)(starts_a_child)
        handler = ScorerRegistry.get(name).handler

    try:
        with _InRun("run-1"):
            await handler(None)
    finally:
        client.close()
    assert seen
    for request in seen:
        assert request.headers.get("X-Agnt5-Run-Lease") == "signed-lease", request.url
