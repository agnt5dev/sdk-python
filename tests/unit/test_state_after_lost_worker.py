"""``ctx.state`` after a run moves to another worker.

A finished step isn't run again: its result comes back from the runtime. What
the step did to ``ctx.state`` has to come back with it, or the workflow goes on
from state it never had.
"""

import asyncio
import base64
import dataclasses
import json
from types import SimpleNamespace

import pytest

from agnt5 import step
from agnt5._serialization import serialize
from agnt5._state_adapter import StateAdapter
from agnt5.activation import (
    ActivationClient,
    ActivationCompletionReceipt,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationFailureReceipt,
    activation_id,
)
from agnt5.context import Context
from agnt5.worker._executors import ExecutorMixin

BASE = {
    "project_id": "project-1",
    "worker_session_id": "session-1",
    "lease_id": "lease-1",
    "activation_artifact_sha256": base64.b64encode(b"a" * 32).decode(),
    "activation_definition_version": "v1",
    "activation_definition_config": '["object",[]]',
    "component_name": "workflow",
    "durable_suspension_v1": "true",
    "durable_activation_v1": "true",
    # sdk-core adds it when the runtime hands recorded evidence back.
    "activation_replay_evidence_v1": "true",
}


class Killed(BaseException):
    """The worker process is gone: nothing after this line runs or is recorded."""


class Runtime:
    """The runtime's record of one run, which outlives its workers.

    It keeps what a completion carried and hands all of it back on a replay.
    ``replay_evidence`` is how: a decision without that field drops it.
    """

    def __init__(self):
        self.completed = {}
        # Steps that ended in a final failure, with what the failure carried.
        self.failed = {}
        # Every item a step sent, whether the step finished or failed.
        self.sent = []
        self.attempts = {}
        self.executed = []
        self._keys = {}

    async def begin(self, request):
        key = request.stable_key
        aid = activation_id(
            request.project_id, request.run_id, request.parent_activation_id, request.kind, key
        )
        self._keys[aid] = key
        if key in self.completed:
            output, evidence = self.completed[key]
            returned = _returned(evidence)
            return ActivationDecision(
                kind=ActivationDecisionKind.REPLAY,
                activation_id=aid,
                attempt=self.attempts[key],
                accepted_journal_offset=1,
                replay_output=output,
                **returned,
            )
        if key in self.failed:
            failure = self.failed[key]
            return ActivationDecision(
                kind=ActivationDecisionKind.UNKNOWN_OUTCOME,
                activation_id=aid,
                attempt=self.attempts[key],
                accepted_journal_offset=1,
                message=failure["error_code"],
                error_code=failure["error_code"],
                error_data=failure["error_data"],
                **_returned(failure["evidence"]),
            )
        self.executed.append(key)
        self.attempts[key] = self.attempts.get(key, 0) + 1
        return ActivationDecision(
            kind=ActivationDecisionKind.EXECUTE,
            activation_id=aid,
            attempt=self.attempts[key],
            accepted_journal_offset=1,
            fence_token=b"fence",
        )

    def completed_evidence(self, key):
        [evidence] = [items for name, (_, items) in self.completed.items() if name.endswith(key)]
        return evidence

    async def find_step(self, _project_id, _run_id, step_key):
        return step_key in self.completed

    async def complete(self, **request):
        key = self._keys[request["activation_id"]]
        self.completed[key] = (request["output"], request["evidence"])
        self.sent.extend(request["evidence"])
        return ActivationCompletionReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=2,
        )

    async def fail(self, **request):
        self.sent.extend(request["evidence"])
        if not request["retryable"]:
            self.failed[self._keys[request["activation_id"]]] = request
        return ActivationFailureReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=2,
            status="RETRY_READY" if request["retryable"] else "FAILED",
        )


def _returned(evidence):
    known = {field.name for field in dataclasses.fields(ActivationDecision)}
    return {"replay_evidence": evidence} if "replay_evidence" in known else {}


class _Worker(ExecutorMixin):
    """A new one for each dispatch, so nothing is kept in its memory."""

    def __init__(self, runtime):
        self._entity_state_adapter = StateAdapter()
        self._checkpoint_client = None
        self._rust_worker = None
        self.service_name = "test"
        self._runtime = runtime

    def _activation_client_for_metadata(self, _metadata):
        return ActivationClient(self._runtime)


@pytest.fixture(params=["pull", "push"])
def base(request):
    return {**BASE, "dispatch_mode": "pull"} if request.param == "pull" else dict(BASE)


@pytest.fixture(autouse=True)
def journal(monkeypatch):
    events = []

    async def record(self, event):
        events.append(event)

    async def record_batch(self, batch):
        events.extend(batch)

    monkeypatch.setattr(Context, "emit", lambda self, event: events.append(event))
    monkeypatch.setattr(Context, "emit_async", record)
    monkeypatch.setattr(Context, "emit_batch_async", record_batch)
    return events


async def dispatch(runtime, metadata, handler):
    request = SimpleNamespace(
        invocation_id="run-1",
        input_data=serialize({}),
        runtime_context=None,
        metadata=dict(metadata),
        session_id="",
        user_id="",
        attempt=0,
        is_streaming=False,
        component_name="workflow",
    )
    return await _Worker(runtime)._execute_workflow(
        SimpleNamespace(name="workflow", handler=handler), request.input_data, request
    )


async def resume(runtime, base, paused, handler, answer="yes"):
    """The dispatch a paused run gets once its question is answered."""
    metadata = {**base, **paused.metadata, "user_response": answer}
    return await dispatch(runtime, metadata, handler), metadata


async def lose_worker(runtime, metadata, handler):
    with pytest.raises(Killed):
        await dispatch(runtime, metadata, handler)


def output(response, journal):
    if response is not None and response.output_data:
        assert response.event_type == "run.completed", response.error_message
        return json.loads(response.output_data)
    ended = [event for event in journal if event.event_type in ("run.completed", "run.failed")]
    assert ended and ended[-1].event_type == "run.completed", ended
    return ended[-1].output_data


def failure(response, journal):
    """How a failed run ended: its error, and whether the runtime may try it again."""
    if response is not None:
        assert response.event_type == "run.failed", response.event_type
        code, metadata = response.metadata["error_code"], response.metadata
    else:
        ended = [event for event in journal if event.event_type in ("run.completed", "run.failed")]
        assert ended and ended[-1].event_type == "run.failed", ended
        code, metadata = ended[-1].error_code, ended[-1].metadata or {}
    return code, metadata.get("workerless_retryable") != "false"


def dies_once():
    """A step body that takes its worker down the first time it runs."""
    runs = []

    def body():
        runs.append(1)
        if len(runs) == 1:
            raise Killed
        return "shipped"

    return body


async def test_state_a_finished_step_set_is_there_on_the_next_worker(base, journal):
    ship = dies_once()

    async def handler(ctx):
        await ctx.step("pay", lambda: ctx.state.set("order", "paid"))
        await ctx.step("ship", ship)
        return ctx.state.get("order")

    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    finished = await dispatch(runtime, base, handler)

    assert runtime.executed.count("step:pay:0") == 1
    assert output(finished, journal) == "paid"


async def test_a_declared_steps_state_is_there_on_the_next_worker(base, journal):
    ship = dies_once()

    async def handler(ctx):
        @step(name="pay_declared")
        async def pay():
            await ctx.state.set_async("order", "paid")

        await ctx.step(pay)
        await ctx.step("ship", ship)
        return ctx.state.get("order")

    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    assert output(await dispatch(runtime, base, handler), journal) == "paid"


async def test_state_an_inner_step_set_comes_back_with_the_outer_one(base, journal):
    ship = dies_once()

    async def handler(ctx):
        async def checkout():
            await ctx.step("pay", lambda: ctx.state.set("order", "paid"))

        await ctx.step("checkout", checkout)
        await ctx.step("ship", ship)
        return ctx.state.get("order")

    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    assert output(await dispatch(runtime, base, handler), journal) == "paid"


async def test_a_worker_lost_after_a_pause_keeps_what_changed_since(base, journal):
    ship = dies_once()

    async def handler(ctx):
        await ctx.step(
            "place", lambda: (ctx.state.set("order", "placed"), ctx.state.set("hold", 1))
        )
        await ctx.wait_for_user("Pay?")
        await ctx.step("pay", lambda: (ctx.state.set("order", "paid"), ctx.state.delete("hold")))
        await ctx.step("ship", ship)
        return [ctx.state.get("order"), ctx.state.get("hold")]

    runtime = Runtime()
    paused = await dispatch(runtime, base, handler)
    # The run keeps its last pause's metadata until it ends, so a redelivery
    # carries the same answer and the state from before it.
    resumed = {**base, **paused.metadata, "user_response": "yes"}
    await lose_worker(runtime, resumed, handler)
    assert output(await dispatch(runtime, resumed, handler), journal) == ["paid", None]


async def test_steps_side_by_side_leave_the_value_that_was_set_last(base, journal):
    ship = dies_once()

    async def handler(ctx):
        second_set = asyncio.Event()

        async def first():
            ctx.state.set("winner", "first")
            # Sets its value first and finishes last.
            await second_set.wait()
            await asyncio.sleep(0.01)

        async def second():
            await asyncio.sleep(0)
            ctx.state.set("winner", "second")
            second_set.set()

        await ctx.parallel(
            ctx.step("first", first, key="first"), ctx.step("second", second, key="second")
        )
        before = ctx.state.get("winner")
        await ctx.step("ship", ship)
        return [before, ctx.state.get("winner")]

    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    assert output(await dispatch(runtime, base, handler), journal) == ["second", "second"]


# These two hold today. A fix must not break them.


async def test_state_from_a_try_that_never_finished_is_not_kept(base, journal):
    tries = []

    async def handler(ctx):
        def ship():
            tries.append(1)
            if len(tries) == 1:
                ctx.state.set("half_done", True)
                raise Killed

        await ctx.step("ship", ship)
        return ctx.state.get("half_done")

    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    assert output(await dispatch(runtime, base, handler), journal) is None


async def test_a_change_outside_a_step_is_made_once(base, journal):
    ship = dies_once()

    async def handler(ctx):
        # Outside a step, so the next worker runs it again.
        messages = ctx.state.get("messages") or []
        ctx.state.set("messages", [*messages, "hello"])
        await ctx.step("ship", ship)
        return ctx.state.get("messages")

    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    assert output(await dispatch(runtime, base, handler), journal) == ["hello"]


# After an answered question, with no worker lost.


async def test_a_step_wins_over_code_that_runs_again_after_an_answer(base, journal):
    async def handler(ctx):
        # Outside a step, so it runs again after the answer.
        ctx.state.set("status", "started")
        await ctx.step("pay", lambda: ctx.state.set("status", "paid"))
        await ctx.wait_for_user("Ship?")
        return ctx.state.get("status")

    runtime = Runtime()
    paused = await dispatch(runtime, base, handler)
    finished, _ = await resume(runtime, base, paused, handler)
    assert output(finished, journal) == "paid"


async def test_a_step_that_adds_to_a_list_adds_once_across_an_answer(base, journal):
    async def handler(ctx):
        def add():
            ctx.state.set("log", [*(ctx.state.get("log") or []), "step"])
            ctx.state.set("count", (ctx.state.get("count") or 0) + 1)

        await ctx.step("add", add)
        await ctx.wait_for_user("Go on?")
        return [ctx.state.get("log"), ctx.state.get("count")]

    runtime = Runtime()
    paused = await dispatch(runtime, base, handler)
    # The question saved the state the step had changed already.
    assert json.loads(paused.metadata["workflow_state"]) == {"log": ["step"], "count": 1}
    finished, _ = await resume(runtime, base, paused, handler)
    assert output(finished, journal) == [["step"], 1]


@pytest.mark.parametrize("recovery", [True, False])
async def test_a_change_outside_a_step_counts_after_an_answer_as_it_did(base, journal, recovery):
    async def handler(ctx):
        ctx.state.set("n", (ctx.state.get("n") or 0) + 1)
        await ctx.step("other", lambda: ctx.state.set("other", True))
        await ctx.wait_for_user("Go on?")
        return ctx.state.get("n")

    if not recovery:
        base = {key: value for key, value in base.items() if key != "activation_replay_evidence_v1"}
    runtime = Runtime()
    paused = await dispatch(runtime, base, handler)
    finished, _ = await resume(runtime, base, paused, handler)
    # It runs again on the state the question saved, with or without recovery.
    assert output(finished, journal) == 2


# A value too large to record, and a pause in another branch.

LARGE = "x" * 70_000


def branch_that_pauses_first(ship_dies, change, start=None):
    """Branch B's step changes state and finishes; branch A pauses on the next
    worker before B gets to that step again.

    So the pause's state doesn't have B's change, though A's step has a later
    ``at``.
    """

    async def handler(ctx):
        order = handler.order
        if start is not None:
            ctx.state.set("k", start)

        async def a():
            await ctx.step("a", ship_dies(ctx), key="a")
            await ctx.wait_for_user("Go on?")

        async def b():
            if order != "b first":
                # Something that isn't a step holds B up. A pause waits a
                # moment for the other branches, and "a alone" is longer.
                await asyncio.sleep(30 if order == "a alone" else 0.05)
            await ctx.step("b", lambda: change(ctx), key="b")

        await asyncio.gather(a(), b())
        return handler.read(ctx)

    return handler


def ats(item):
    record = json.loads(item.payload)
    cleared = [{"at": record["cleared_at"]}] if record["cleared_at"] is not None else []
    return [*cleared, *record["changes"]]


async def run_branches(runtime, base, handler, order="a first"):
    """Lose the first worker after B's step, pause on the second, answer."""
    handler.order = "b first"
    await lose_worker(runtime, base, handler)
    assert [key for key in runtime.completed if key.endswith("b")], runtime.completed
    handler.order = "a alone"
    paused = await dispatch(runtime, base, handler)
    assert paused.event_type in ("workflow.paused", "run.paused")
    # The pause knows nothing of B's change.
    [change] = [entry["at"] for item in runtime.completed_evidence("b") for entry in ats(item)]
    through = json.loads(paused.metadata["workflow_state_through"])
    assert through["at"] > change and "lost" not in through and "too_large" not in through
    handler.order = order
    return paused, await resume(runtime, base, paused, handler)


def a_that_dies_once(key=None, value="from a"):
    runs = []

    def make(ctx):
        async def body():
            runs.append(1)
            if len(runs) == 1:
                await asyncio.sleep(0.02)
                raise Killed
            ctx.state.set("a", True)
            if key is not None:
                ctx.state.set(key, value)

        return body

    return make


async def test_a_large_value_the_pause_never_had_is_not_read_as_none(base, journal):
    handler = branch_that_pauses_first(a_that_dies_once(), lambda ctx: ctx.state.set("doc", LARGE))
    handler.read = lambda ctx: ctx.state.get("doc")
    paused, (finished, _) = await run_branches(Runtime(), base, handler)

    assert "doc" not in json.loads(paused.metadata["workflow_state"])
    assert failure(finished, journal) == ("StateLoadError", False)


async def test_a_large_value_the_pause_has_is_read_from_it(base, journal):
    async def handler(ctx):
        await ctx.step("big", lambda: ctx.state.set("doc", LARGE))
        await ctx.wait_for_user("Go on?")
        return len(ctx.state.get("doc"))

    runtime = Runtime()
    paused = await dispatch(runtime, base, handler)
    finished, resumed = await resume(runtime, base, paused, handler)
    assert output(finished, journal) == len(LARGE)


@pytest.mark.parametrize("order", ["a first", "b first"])
@pytest.mark.parametrize(
    ("change", "left"),
    [
        (lambda ctx: ctx.state.set("k", "from b"), "from b"),
        (lambda ctx: ctx.state.delete("k"), None),
        (lambda ctx: ctx.state.clear(), None),
    ],
    ids=["set", "delete", "clear"],
)
async def test_a_change_the_pause_never_had_is_made(base, journal, change, left, order):
    """B finished before A's step, so B's ``at`` is the earlier one."""
    handler = branch_that_pauses_first(a_that_dies_once(), change, start="start")
    handler.read = lambda ctx: [ctx.state.get("k"), ctx.state.get("a")]
    _, (finished, _) = await run_branches(Runtime(), base, handler, order)
    assert output(finished, journal) == [left, True]


@pytest.mark.parametrize("order", ["a first", "b first"])
@pytest.mark.parametrize(
    "change",
    [
        lambda ctx: ctx.state.set("k", "from b"),
        lambda ctx: ctx.state.set("k", LARGE),
        lambda ctx: ctx.state.delete("k"),
        lambda ctx: ctx.state.clear(),
    ],
    ids=["set", "too large", "delete", "clear"],
)
async def test_a_later_saved_value_stays(base, journal, change, order):
    """A's step sets the key after B's step did, and the pause saves it."""
    handler = branch_that_pauses_first(a_that_dies_once("k"), change)
    handler.read = lambda ctx: ctx.state.get("k")
    paused, (finished, _) = await run_branches(Runtime(), base, handler, order)
    assert json.loads(paused.metadata["workflow_state"])["k"] == "from a"
    assert output(finished, journal) == "from a"


async def test_thousands_of_large_changes_still_pause(base, journal):
    async def handler(ctx):
        for number in range(3000):
            await ctx.step("turn", lambda: ctx.state.set("doc", LARGE), key=f"turn-{number}")
        await ctx.wait_for_user("Go on?")
        return len(ctx.state.get("doc"))

    runtime = Runtime()
    paused = await dispatch(runtime, base, handler)
    through = paused.metadata["workflow_state_through"]
    assert len(json.loads(through)["too_large"]) == 3000
    # 17 bytes for each: 51 KB beside a record limit of 1 MiB.
    assert len(through) < 3000 * 18 + 100
    finished, _ = await resume(runtime, base, paused, handler)
    assert output(finished, journal) == len(LARGE)
