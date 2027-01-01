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

from agnt5 import StateLoadError, step, tool
from agnt5._serialization import serialize
from agnt5._state_adapter import StateAdapter
from agnt5._step_state import _current_log
from agnt5.activation import (
    ActivationClient,
    ActivationCompletionReceipt,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationEvidence,
    ActivationFailureReceipt,
    ActivationKind,
    ActivationWriteOutcome,
    ActivationWriteResult,
    activation_id,
)
from agnt5.agent import Agent
from agnt5.context import Context
from agnt5.lm import GenerateResponse, LanguageModel, LMClient
from agnt5.worker._executors import ExecutorMixin, _workflow_dispatch_metadata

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
        # Where the journal has each step's outcome.
        self.ended_at = {}
        self._written = 0

    def append(self):
        self._written += 1
        return self._written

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
                accepted_journal_offset=self.ended_at[key],
                replay_output=output,
                **returned,
            )
        if key in self.failed:
            failure = self.failed[key]
            return ActivationDecision(
                kind=ActivationDecisionKind.UNKNOWN_OUTCOME,
                activation_id=aid,
                attempt=self.attempts[key],
                accepted_journal_offset=self.ended_at[key],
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
            accepted_journal_offset=self.append(),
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
        self.ended_at[key] = self.append()
        return ActivationCompletionReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=self.ended_at[key],
        )

    async def fail(self, **request):
        self.sent.extend(request["evidence"])
        offset = self.append()
        if not request["retryable"]:
            key = self._keys[request["activation_id"]]
            self.failed[key], self.ended_at[key] = request, offset
        return ActivationFailureReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=offset,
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


async def test_what_steps_side_by_side_set_is_gone_with_their_worker(base, journal, caplog):
    """State comes back for steps that run one at a time. A warning says which step it was."""
    ship = dies_once()
    seen = []

    async def handler(ctx):
        second_set = asyncio.Event()

        async def first():
            ctx.state.set("winner", "first")
            await second_set.wait()

        async def second():
            await asyncio.sleep(0)
            ctx.state.set("winner", "second")
            second_set.set()

        await ctx.step("before", lambda: ctx.state.set("before", True))
        await ctx.parallel(
            ctx.step("first", first, key="first"), ctx.step("second", second, key="second")
        )
        seen.append([ctx.state.get("winner"), ctx.state.get("before")])
        await ctx.step("ship", ship)
        return seen

    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    [warning] = [r.getMessage() for r in caplog.records if "can't be recorded" in r.getMessage()]
    assert "first" in warning or "second" in warning
    assert "winner" not in warning, "a key is the user's data"
    # Nor the change before them, which would be half of what the run had.
    left = [["second", True], [None, None]]
    assert output(await dispatch(runtime, base, handler), journal) == left


async def test_what_steps_side_by_side_set_stays_after_a_pause(base, journal):
    async def handler(ctx):
        async def vote(name):
            await asyncio.sleep(0)
            ctx.state.set("votes", [*ctx.state.get("votes", []), name])

        await asyncio.gather(*(ctx.step(name, vote, name, key=name) for name in "ab"))
        await ctx.wait_for_user("Go on?")
        return sorted(ctx.state.get("votes"))

    runtime = Runtime()
    paused = await dispatch(runtime, base, handler)
    finished, _ = await resume(runtime, base, paused, handler)
    assert output(finished, journal) == ["a", "b"]


async def test_what_the_workflow_edits_before_a_called_steps_code_stays_after_a_pause(
    base, journal
):
    async def handler(ctx):
        await ctx.step("setup", lambda: ctx.state.set("doc", {}))
        doc = ctx.state.get("doc")

        async def note():
            doc["noted"] = True

        charge = ctx.step("charge", lambda: ctx.state.get("doc").update(charged=True))
        await asyncio.gather(charge, note())
        await ctx.wait_for_user("Go on?")
        return ctx.state.get("doc")

    class Answers(Runtime):
        async def begin(self, request):
            # The other branch goes on until the runtime answers.
            await asyncio.sleep(0)
            return await super().begin(request)

    runtime = Answers()
    paused = await dispatch(runtime, base, handler)
    finished, _ = await resume(runtime, base, paused, handler)
    assert output(finished, journal) == {"noted": True, "charged": True}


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


async def total_by_page(ctx, pause):
    """It goes on from a place that it keeps in the state."""
    await ctx.step("init", lambda: ctx.state.set("total", 0))
    for page in range(ctx.state.get("next") or 0, 3):

        def count(page=page):
            ctx.state.set("total", (ctx.state.get("total") or 0) + 10)
            ctx.state.set("next", page + 1)

        await ctx.step("count", count, key=f"count-{page}")
        await pause(f"page-{page}")
    return ctx.state.get("total")


async def rows_by_page(ctx, pause):
    await ctx.step("init", lambda: ctx.state.set("rows", []))
    for page in range(ctx.state.get("next") or 0, 3):

        def fetch(page=page):
            ctx.state.get("rows").append(page)
            ctx.state.set("next", page + 1)

        await ctx.step("fetch", fetch, key=f"fetch-{page}")
        await pause(f"page-{page}")
    return ctx.state.get("rows")


async def fee_added_once(ctx, pause):
    await ctx.step("load", lambda: ctx.state.set("order", {"total": 100}))
    if not ctx.state.get("fee_added"):
        ctx.state.get("order")["total"] += 15
        ctx.state.set("fee_added", True)
    await pause("pay")
    return ctx.state.get("order")["total"]


async def told_once(ctx, pause):
    await ctx.step("load", lambda: ctx.state.set("status", "loaded"))
    if not ctx.state.get("told"):

        def tell():
            ctx.state.set("status", "told")
            ctx.state.set("told", True)

        await ctx.step("tell", tell)
    await pause("told")
    return ctx.state.get("status")


async def decided_once(ctx, pause):
    """A person says no to what a step proposed."""
    ctx.state.set("decision", "pending")
    await ctx.step("check", lambda: ctx.state.set("decision", "refund"))
    if not ctx.state.get("reviewed"):
        await pause("refund")
        ctx.state.set("decision", "no")
        ctx.state.set("reviewed", True)
    await pause("close")
    return ctx.state.get("decision") == "refund"


async def paid(ctx, pause):
    """Without the step's change, the workflow's own first value would stay."""
    ctx.state.set("status", "started")
    await ctx.step("pay", lambda: ctx.state.set("status", "paid"))
    await pause("ship")
    return ctx.state.get("status")


@pytest.mark.parametrize("kind", ["sleep", "question"])
@pytest.mark.parametrize("lost_at", [None, 0, 1, 2])
@pytest.mark.parametrize(
    ("program", "wanted"),
    [
        (total_by_page, 30),
        (rows_by_page, [0, 1, 2]),
        (fee_added_once, 115),
        (told_once, "told"),
        (decided_once, False),
        (paid, "paid"),
    ],
)
async def test_an_earlier_step_doesnt_undo_what_a_pause_saved(
    base, journal, program, wanted, lost_at, kind
):
    """The run skips work that the saved state says is done. The steps before that don't make
    their older changes again. A worker can be lost just before it pauses."""
    reached = []

    async def handler(ctx):
        async def pause(name):
            if name not in reached:
                reached.append(name)
                if lost_at == len(reached) - 1:
                    raise Killed
            await (ctx.sleep(1, name=name) if kind == "sleep" else ctx.wait_for_user(name))

        return await program(ctx, pause)

    runtime, metadata = Runtime(), base
    for _ in range(8):
        try:
            response = await dispatch(runtime, metadata, handler)
        except Killed:
            continue
        if response is None or response.event_type in ("run.completed", "run.failed"):
            break
        if kind == "sleep":
            metadata = after_sleep(base, response, response.worker_suspension.timer_key)
        else:
            metadata = {**base, **response.metadata, "user_response": "yes"}
    assert output(response, journal) == wanted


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
            if order == "b first":
                # B's step runs alone, so its change is recorded.
                await asyncio.sleep(0.05)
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
    assert through["at"] > change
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


async def test_known_limit_a_large_value_the_pause_never_had_is_missing(base, journal):
    """It counts as saved, and deleted before that. Without recorded changes it is missing too."""
    handler = branch_that_pauses_first(a_that_dies_once(), lambda ctx: ctx.state.set("doc", LARGE))
    handler.read = lambda ctx: ctx.state.get("doc")
    paused, (finished, _) = await run_branches(Runtime(), base, handler)

    assert "doc" not in json.loads(paused.metadata["workflow_state"])
    assert output(finished, journal) is None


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
    "change",
    [
        lambda ctx: ctx.state.set("k", "from b"),
        lambda ctx: ctx.state.delete("k"),
        lambda ctx: ctx.state.clear(),
    ],
    ids=["set", "delete", "clear"],
)
async def test_known_limit_a_change_the_pause_never_had_is_missing(base, journal, change, order):
    """B finished before A's step, so B's ``at`` is the earlier one. What was recorded before a
    pause counts as saved. Without recorded changes it is missing too."""
    handler = branch_that_pauses_first(a_that_dies_once(), change, start="start")
    handler.read = lambda ctx: [ctx.state.get("k"), ctx.state.get("a")]
    _, (finished, _) = await run_branches(Runtime(), base, handler, order)
    assert output(finished, journal) == ["start", True]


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
    assert list(json.loads(paused.metadata["workflow_state_through"])) == ["at", "last"]
    finished, _ = await resume(runtime, base, paused, handler)
    assert output(finished, journal) == len(LARGE)


# Failures, tries and steps inside steps.


async def test_a_failed_step_the_workflow_catches_brings_its_changes(base, journal):
    ship = dies_once()

    async def handler(ctx):
        def charge():
            ctx.state.set("declined", True)
            raise ValueError("card declined")

        try:
            await ctx.step("charge", charge)
        except ValueError:
            pass
        await ctx.step("ship", ship)
        return ctx.state.get("declined")

    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    assert output(await dispatch(runtime, base, handler), journal) is True


async def test_a_failed_trys_changes_stay_as_they_do_without_a_lost_worker(base, journal):
    ship = dies_once()
    tries = []

    async def handler(ctx):
        @step(name="charge", retries=2)
        async def charge():
            tries.append(1)
            ctx.state.set(f"try-{len(tries)}", True)
            if len(tries) == 1:
                raise ValueError("busy")

        await ctx.step(charge)
        before = [ctx.state.get("try-1"), ctx.state.get("try-2")]
        await ctx.step("ship", ship)
        return [before, ctx.state.get("try-1"), ctx.state.get("try-2")]

    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    finished = await dispatch(runtime, base, handler)
    assert output(finished, journal) == [[True, True], True, True]


async def test_an_outer_step_that_runs_again_gets_its_finished_inner_steps_changes(base, journal):
    ship = dies_once()
    die = dies_once()

    async def handler(ctx):
        async def checkout():
            ctx.state.set("order", "new")
            await ctx.step("pay", lambda: ctx.state.set("order", "paid"))
            await ctx.step("pack", ship)

        await ctx.step("checkout", checkout)
        # Skipped as a whole on the third worker.
        await ctx.step("tell", die)
        return ctx.state.get("order")

    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    await lose_worker(runtime, base, handler)
    assert output(await dispatch(runtime, base, handler), journal) == "paid"


async def test_a_list_edited_in_place_comes_back(base, journal):
    ship = dies_once()

    async def handler(ctx):
        ctx.state.set("rows", [1])
        await ctx.step("add", lambda: ctx.state.get("rows").append(2))
        await ctx.step("ship", ship)
        return ctx.state.get("rows")

    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    assert output(await dispatch(runtime, base, handler), journal) == [1, 2]


# When it is off, or there is nothing to record.


async def test_what_a_cancelled_step_edited_is_in_the_step_around_it(base, journal):
    """The step around it goes on, with the edit in its state."""
    ship = dies_once()

    async def handler(ctx):
        ctx.state.set("rows", [1])

        async def slow():
            ctx.state.get("rows").append(2)
            await asyncio.sleep(60)

        async def load():
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(ctx.step("slow", slow, key="slow"), 0.01)

        await ctx.step("load", load)
        await ctx.step("ship", ship)
        return ctx.state.get("rows")

    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    assert output(await dispatch(runtime, base, handler), journal) == [1, 2]


async def test_a_cancelled_step_keeps_no_copy_of_the_state(base, journal):
    kept = []

    async def handler(ctx):
        ctx.state.set("rows", [1])

        async def slow():
            ctx.state.to_dict()
            await asyncio.sleep(60)

        for attempt in range(3):
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(ctx.step("slow", slow, key=f"slow-{attempt}"), 0.01)
        kept.extend(_current_log.get()._have_whole)

    output(await dispatch(Runtime(), base, handler), journal)
    assert kept == []


async def test_nothing_is_sent_or_saved_without_the_capability(base, journal):
    async def handler(ctx):
        await ctx.step("pay", lambda: ctx.state.set("order", LARGE))
        await ctx.wait_for_user("Go on?")
        return len(ctx.state.get("order"))

    off = {key: value for key, value in base.items() if key != "activation_replay_evidence_v1"}
    runtime = Runtime()
    paused = await dispatch(runtime, off, handler)
    assert runtime.sent == [] and "workflow_state_through" not in paused.metadata
    finished, _ = await resume(runtime, off, paused, handler)
    assert output(finished, journal) == len(LARGE)


async def test_a_run_that_changes_no_state_sends_nothing(base, journal):
    async def handler(ctx):
        # Changed outside the steps, and only read in one.
        ctx.state.set("rows", [1, 2])
        await ctx.step("read", lambda: sum(ctx.state.get("rows")))
        await ctx.step("plain", lambda: 1)
        await ctx.wait_for_user("Go on?")

    runtime = Runtime()
    paused = await dispatch(runtime, base, handler)
    assert runtime.sent == []
    assert paused.metadata["workflow_state_through"] == "{}"


async def test_a_pause_of_a_run_without_state_saves_nothing_more(base, journal):
    async def handler(ctx):
        await ctx.step("plain", lambda: 1)
        await ctx.wait_for_user("Go on?")

    paused = await dispatch(Runtime(), base, handler)
    assert not {"workflow_state", "workflow_state_through"} & set(paused.metadata)


# A value that can't be brought back.


def reads_lost(where):
    """A run whose second worker reads a value that was too large to record."""
    ship = dies_once()

    async def handler(ctx):
        await ctx.step("load", lambda: ctx.state.set("doc", LARGE))
        await ctx.step("ship", ship)
        return await where(ctx)

    return handler


async def in_a_step(ctx):
    await ctx.step("use", lambda: ctx.state.get("doc"))


async def in_a_step_with_retries(ctx):
    @step(name="use", retries=3)
    async def use():
        handler_reads.append(1)
        ctx.state.get("doc")

    await ctx.step(use)


async def in_a_task_group_in_a_step_with_retries(ctx):
    @step(name="use", retries=3)
    async def use():
        handler_reads.append(1)

        async def read():
            ctx.state.get("doc")

        async with asyncio.TaskGroup() as group:
            group.create_task(read())

    await ctx.step(use)


async def in_a_task_group(ctx):
    async def read():
        ctx.state.get("doc")

    async with asyncio.TaskGroup() as group:
        group.create_task(read())


async def raised_from(ctx):
    try:
        ctx.state.get("doc")
    except StateLoadError as error:
        raise RuntimeError("no document") from error


class NoDocument(Exception):
    pass


async def raised_as_its_own_class(ctx):
    try:
        ctx.state.get("doc")
    except StateLoadError as error:
        raise NoDocument("no document") from error


async def raised_in_a_step_with_retries(ctx):
    @step(name="use", retries=3)
    async def use():
        handler_reads.append(1)
        await raised_from(ctx)

    await ctx.step(use)


handler_reads = []


@pytest.mark.parametrize(
    "where",
    [
        in_a_step,
        in_a_step_with_retries,
        in_a_task_group_in_a_step_with_retries,
        in_a_task_group,
        raised_from,
        raised_in_a_step_with_retries,
    ],
)
async def test_a_run_that_reads_a_lost_value_isnt_tried_again(base, journal, where):
    handler_reads.clear()
    handler = reads_lost(where)
    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    _, tried_again = failure(await dispatch(runtime, base, handler), journal)
    assert not tried_again
    # A step doesn't try such a read again either.
    assert len(handler_reads) <= 1


@pytest.mark.parametrize("read", [in_a_step, in_a_task_group, raised_from, raised_as_its_own_class])
async def test_a_step_that_failed_on_a_lost_value_still_ends_the_run_on_the_next_worker(
    base, journal, read
):
    """The worker is lost after the step's failure is recorded, and before the run's."""
    fail = dies_once()

    async def where(ctx):
        try:
            await ctx.step("read", lambda: read(ctx))
        except Exception:
            fail()
            raise

    handler = reads_lost(where)
    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    await lose_worker(runtime, base, handler)
    _, tried_again = failure(await dispatch(runtime, base, handler), journal)
    assert not tried_again


@pytest.mark.parametrize("streamed", [True, False])
async def test_a_model_callback_that_failed_on_a_lost_value_ends_the_run_on_the_next_worker(
    base, journal, monkeypatch, streamed
):
    """The worker is lost after the model call's failure is recorded, and before the run's."""
    fail = dies_once()
    streaming_provider(monkeypatch, "one", "two")
    # An agent with tools asks such a provider without a stream.
    monkeypatch.setattr(
        LMClient,
        "supports_streaming_tools_for_provider",
        staticmethod(lambda _provider: streamed),
    )

    async def where(ctx):
        @tool
        async def look_up(tool_ctx):
            """Look something up."""

        agent = Agent(
            name="writer",
            model="openai/gpt-4o-mini",
            instructions="Write.",
            tools=[look_up],
            # The reply, as the test's provider can only stream.
            before_model_callback=lambda _ctx, _request: GenerateResponse(text="one two"),
            after_model_callback=lambda _ctx, _request, _response: ctx.state.get("doc"),
        )
        try:
            await agent.run("Count", context=ctx)
        except Exception:
            fail()
            raise

    handler = reads_lost(where)
    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    await lose_worker(runtime, base, handler)
    assert [failed["error_code"] for failed in runtime.failed.values()] == ["MODEL_FAILED"]
    _, tried_again = failure(await dispatch(runtime, base, handler), journal)
    assert not tried_again


async def test_a_run_that_handles_a_lost_value_goes_on(base, journal):
    async def where(ctx):
        try:
            return ctx.state.get("doc")
        except StateLoadError:
            ctx.state.set("doc", "fetched again")
        return ctx.state.get("doc")

    handler = reads_lost(where)
    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    assert output(await dispatch(runtime, base, handler), journal) == "fetched again"


async def test_an_error_after_a_handled_lost_value_is_tried_again(base, journal):
    async def where(ctx):
        try:
            ctx.state.get("doc")
        except StateLoadError:
            raise ConnectionError("the document server is down")

    handler = reads_lost(where)
    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    code, tried_again = failure(await dispatch(runtime, base, handler), journal)
    assert (code, tried_again) == ("ConnectionError", True)


async def test_a_lost_value_stays_unreadable_after_a_pause(base, journal):
    async def where(ctx):
        await ctx.wait_for_user("Go on?")
        return ctx.state.get("doc")

    handler = reads_lost(where)
    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    paused = await dispatch(runtime, base, handler)
    assert json.loads(paused.metadata["workflow_state_through"])["lost"] == ["doc"]
    finished, _ = await resume(runtime, base, paused, handler)
    assert failure(finished, journal) == ("StateLoadError", False)


async def test_a_run_an_older_sdk_paused_reads_what_the_pause_saved(base, journal):
    async def handler(ctx):
        await ctx.step("pay", lambda: ctx.state.set("order", "paid"))
        await ctx.wait_for_user("Ship?")
        return ctx.state.get("order")

    off = {key: value for key, value in base.items() if key != "activation_replay_evidence_v1"}
    runtime = Runtime()
    paused = await dispatch(runtime, off, handler)
    finished, _ = await resume(runtime, base, paused, handler)
    assert output(finished, journal) == "paid"


async def test_a_run_goes_on_after_the_capability_goes_away(base, journal):
    async def handler(ctx):
        await ctx.step("pay", lambda: ctx.state.set("order", "paid"))
        await ctx.wait_for_user("Ship?")
        return ctx.state.get("order")

    off = {key: value for key, value in base.items() if key != "activation_replay_evidence_v1"}
    runtime = Runtime()
    paused = await dispatch(runtime, base, handler)
    finished, _ = await resume(runtime, off, paused, handler)
    assert output(finished, journal) == "paid"


# Sleeps.


def after_sleep(base, slept, key, extra=None):
    """What the runtime dispatches once the sleep is over."""
    continuation = slept.worker_suspension.continuation
    continuation = continuation.encode() if isinstance(continuation, str) else continuation
    return {
        **base,
        **(extra or {}),
        "timer_key": key,
        "activation_id": activation_id("project-1", "run-1", "", ActivationKind.TIMER, key),
        "continuation_b64": base64.urlsafe_b64encode(continuation).decode(),
    }


async def test_a_sleep_keeps_what_it_saved_and_what_changes_after_it(base, journal):
    ship = dies_once()

    async def handler(ctx):
        await ctx.step("load", lambda: ctx.state.set("doc", LARGE))
        await ctx.sleep(1, name="wait")
        await ctx.step("pay", lambda: ctx.state.set("order", "paid"))
        await ctx.step("ship", ship)
        return [len(ctx.state.get("doc")), ctx.state.get("order")]

    runtime = Runtime()
    slept = await dispatch(runtime, base, handler)
    saved = json.loads(slept.worker_suspension.continuation)
    assert list(saved["workflow_state_through"]) == ["at", "last"]
    resumed = after_sleep(base, slept, "sleep:wait")
    await lose_worker(runtime, resumed, handler)
    assert output(await dispatch(runtime, resumed, handler), journal) == [len(LARGE), "paid"]


def saves(state, through, **more):
    return {"workflow_state": state, "workflow_state_through": through, **more}


@pytest.mark.parametrize("sleep_is_newer", [True, False])
def test_what_a_state_includes_is_read_from_where_the_state_is(sleep_is_newer):
    """The run's metadata has the last question's copy, the continuation the sleep's."""
    answer = {"completed_steps": {"user_response:run-1:0": "yes"}} if sleep_is_newer else {}

    def merged(question, sleep):
        metadata = {
            "pause_index": "0",
            **{key: json.dumps(value) for key, value in question.items()},
            "continuation_b64": base64.urlsafe_b64encode(
                json.dumps({**sleep, **answer}).encode()
            ).decode(),
        }
        merged = _workflow_dispatch_metadata(
            SimpleNamespace(metadata=metadata, invocation_id="run-1")
        )
        return [
            json.loads(merged[key]) if key in merged else None
            for key in ("workflow_state", "workflow_state_through")
        ]

    question, sleep = saves({"q": 1}, {"at": 1}), saves({"s": 1}, {"at": 2})
    assert merged(question, sleep) == (
        [{"s": 1}, {"at": 2}] if sleep_is_newer else [{"q": 1}, {"at": 1}]
    )
    # An older SDK saved the sleep, so nothing says what its state includes.
    old_sleep = {"workflow_state": {"s": 1}}
    assert merged(question, old_sleep) == (
        [{"s": 1}, None] if sleep_is_newer else [{"q": 1}, {"at": 1}]
    )
    # Without a state of its own a question leaves the sleep's, with its own.
    assert merged({}, sleep) == [{"s": 1}, {"at": 2}]
    assert merged({"workflow_state_through": {"at": 9}}, old_sleep) == [{"s": 1}, None]


# Other work that is recorded: tools, and model calls with callbacks.


async def test_a_tool_that_asks_and_is_run_directly_keeps_its_state(base):
    @tool(confirmation=True)
    async def refund(ctx):
        """Refund the order."""
        await ctx.step("pay", lambda: ctx.state.set("order", "paid"))
        return ctx.state.get("order")

    async def run(metadata):
        request = SimpleNamespace(
            invocation_id="run-1",
            input_data=serialize({}),
            runtime_context=None,
            metadata=metadata,
            session_id="",
            user_id="",
            attempt=0,
            is_streaming=False,
            component_name="refund",
            component_type="tool",
        )
        return await _Worker(runtime)._execute_tool(refund, request.input_data, request)

    runtime = Runtime()
    pull = {**base, "dispatch_mode": "pull"}
    paused = await run(pull)
    assert paused.event_type == "workflow.paused", paused.error_message
    finished = await run({**pull, **paused.metadata, "user_response": "approve"})
    assert finished.event_type == "run.completed", finished.error_message
    # The step's changes, and the tool call's, which include them.
    records = [json.loads(item.payload)["changes"] for item in runtime.sent]
    assert len(records) == 2 and records[0] == records[1]


class Scripted(LanguageModel):
    """A model that answers from a list, which outlives the workers."""

    def __init__(self, *replies):
        self.replies = list(replies)

    async def generate(self, request):
        return self.replies.pop(0)

    async def stream(self, request):  # pragma: no cover - the agent uses generate()
        raise NotImplementedError
        yield


def streaming_provider(monkeypatch, *words):
    """Make the built-in client's provider stream ``words`` one chunk each."""

    def chunk(chunk_type, text=None):
        return SimpleNamespace(
            chunk_type=chunk_type,
            block_type="text",
            index=0,
            text=text,
            model="gpt-4o-mini",
            usage=None,
            finish_reason="stop",
            tool_calls=None,
            citations=[],
        )

    async def stream_iter(**kwargs):
        yield chunk("content_block_start")
        for word in words:
            yield chunk("delta", word)
        yield chunk("content_block_stop")
        yield chunk("completed", " ".join(words))

    async def generate(**kwargs):  # pragma: no cover - must not be called
        raise AssertionError("the agent should have streamed this call")

    def init(self, *args, **kwargs):
        self._provider = "openai"
        self._default_model = None
        self._rust_lm = SimpleNamespace(generate=generate, stream_iter=stream_iter)

    monkeypatch.setattr(LMClient, "__init__", init)


async def test_a_conversation_kept_in_a_step_comes_back(base, journal, monkeypatch):
    ship = dies_once()
    streaming_provider(monkeypatch, "hello", "Ann")
    agent = Agent(name="helper", model="openai/gpt-4o-mini", instructions="Help.")

    async def handler(ctx):
        async def ask():
            return (await agent.run("I am Ann", context=ctx)).output

        await ctx.step("ask", ask)
        await ctx.step("ship", ship)
        return [message["content"] for message in ctx.state.get("agent.helper")["messages"]]

    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    finished = await dispatch(runtime, base, handler)
    assert output(finished, journal) == ["I am Ann", "hello Ann"]


@pytest.mark.parametrize("read", [None, in_a_task_group, raised_from])
@pytest.mark.parametrize("lost_again", [None, "outside a step", "in a step"])
async def test_a_tools_read_of_a_lost_value_isnt_given_to_the_model(
    base, journal, read, lost_again
):
    """``lost_again``: the worker is lost too between the tool's failure and the
    run's, with the agent running outside a step or in one."""
    fail = dies_once()
    call = {"id": "call-1", "name": "read_doc", "arguments": "{}"}
    asks = GenerateResponse(text="", tool_calls=[call])
    # This model's calls aren't recorded, so an agent that runs again asks again.
    asked = [asks, asks] if lost_again == "outside a step" else [asks]
    model = Scripted(*asked, GenerateResponse(text="fine"))

    async def where(ctx):
        @tool
        async def read_doc(tool_ctx):
            """Read the document."""
            return await read(ctx) if read else ctx.state.get("doc")

        agent = Agent(
            name="reader",
            model=model,
            instructions="Read.",
            tools=[read_doc],
            # With a callback a model without streamed tool calls is asked whole.
            after_model_callback=lambda _ctx, _request, _response: None,
        )

        async def ask():
            return (await agent.run("Read it", context=ctx)).output

        try:
            return await (ctx.step("ask", ask) if lost_again == "in a step" else ask())
        except Exception:
            if lost_again:
                fail()
            raise

    handler = reads_lost(where)
    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    if lost_again:
        await lose_worker(runtime, base, handler)
    _, tried_again = failure(await dispatch(runtime, base, handler), journal)
    assert not tried_again
    assert len(model.replies) == 1, "the model was asked again, without the value"


@pytest.mark.parametrize("in_step", [False, True])
@pytest.mark.parametrize("change", ["append", "set"])
async def test_reading_a_stream_again_doesnt_repeat_or_undo_what_followed_it(
    base, journal, monkeypatch, in_step, change
):
    """The code that reads a stream runs again when the recorded call is
    skipped. The callback ran after it, so its changes come after it again."""
    streaming_provider(monkeypatch, "one", "two")

    def note(ctx, what):
        if change == "set":
            ctx.state.set("notes", what)
        else:
            ctx.state.get("notes").append(what)

    seen = []

    def handler_on(lost):
        async def handler(ctx):
            async def read():
                ctx.state.set("notes", [])
                agent = Agent(
                    name="writer",
                    model="openai/gpt-4o-mini",
                    instructions="Write.",
                    after_model_callback=lambda _ctx, _request, _response: note(ctx, "called"),
                )
                async for event in agent.stream("Count", context=ctx):
                    if event.event_type == "lm.content_block.completed":
                        seen.append(event)
                        note(ctx, "read")
                if lost:
                    raise Killed

            await (ctx.step("read", read) if in_step else read())
            return ctx.state.get("notes")

        return handler

    runtime = Runtime()
    await lose_worker(runtime, base, handler_on(True))
    finished = await dispatch(runtime, base, handler_on(False))
    assert len(seen) == 2, "the stream wasn't read on both workers"
    assert output(finished, journal) == ("called" if change == "set" else ["read", "called"])


@pytest.mark.parametrize("streamed", [True, False])
async def test_what_a_model_callback_changes_comes_back(base, journal, monkeypatch, streamed):
    ship = dies_once()
    streaming_provider(monkeypatch, "one", "two")

    async def handler(ctx):
        agent = Agent(
            name="writer",
            model="openai/gpt-4o-mini" if streamed else Scripted(GenerateResponse(text="one two")),
            instructions="Write.",
            after_model_callback=lambda _ctx, _request, response: ctx.state.set(
                "last", response.text
            ),
        )
        async for _ in agent.stream("Count", context=ctx):
            pass
        await ctx.step("ship", ship)
        return ctx.state.get("last")

    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    assert output(await dispatch(runtime, base, handler), journal) == "one two"


async def test_steps_recorded_with_one_write_bring_their_changes(base, journal):
    ship = dies_once()

    class Writes(Runtime):
        async def write(self, write):
            request = write.request
            aid = activation_id(
                request.project_id,
                request.run_id,
                request.parent_activation_id,
                request.kind,
                request.stable_key,
            )
            recorded = write.completed
            assert recorded is not None and write.failed is None
            self.completed[request.stable_key] = (recorded.output, recorded.evidence)
            self.ended_at[request.stable_key] = self.append()
            self.attempts[request.stable_key] = write.attempt
            return ActivationWriteResult(
                outcome=ActivationWriteOutcome.WRITTEN,
                activation_id=aid,
                attempt=write.attempt,
                accepted_journal_offset=2,
                status="COMPLETED",
            )

    async def handler(ctx):
        await ctx.step("pay", lambda: ctx.state.set("order", "paid"))
        await ctx.step("ship", ship)
        return ctx.state.get("order")

    runtime = Writes()
    fresh = {**base, "activation_writes_v1": "true", "activations_recorded": "none"}
    await lose_worker(runtime, fresh, handler)
    assert "step:pay:0" not in runtime.executed, "the step was begun, not written"
    assert output(await dispatch(runtime, base, handler), journal) == "paid"


async def test_a_step_the_runtime_had_recorded_keeps_that_records_changes(base, journal):
    """The write finds a result an earlier worker recorded, after the body ran again."""
    evidence = ActivationEvidence.inline(
        "workflow_state_changes_v1",
        b'{"cleared_at":null,"changes":[{"key":"id","at":10,"value":"first"}]}',
    )

    class Decided(Runtime):
        async def write(self, write):
            request = write.request
            aid = activation_id(
                request.project_id,
                request.run_id,
                request.parent_activation_id,
                request.kind,
                request.stable_key,
            )
            return ActivationWriteResult(
                outcome=ActivationWriteOutcome.DECIDED,
                activation_id=aid,
                attempt=write.attempt,
                accepted_journal_offset=2,
                decision=ActivationDecision(
                    kind=ActivationDecisionKind.REPLAY,
                    activation_id=aid,
                    attempt=1,
                    accepted_journal_offset=1,
                    replay_output=serialize("first"),
                    replay_evidence=(evidence,),
                ),
            )

    async def handler(ctx):
        def pay():
            ctx.state.set("id", "second")
            return "second"

        return [await ctx.step("pay", pay), ctx.state.get("id")]

    fresh = {**base, "activation_writes_v1": "true", "activations_recorded": "none"}
    assert output(await dispatch(Decided(), fresh, handler), journal) == ["first", "first"]


@pytest.fixture
def checkpoints(monkeypatch):
    """The runtime's store of tool results that were kept without an activation."""
    kept = {}

    class Checkpoints:
        async def connect(self):
            pass

        async def get_memoized_step(self, _project_id, _run_id, step_key):
            return kept.get(step_key)

        async def step_completed(self, *, step_key, output_payload, **_):
            kept[step_key] = output_payload

    monkeypatch.setattr("agnt5.checkpoint.CheckpointClient", Checkpoints)
    monkeypatch.setattr("agnt5.memoization._BACKEND_DISABLED", False)
    return kept


def asks_child(ctx, change, *, handed_off):
    """An agent that gives its work to a child agent, whose tool runs ``change``."""

    @tool
    async def work(tool_ctx):
        """Do the work."""
        await change()
        return "worked"

    def call(name, arguments):
        return GenerateResponse(
            text="", tool_calls=[{"id": f"call-{name}", "name": name, "arguments": arguments}]
        )

    def agent(name, replies, **options):
        return Agent(
            name=name,
            model=Scripted(*replies),
            instructions="Work.",
            after_model_callback=lambda _ctx, _request, _response: None,
            **options,
        )

    child = agent("child", [call("work", "{}"), GenerateResponse(text="done")], tools=[work])
    asks = call("transfer_to_child" if handed_off else "ask_child", '{"message": "go"}')
    given = {"handoffs": [child]} if handed_off else {"tools": [child]}
    return agent("boss", [asks, GenerateResponse(text="fine")], **given).run("go", context=ctx)


@pytest.mark.parametrize("handed_off", [False, True])
async def test_what_a_child_agent_changes_comes_back(base, journal, checkpoints, handed_off):
    """Its result is kept twice, and only the child's own record has its changes."""
    ship = dies_once()
    ran = []

    async def handler(ctx):
        async def change():
            ran.append("work")
            ctx.state.set("order", "shipped")

        ctx.state.set("order", "new")
        await ctx.step("pay", lambda: ctx.state.set("order", "paid"))
        await asks_child(ctx, change, handed_off=handed_off)
        await ctx.step("ship", ship)
        return ctx.state.get("order")

    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    assert output(await dispatch(runtime, base, handler), journal) == "shipped"
    assert ran == ["work"]


@pytest.mark.parametrize("handed_off", [False, True])
async def test_without_recovery_a_child_agents_kept_result_is_used(
    base, journal, checkpoints, handed_off
):
    ship = dies_once()
    base = {name: value for name, value in base.items() if name != "activation_replay_evidence_v1"}

    async def handler(ctx):
        async def change():
            ctx.state.set("order", "shipped")

        await asks_child(ctx, change, handed_off=handed_off)
        await ctx.step("ship", ship)
        return ctx.state.get("order")

    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    assert checkpoints
    runtime.completed = {key: kept for key, kept in runtime.completed.items() if "child" not in key}
    assert output(await dispatch(runtime, base, handler), journal) is None
    assert not [
        key for key in runtime.executed if runtime.executed.count(key) > 1 and "child:" in key
    ]


@pytest.mark.parametrize("beside", ["model", "child", "tool"])
async def test_a_step_beside_another_recorded_call_isnt_recorded(
    base, journal, monkeypatch, checkpoints, beside
):
    """A model call, a tool and a child agent count as steps that run too."""
    ship = dies_once()
    streaming_provider(monkeypatch, "hello")
    finish = asyncio.Event()

    async def wait():
        await finish.wait()

    async def handler(ctx):
        async def edit():
            await asyncio.sleep(0.01)
            ctx.state.get("rows").append("edited")

        async def step_then_finish():
            await ctx.step("edit", edit)
            finish.set()

        def other():
            if beside == "child":
                return asks_child(ctx, wait, handed_off=False)
            if beside == "model":
                agent = Agent(
                    name="writer",
                    model="openai/gpt-4o-mini",
                    instructions="Write.",
                    after_model_callback=lambda _ctx, _request, _response: wait(),
                )
                return agent.run("go", context=ctx)

            @tool
            async def work(tool_ctx):
                """Do the work."""
                await wait()

            return work.invoke(ctx)

        ctx.state.set("rows", ["first"])
        await asyncio.gather(step_then_finish(), other())
        before = list(ctx.state.get("rows"))
        await ctx.step("ship", ship)
        return [before, ctx.state.get("rows")]

    runtime = Runtime()
    await lose_worker(runtime, base, handler)
    [item] = runtime.completed_evidence("edit:0")
    assert json.loads(item.payload)["not_recorded"] is True
    assert output(await dispatch(runtime, base, handler), journal) == [["first"], ["first"]]


@pytest.mark.parametrize("wait", ["sleep", "question", "question being sent"])
async def test_a_step_after_a_cancelled_wait_runs_alone(base, journal, wait):
    """The wait was given up before the run paused for it, so it isn't open."""

    async def handler(ctx):
        if wait == "question being sent":
            send, sending = ctx.emit_async, asyncio.Event()

            async def stuck(event):
                sending.set()
                await asyncio.sleep(30)

            ctx.emit_async = stuck
            waiting = asyncio.create_task(ctx.wait_for_user("Go?"))
            await sending.wait()
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            ctx.emit_async = send
            await ctx.step("pay", lambda: ctx.state.set("order", "paid"))
            return
        running = asyncio.create_task(ctx.step("slow", lambda: asyncio.sleep(0.05)))
        await asyncio.sleep(0)
        # Neither pauses the run while a step is in flight.
        waiting = ctx.sleep(60, name="wait") if wait == "sleep" else ctx.wait_for_user("Go?")
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(waiting, 0.01)
        await running
        await ctx.step("pay", lambda: ctx.state.set("order", "paid"))

    runtime = Runtime()
    await dispatch(runtime, base, handler)
    [item] = next(kept for key, (_, kept) in runtime.completed.items() if "pay" in key)
    assert "not_recorded" not in json.loads(item.payload)
