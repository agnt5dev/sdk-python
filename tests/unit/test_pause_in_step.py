"""A run that pauses inside a step, for a person or for a sleep.

The runtime has to know which steps a question is asked in before the run
pauses, and the pause ends their attempts without using up one of their tries.
"""

from __future__ import annotations

import asyncio
import base64
import json

import pytest

from agnt5 import Agent, tool, workflow_activation
from agnt5 import activation as activation_module
from agnt5.activation import (
    ActivationDecision,
    ActivationDecisionKind,
    ActivationKind,
    ActivationWriteOutcome,
    ActivationWriteResult,
    activation_id,
)
from agnt5.exceptions import ActivationError, ActivationErrorCode, DurableSleepSuspension
from agnt5.function import function
from agnt5.worker._executors import _workflow_dispatch_metadata

from .test_agent_tool_pause import ToolCallingModel
from .test_questions import Run
from .test_step_numbers import Journal

pytestmark = pytest.mark.asyncio

_names = iter(range(1000))


def identity(request):
    return activation_id(
        request.project_id,
        request.run_id,
        request.parent_activation_id,
        request.kind,
        request.stable_key,
    )


class Runtime(Journal):
    """Knows which steps are running. A pause and a lost worker both end their
    attempts, and the next begin of each is another one."""

    def __init__(self) -> None:
        super().__init__()
        self.active: dict[str, str] = {}
        # What the start of a step gets instead of being recorded.
        self.start_error: Exception | None = None
        self.begin_error: Exception | None = None
        self.begin_kind: ActivationDecisionKind | None = None

    async def begin(self, request):
        step = request.kind is ActivationKind.STEP
        if step and self.begin_error is not None:
            raise self.begin_error
        if step and self.begin_kind is not None:
            return ActivationDecision(self.begin_kind, identity(request), 1, 1)
        if identity(request) in self.active:
            self.attempts[identity(request)] -= 1
        decision = await super().begin(request)
        if decision.kind is ActivationDecisionKind.EXECUTE:
            self.active[identity(request)] = request.stable_key
        return decision

    async def fail(self, **request):
        self.active.pop(request["activation_id"], None)
        return await super().fail(**request)

    async def complete(self, **request):
        self.active.pop(request["activation_id"], None)
        return await super().complete(**request)

    async def write(self, write):
        self.calls.append(("write", write))
        step, status, fence = identity(write.request), "ACTIVE", b"fence"
        if write.completed is not None:
            self.committed[step], status, fence = write.completed.output, "COMPLETED", b""
        elif write.failed is not None:
            status, fence = "RETRY_READY" if write.failed.retryable else "FAILED", b""
            if not write.failed.retryable:
                self.failures[step] = (write.failed.error_code, write.failed.error_data)
        elif self.start_error is not None:
            raise self.start_error
        self.attempts[step] = write.attempt
        self.active.pop(step, None)
        if status == "ACTIVE":
            self.active[step] = write.request.stable_key
        return ActivationWriteResult(
            outcome=ActivationWriteOutcome.WRITTEN,
            activation_id=step,
            attempt=write.attempt,
            accepted_journal_offset=1,
            status=status,
            fence_token=fence,
        )


class Pauses(Run):
    """``Run`` that can also sleep, with steps recorded by one write each while
    the run has nothing recorded."""

    def __init__(self, workflow, *, writes=True, **metadata) -> None:
        super().__init__(workflow, durable_suspension_v1="true", **metadata)
        self.journal = Runtime()
        self.writes = writes
        self.slept = 0
        # The keys of the steps that the runtime knew were running at each pause.
        self.open: list[list[str]] = []

    def context(self):
        self.metadata.pop("activations_recorded", None)
        if self.writes:
            self.metadata["activation_writes_v1"] = "true"
            if not self.journal.attempts:
                self.metadata["activations_recorded"] = "none"
        return super().context()

    async def attempt(self):
        try:
            result = await super().attempt()
        except DurableSleepSuspension as sleep:
            self.slept += 1
            encoded = base64.urlsafe_b64encode(sleep.continuation).decode()
            self.pause = _workflow_dispatch_metadata(
                type("Request", (), {"metadata": {"continuation_b64": encoded}})
            )
            self.pause.update(timer_key=sleep.timer_key, activation_id=sleep.activation_id)
            result = None
        if result is None:
            self.open.append(sorted(self.journal.active.values()))
            self.journal.active.clear()
        return result

    async def finish(self):
        for _ in range(12):
            result = await self.attempt()
            if result is not None:
                return result
            if "timer_key" not in self.pause:
                self.answer("yes")
        raise AssertionError("still pausing")


def step(body, tries: int = 1):
    """A function step that runs ``body``, tried up to ``tries`` times."""

    @function(
        name=f"pausing_{next(_names)}",
        retries={"max_attempts": tries, "initial_interval_ms": 0},
    )
    async def pausing(ctx):
        return await body()

    return pausing


class Charge:
    """A step that pauses and then charges. Every charge fails."""

    def __init__(self, pause, *, tries=2, **run) -> None:
        self.pause, self.charges = pause, 0
        self.step = step(self.body, tries)
        self.run = Pauses(self.workflow, **run)

    async def body(self):
        await self.pause(self.context)
        self.charges += 1
        raise ConnectionError("card network down")

    async def workflow(self, context):
        self.context = context
        return await context.step(self.step)


async def asks(context):
    await context.wait_for_user("Charge?")


async def asks_twice(context):
    await context.wait_for_user("Charge?")
    await context.wait_for_user("Sure?")


async def sleeps(context):
    await context.sleep(60, name="wait")


async def asks_and_sleeps(context):
    await context.wait_for_user("Charge?")
    await context.sleep(60)


async def asks_in_a_step(context):
    await context.step("confirm", lambda: context.wait_for_user("Charge?"))


async def sleeps_in_a_step(context):
    async def body():
        await context.sleep(60, name="wait")
        return True

    await context.step("wait", body)


PAUSES = [asks, asks_twice, sleeps, asks_and_sleeps, asks_in_a_step, sleeps_in_a_step]
written_or_not = pytest.mark.parametrize("writes", [True, False])


@written_or_not
@pytest.mark.parametrize("by_reference", [True, False])
@pytest.mark.parametrize("pause", PAUSES)
async def test_a_pause_uses_up_no_try(pause, by_reference, writes):
    metadata = {"resume_state_by_reference_v1": "true"} if by_reference else {}
    charge = Charge(pause, writes=writes, **metadata)
    with pytest.raises(ConnectionError):
        await charge.run.finish()
    assert charge.charges == 2


@written_or_not
@pytest.mark.parametrize("pause", PAUSES)
async def test_a_lost_worker_still_uses_one_up(pause, writes):
    charge = Charge(pause, tries=2, writes=writes)
    assert await charge.run.attempt() is None
    if "timer_key" not in charge.run.pause:
        charge.run.answer("yes")

    # The worker is gone after it started the step again.
    begin = charge.run.journal.begin

    async def lost(request):
        await begin(request)
        raise asyncio.CancelledError

    charge.run.journal.begin = lost
    with pytest.raises(asyncio.CancelledError):
        await charge.run.attempt()
    charge.run.journal.begin = begin
    charge.run.journal.active.clear()

    with pytest.raises(ConnectionError):
        await charge.run.finish()
    assert charge.charges == 1


@written_or_not
async def test_the_wait_between_tries_starts_from_the_first(monkeypatch, writes):
    from agnt5 import _retry_utils

    waits = []
    monkeypatch.setattr(
        _retry_utils, "calculate_backoff_delay", lambda number, *_: waits.append(number) or 0
    )
    charge = Charge(asks_twice, tries=3, writes=writes)
    with pytest.raises(ConnectionError):
        await charge.run.finish()
    assert waits == [0, 1]


@written_or_not
async def test_a_pause_uses_up_no_try_of_a_step_beside_it(writes):
    """The pause of one branch ends the attempt of the other's step as well."""
    current, charges = {}, []

    async def asking():
        return await current["context"].wait_for_user("Go on?")

    async def beside():
        await current["context"].wait_for_user("Charge?")
        charges.append(1)
        raise ConnectionError("card network down")

    first, second = step(asking, 2), step(beside, 2)

    async def workflow(context):
        current["context"] = context
        return await asyncio.gather(context.step(first), context.step(second))

    run = Pauses(workflow, writes=writes)
    with pytest.raises(ConnectionError):
        await run.finish()
    assert len(charges) == 2


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("tries", [1, 3])
async def test_the_steps_around_a_question_are_recorded_before_the_run_pauses(depth, tries):
    async def workflow(context):
        async def body():
            return await context.wait_for_user("Go on?")

        for _ in range(depth):
            inner = step(body, tries)

            async def body(inner=inner):  # noqa: F811
                return await context.step(inner)

        return await body()

    run = Pauses(workflow)
    assert await run.attempt() is None
    assert len(run.open[0]) == depth
    # Nothing but their starts.
    assert [phase for phase, _ in run.journal.calls] == ["write"] * depth
    assert all(w.completed is None and w.failed is None for _, w in run.journal.calls)


async def test_a_question_outside_steps_records_nothing():
    async def workflow(context):
        return await context.wait_for_user("Go on?")

    run = Pauses(workflow)
    assert await run.attempt() is None
    assert run.journal.calls == []


async def test_a_start_that_is_not_taken_is_begun_before_the_question():
    async def workflow(context):
        return await context.step("ask", lambda: context.wait_for_user("Go on?"))

    run = Pauses(workflow)
    run.journal.start_error = ActivationError(ActivationErrorCode.UNKNOWN_OUTCOME, "lost")
    assert await run.attempt() is None
    assert [phase for phase, _ in run.journal.calls] == ["write", "begin"]
    assert len(run.open[0]) == 1


async def test_a_sleep_waits_for_a_start_that_is_being_recorded(monkeypatch):
    """Otherwise it isn't known whether the sleep ends an attempt."""
    monkeypatch.setattr(activation_module, "_LATE_BEGIN_SECONDS", 0)
    charge = Charge(sleeps)
    write, sent = charge.run.journal.write, asyncio.Event()

    async def slow(request):
        if request.completed is None and request.failed is None:
            sent.set()
            await asyncio.sleep(0.2)
        return await write(request)

    async def pause(context):
        await sent.wait()
        await sleeps(context)

    charge.run.journal.write = slow
    charge.pause = pause
    assert await charge.run.attempt() is None
    assert len(charge.run.open[0]) == 2  # The step and the sleep.
    with pytest.raises(ConnectionError):
        await charge.run.finish()
    assert charge.charges == 2


FAILURES = {
    "unreachable": {"begin_error": ActivationError(ActivationErrorCode.UNKNOWN_OUTCOME, "gone")},
    "another error": {"begin_error": RuntimeError("gone")},
    "refused": {"begin_kind": ActivationDecisionKind.WAIT},
}


@pytest.mark.parametrize("failure", FAILURES)
@pytest.mark.parametrize("tries", [1, 3])
@pytest.mark.parametrize("nested", [True, False])
async def test_nothing_is_asked_when_a_start_cannot_be_recorded(failure, tries, nested):
    raised = []

    async def ask():
        try:
            return await current["context"].wait_for_user("Go on?")
        except Exception as error:
            raised.append(error)
            raise

    current = {}
    inner = step(ask, tries)
    outer = step(lambda: current["context"].step(inner), tries)

    async def workflow(context):
        current["context"] = context
        return await context.step(outer if nested else inner)

    run = Pauses(workflow)
    run.journal.start_error = ConnectionError("gone")
    for name, value in FAILURES[failure].items():
        setattr(run.journal, name, value)
    events = []
    emit = run.context

    def context():
        made = emit()

        async def record(event):
            events.append(event)

        made.emit_async = record
        return made

    run.context = context
    with pytest.raises(ActivationError):
        await run.attempt()
    assert run.asked == [] and events == []
    assert len(raised) == 1
    # An agent doesn't take it for a tool's error, and no step ends with it.
    assert activation_module._fails_the_run(raised[0])
    assert run.journal.failures == {}
    assert not any(phase == "fail" for phase, _ in run.journal.calls)

    # Trying the run again asks.
    run.journal.start_error = run.journal.begin_error = run.journal.begin_kind = None
    assert await run.attempt() is None
    assert run.asked == ["Go on?"]


@pytest.mark.parametrize("refused", [True, False])
async def test_an_agent_stops_when_its_question_cannot_be_asked(refused):
    """Its model would take the error for the tool's and go on without the person."""
    current = {}

    @tool(name=f"asks_{next(_names)}", auto_schema=True)
    async def asks_someone(ctx) -> str:
        """Ask."""
        run.journal.start_error = ConnectionError("gone")
        if refused:
            run.journal.begin_kind = ActivationDecisionKind.WAIT
        else:
            run.journal.begin_error = RuntimeError("gone")
        return await current["context"].wait_for_user("Go on?")

    model = ToolCallingModel(asks_someone.name)
    agent = Agent(name="asker", model=model, instructions="Ask.", tools=[asks_someone])

    async def workflow(context):
        current["context"] = context

        async def body():
            return (await agent.run("Go", context=context)).output

        return await context.step("agent", body)

    run = Pauses(workflow)
    with pytest.raises(ActivationError):
        await run.attempt()
    assert run.asked == []
    assert len(model.requests) == 1
    assert run.journal.failures == {}


async def test_the_pause_says_so_in_a_way_that_earlier_versions_ignore():
    charge = Charge(asks)
    await charge.run.attempt()
    saved = [
        event
        for event in json.loads(charge.run.pause["step_events"])
        if event["step_name"].startswith(workflow_activation._PAUSED)
    ]
    assert [event["result"] for event in saved] == ["1"]
    assert saved[0]["step_name"].startswith("__agnt5__/")


@pytest.mark.parametrize("writes", [True, False])
@pytest.mark.parametrize(
    "price, asked", [(1000, ["Charge 10?", "Charge 1000?"]), (10, ["Charge 10?"])]
)
async def test_a_sleep_after_a_failed_try_keeps_its_answer_for_the_same_question_only(
    writes, price, asked
):
    charged = []

    async def body():
        if charged:
            await run.last.sleep(60, name="cool off")
        amount = price if charged else 10
        if await run.last.wait_for_user(f"Charge {amount}?", "approval") != "yes":
            return "not charged"
        charged.append(amount)
        if len(charged) == 1:
            raise ConnectionError("card network down")
        return "charged"

    pay = step(body, tries=2)
    run = Pauses(lambda context: context.step(pay), writes=writes)
    assert await run.attempt() is None
    run.answer("yes")
    assert await run.attempt() is None
    assert run.slept == 1
    result = await run.attempt()
    if price == 1000:
        run.answer("no")
        result = await run.attempt()
    assert result == ("charged" if price == 10 else "not charged")
    assert charged == ([10, 10] if price == 10 else [10])
    assert run.asked == asked


@pytest.mark.parametrize("writes", [True, False])
async def test_a_try_that_fails_before_it_reads_the_yes_counts_too(writes):
    """Then the run sleeps, and the resumed run asks to charge something else."""
    tries, charged = [], []

    async def body():
        tries.append(1)
        if len(tries) == 2:
            raise ConnectionError("down")
        if len(tries) > 2:
            await run.last.sleep(60, name="cool off")
        amount = 1000 if len(tries) > 2 else 10
        if await run.last.wait_for_user(f"Charge {amount}?", "approval") != "yes":
            return "not charged"
        charged.append(amount)
        return "charged"

    pay = step(body, tries=2)
    run = Pauses(lambda context: context.step(pay), writes=writes)
    assert await run.attempt() is None
    run.answer("yes")
    assert await run.attempt() is None
    assert run.slept == 1
    assert await run.attempt() is None
    run.answer("no")
    assert await run.attempt() == "not charged"
    assert (run.asked, charged) == (["Charge 10?", "Charge 1000?"], [])
