"""Steps inside steps: their numbers, and runs an earlier version numbered.

Earlier versions counted a step inside another one together with the
workflow's own, so the same history has other keys. ``Journal`` stands for the
runtime, and ``saved`` puts in it what an earlier version recorded.
"""

from __future__ import annotations

import asyncio
import json
import re

import pytest

from agnt5 import step
from agnt5._serialization import serialize
from agnt5._step_numbers import STEP_NUMBERING
from agnt5.activation import (
    ActivationDecision,
    ActivationDecisionKind,
    ActivationKind,
    NativeActivationTransport,
    activation_id,
)
from agnt5.exceptions import (
    ActivationError,
    ActivationErrorCode,
    DurableSleepSuspension,
    WaitingForUserInputException,
)
from agnt5.function import function
from agnt5.tool import tool
from agnt5.workflow import WorkflowContext

from .test_step import JournalTransport, workflow_context

ANSWERED = {
    "workflow_correlation_id": "wf",
    "user_response": "yes",
    "pause_index": "0",
    "step_correlation_id": "pause-1",
    "lease_attempt": "0",
}


@pytest.fixture(autouse=True)
def quick_retries(monkeypatch):
    monkeypatch.setattr("agnt5.activation._LOOKUP_RETRY_SECONDS", 0)


class Journal(JournalTransport):
    def __init__(self) -> None:
        super().__init__()
        self.lookups: list[str] = []
        self.finished: set[str] = set()
        self.lookup_errors = 0
        self.failures: dict[str, tuple[str, bytes]] = {}

    def saved(
        self,
        key: str,
        output: object = None,
        *,
        finished: bool = True,
        failed: str | None = None,
    ) -> None:
        identity = activation_id("project-1", "run-1", "", ActivationKind.STEP, key)
        self.attempts[identity] = 1
        if failed is not None:
            error = {"type": "ConnectionError", "message": failed}
            self.failures[identity] = ("STEP_FAILED", json.dumps(error).encode())
            return
        if finished:
            self.committed[identity] = serialize(output)
            self.finished.add(key)

    async def begin(self, request):
        identity = activation_id(
            request.project_id,
            request.run_id,
            request.parent_activation_id,
            request.kind,
            request.stable_key,
        )
        if identity in self.failures:
            self.calls.append(("begin", request))
            code, data = self.failures[identity]
            return ActivationDecision(
                kind=ActivationDecisionKind.UNKNOWN_OUTCOME,
                activation_id=identity,
                attempt=self.attempts[identity],
                accepted_journal_offset=1,
                error_code=code,
                error_data=data,
            )
        return await super().begin(request)

    async def fail(self, **request):
        if not request["retryable"]:
            self.failures[request["activation_id"]] = (request["error_code"], request["error_data"])
        return await super().fail(**request)

    async def complete(self, **request):
        begun = [r for phase, r in self.calls if phase == "begin"]
        for r in begun:
            identity = activation_id(
                r.project_id, r.run_id, r.parent_activation_id, r.kind, r.stable_key
            )
            if identity == request["activation_id"]:
                self.finished.add(r.stable_key)
        return await super().complete(**request)

    async def find_step(self, project_id: str, run_id: str, step_key: str) -> bool:
        assert (project_id, run_id) == ("project-1", "run-1")
        self.lookups.append(step_key)
        await asyncio.sleep(0)
        if self.lookup_errors:
            self.lookup_errors -= 1
            raise RuntimeError("connection refused")
        return step_key in self.finished

    def begun(self) -> list[str]:
        """The keys begun, without the part that says which step one is inside."""
        keys = [r.stable_key for phase, r in self.calls if phase == "begin"]
        return [re.sub(r"(:inner-\d+)-[0-9a-f]{12}", r"\1", key) for key in keys]

    def old_lookups(self) -> list[str]:
        return [key for key in self.lookups if ":inner-" not in key]


def attempt(journal: Journal, resumed: dict[str, str] | None = None) -> WorkflowContext:
    """A new attempt of the run, as a worker starts it."""
    journal.calls.clear()
    plain, entity, probe = workflow_context(journal)
    probe.queue_event = lambda **event: None
    context = WorkflowContext(
        workflow_entity=entity,
        run_id="run-1",
        worker=probe,
        activation_client=plain._activation_client,
        trace_metadata={**plain._trace_metadata, **(resumed or {})},
    )
    if resumed and "user_response" in resumed:
        entity.inject_user_response(resumed["user_response"])
        entity._resumed_pause_index = 0
    return context


async def order(context: WorkflowContext, ran: list[str], name: str = "order") -> str:
    async def body() -> str:
        return await context.step("charge", lambda: ran.append("charge") or "charged")

    return await context.step(name, body)


def work(ran: list[str], name: str):
    return lambda: ran.append(name) or name


@pytest.mark.asyncio
async def test_the_workflows_own_steps_keep_their_numbers_on_a_replay():
    journal, ran = Journal(), []

    async def workflow(context):
        await order(context, ran)
        await order(context, ran)
        return await context.step("ship", work(ran, "ship"))

    assert await workflow(attempt(journal)) == "ship"
    assert journal.begun() == [
        "step:order:0",
        "step:charge:inner-0",
        "step:order:1",
        "step:charge:inner-0",
        "step:ship:2",
    ]
    assert await workflow(attempt(journal)) == "ship"
    assert journal.begun() == ["step:order:0", "step:order:1", "step:ship:2"]
    assert ran == ["charge", "charge", "ship"]
    assert journal.lookups == []


@pytest.mark.asyncio
async def test_a_step_after_a_nested_one_gets_its_own_result_by_the_same_name():
    journal, ran = Journal(), []

    async def workflow(context):
        await order(context, ran)
        return await context.step("charge", work(ran, "own charge"))

    assert await workflow(attempt(journal)) == "own charge"
    assert await workflow(attempt(journal)) == "own charge"
    assert ran == ["charge", "own charge"]


@pytest.mark.asyncio
async def test_a_step_that_is_tried_again_keeps_its_finished_inner_steps():
    journal, ran = Journal(), []
    context = attempt(journal)

    @function(name="numbers_retried_outer", retries={"max_attempts": 2, "initial_interval_ms": 0})
    async def outer(ctx):
        await context.step("charge", work(ran, "charge"))
        ran.append("outer")
        if ran.count("outer") == 1:
            raise ValueError("again")
        return "done"

    assert await context.step(outer) == "done"
    assert ran == ["charge", "outer", "outer"]


@pytest.mark.asyncio
async def test_an_inner_step_with_a_key_is_one_step_in_the_run():
    journal, ran = Journal(), []
    journal.saved("step:charge:invoice-7", "charged before")
    context = attempt(journal)

    async def body():
        return await context.step("charge", work(ran, "charge"), key="invoice-7")

    assert await context.step("order", body) == "charged before"
    assert await context.step("again", body) == "charged before"
    assert journal.begun()[-2:] == ["step:again:1", "step:charge:invoice-7"]
    assert ran == []


@pytest.mark.asyncio
async def test_an_old_run_stops_before_it_repeats_a_finished_step():
    journal, ran = Journal(), []
    for key in ("step:order:0", "step:charge:1", "step:ship:2"):
        journal.saved(key)
    context = attempt(journal, ANSWERED)

    await order(context, ran)
    with pytest.raises(ActivationError) as caught:
        await context.step("ship", work(ran, "ship"))

    assert caught.value.code is ActivationErrorCode.NON_DETERMINISTIC_REPLAY
    for part in ("'ship' already finished", "earlier SDK version", "Start the run again"):
        assert part in str(caught.value)
    assert "a second time" in str(caught.value)
    assert journal.lookups == [f"step:ship:{number}" for number in range(2, 34)]
    assert ran == []
    # Nothing is recorded, and a workflow that caught the error can't go on.
    assert not [phase for phase, _ in journal.calls if phase in ("fail", "complete")]
    with pytest.raises(ActivationError, match="'ship' already finished"):
        await context.step("notify", work(ran, "notify"))
    with pytest.raises(ActivationError, match="'ship' already finished"):
        context._step_numbers.raise_if_stopped()
    assert ran == []


@pytest.mark.asyncio
async def test_an_old_run_is_checked_once_and_then_goes_on():
    journal, ran = Journal(), []
    for key in ("step:order:0", "step:charge:1"):
        journal.saved(key)
    context = attempt(journal, ANSWERED)

    await order(context, ran)
    assert await context.wait_for_user("Go on?") == "yes"
    await asyncio.gather(*(context.step(name, work(ran, name)) for name in ("a", "b")))
    await context.step("c", work(ran, "c"))

    assert len(journal.lookups) == 32
    assert ran == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_a_tool_can_hold_steps_too_so_any_old_run_is_checked():
    journal, ran = Journal(), []

    @step
    async def fetch(value: int) -> int:
        ran.append("fetch")
        return value

    context = attempt(journal, ANSWERED)
    assert await context.wait_for_user("Go on?") == "yes"
    await context.step(fetch, 1)
    await context.step(fetch, 2)
    await context.step("save", work(ran, "save"))
    assert len(journal.lookups) == 32


@pytest.mark.asyncio
async def test_a_step_that_failed_before_the_pause_does_not_end_the_check():
    journal, ran = Journal(), []
    for key in ("step:order:0", "step:charge:1", "step:pay:3"):
        journal.saved(key)
    journal.saved("step:ship:2", finished=False)
    context = attempt(journal, ANSWERED)

    await order(context, ran)
    await context.step("ship", work(ran, "ship"))
    with pytest.raises(ActivationError, match="'pay' already finished"):
        await context.step("pay", work(ran, "pay"))
    assert ran == ["ship"]


@pytest.mark.asyncio
async def test_a_lookup_that_fails_is_tried_again():
    journal, ran = Journal(), []
    journal.saved("step:order:0")
    journal.lookup_errors = 40
    context = attempt(journal, ANSWERED)
    await order(context, ran)
    assert await context.step("ship", work(ran, "ship")) == "ship"


@pytest.mark.asyncio
async def test_a_lookup_that_keeps_failing_ends_the_attempt_and_never_counts_as_not_found():
    journal, ran = Journal(), []
    for key in ("step:order:0", "step:charge:1", "step:ship:2"):
        journal.saved(key)
    journal.lookup_errors = 10_000
    context = attempt(journal, ANSWERED)
    await order(context, ran)
    with pytest.raises(ActivationError, match="couldn't look up"):
        await context.step("ship", work(ran, "ship"))
    assert len(journal.lookups) == 32 * 6
    assert "fail" not in [phase for phase, _ in journal.calls]

    # The next attempt looks again, though "ship" was started by the last one.
    journal.lookup_errors = 0
    context = attempt(journal, ANSWERED)
    await order(context, ran)
    with pytest.raises(ActivationError, match="'ship' already finished"):
        await context.step("ship", work(ran, "ship"))
    assert ran == []


@pytest.mark.asyncio
async def test_a_finished_step_inside_an_interrupted_old_one_does_not_run_again():
    """After a crash with no pause, so nothing says which version began the run."""
    journal, ran = Journal(), []
    journal.saved("step:order:0", finished=False)
    journal.saved("step:charge:1", "charged before")

    async def workflow(context):
        result = await order(context, ran)
        await context.step("ship", work(ran, "ship"))
        return result

    assert await workflow(attempt(journal)) == "charged before"
    assert journal.old_lookups() == [f"step:charge:{number}" for number in range(1, 33)]
    assert await workflow(attempt(journal)) == "charged before"
    assert journal.begun() == ["step:order:0", "step:ship:1"]
    assert ran == ["ship"]


@pytest.mark.asyncio
async def test_steps_deeper_in_an_interrupted_old_one_are_found_too():
    journal, ran = Journal(), []
    journal.saved("step:order:0", finished=False)
    journal.saved("step:charge:1", finished=False)
    journal.saved("step:card:2", "card before")
    context = attempt(journal)

    async def charge():
        return await context.step("card", work(ran, "card"))

    async def body():
        return await context.step("charge", charge)

    assert await context.step("order", body) == "card before"
    assert ran == []


@pytest.mark.asyncio
async def test_a_step_inside_a_tool_keeps_its_old_result_too():
    journal, ran = Journal(), []

    @tool(name="numbers_tool", description="Charge a card")
    async def charge_tool(ctx) -> str:
        return await ctx.step("charge", work(ran, "charge"))

    context = attempt(journal)
    await charge_tool.invoke(context)
    (started,) = [
        r for phase, r in journal.calls if phase == "begin" and r.kind == ActivationKind.TOOL
    ]
    ran.clear()

    # The same history from an old version that crashed inside the tool.
    journal = Journal()
    identity = activation_id(
        "project-1", "run-1", started.parent_activation_id, started.kind, started.stable_key
    )
    journal.attempts[identity] = 1
    journal.saved("step:charge:0", "charged before")
    assert await charge_tool.invoke(attempt(journal)) == "charged before"
    assert ran == []


@pytest.mark.asyncio
async def test_a_failed_lookup_leaves_the_inner_step_unstarted():
    """Once started here, it counts as one with the new numbers."""
    journal, ran = Journal(), []
    journal.saved("step:order:0", finished=False)
    journal.saved("step:charge:1", "charged before")
    journal.lookup_errors = 10_000
    with pytest.raises(ActivationError, match="couldn't look up"):
        await order(attempt(journal), ran)
    assert journal.begun() == ["step:order:0"]

    journal.lookup_errors = 0
    assert await order(attempt(journal), ran) == "charged before"
    assert ran == []


@pytest.mark.asyncio
async def test_an_inner_step_this_version_started_never_takes_an_old_result():
    """The workflow's own step can have the key an old inner step would have."""
    journal, ran = Journal(), []
    context = attempt(journal)

    async def interrupted():
        ran.append("charge")
        raise asyncio.CancelledError

    async def body():
        return await context.step("charge", interrupted)

    with pytest.raises(asyncio.CancelledError):
        await context.step("order", body)
    journal.saved("step:charge:1", "the workflow's own")

    assert await order(attempt(journal), ran) == "charged"
    assert ran == ["charge", "charge"]


@pytest.mark.asyncio
async def test_the_workflows_own_step_does_not_get_a_reused_inner_result():
    journal, ran = Journal(), []
    journal.saved("step:order:0", finished=False)
    journal.saved("step:charge:1", "charged before")
    context = attempt(journal)
    await order(context, ran)
    with pytest.raises(ActivationError, match="'charge' already finished"):
        await context.step("charge", work(ran, "own charge"))
    assert ran == []


@pytest.mark.asyncio
@pytest.mark.parametrize("recorded, looks", [(None, True), ("none", False)])
async def test_an_outer_step_the_runtime_never_saw_start(recorded, looks):
    """With step writes, a crash can leave the inner steps recorded alone."""
    journal, ran = Journal(), []
    journal.saved("step:charge:1", "charged before")
    offered = {"activation_writes_v1": "true"}
    if recorded:
        offered["activations_recorded"] = recorded
    result = await order(attempt(journal, offered), ran)
    assert (result == "charged before") is looks
    assert bool(journal.lookups) is looks


async def pause(context: WorkflowContext) -> dict:
    """The resume data the next pause saves."""
    with pytest.raises(DurableSleepSuspension) as caught:
        await context.sleep(60, name="wait")
    return json.loads(caught.value.continuation)


@pytest.mark.asyncio
async def test_a_timer_pause_says_which_numbers_its_run_has():
    journal, ran = Journal(), []
    durable = {"durable_suspension_v1": "true"}
    context = attempt(journal, durable)
    await order(context, ran)
    marker = (await pause(context))[STEP_NUMBERING]

    fired = {
        **durable,
        "workflow_correlation_id": "wf",
        "timer_key": "sleep:wait",
        "activation_id": activation_id(
            "project-1", "run-1", "", ActivationKind.TIMER, "sleep:wait"
        ),
    }
    for metadata, checked in ((fired, True), ({**fired, STEP_NUMBERING: marker}, False)):
        journal.lookups.clear()
        context = attempt(journal, metadata)
        await order(context, ran)
        await context.sleep(60, name="wait")
        await context.step(f"ship {checked}", work(ran, "ship"))
        assert bool(journal.lookups) is checked


@pytest.mark.asyncio
async def test_an_old_run_says_nothing_until_its_steps_were_checked():
    journal, ran = Journal(), []
    for key in ("step:order:0", "step:charge:1"):
        journal.saved(key)
    context = attempt(journal, {**ANSWERED, "durable_suspension_v1": "true"})
    await order(context, ran)
    assert await context.wait_for_user("Go on?") == "yes"
    assert context._step_numbers.marker("timer:x") is None
    await context.step("notify", work(ran, "notify"))
    assert (await pause(context))[STEP_NUMBERING] == "timer:sleep:wait"


@pytest.mark.asyncio
async def test_a_question_says_which_numbers_its_run_has():
    journal = Journal()
    context = attempt(journal)
    emitted = []

    async def emit(event):
        emitted.append(event)

    context.emit_async = emit
    context._trace_metadata.pop("dispatch_mode")
    with pytest.raises(WaitingForUserInputException):
        await context.wait_for_user("Go on?")
    metadata = emitted[-1].metadata
    assert metadata[STEP_NUMBERING] == f"pause:{metadata['step_correlation_id']}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resumed, checked",
    [
        (ANSWERED, True),
        ({**ANSWERED, STEP_NUMBERING: "pause:pause-1"}, False),
        # Left over from an earlier pause of the run.
        ({**ANSWERED, STEP_NUMBERING: "pause:pause-0"}, True),
        # The runtime made this pause, so it can't say.
        ({"agnt5_resume_source_id": "approval"}, False),
    ],
)
async def test_which_resumed_runs_are_checked(resumed, checked):
    assert attempt(Journal(), resumed)._step_numbers.old_run is checked


@pytest.mark.asyncio
async def test_an_old_run_paused_inside_a_step_goes_on_from_that_pause():
    journal, ran = Journal(), []
    journal.saved("step:order:0", finished=False)
    journal.saved("step:charge:1", "charged before")
    timer = activation_id("project-1", "run-1", "", ActivationKind.TIMER, "sleep:sleep_2")
    context = attempt(
        journal,
        {
            "durable_suspension_v1": "true",
            "workflow_correlation_id": "wf",
            "timer_key": "sleep:sleep_2",
            "activation_id": timer,
        },
    )

    async def body():
        await context.step("charge", work(ran, "charge"))
        await context.sleep(60)
        return "done"

    assert await context.step("order", body) == "done"
    assert ran == []


@pytest.mark.asyncio
async def test_a_new_step_after_the_pause_never_takes_a_result_from_before_it():
    """The steps inside it get numbers that old inner steps may have had."""
    journal, ran = Journal(), []
    for key in ("step:order:0", "step:charge:1", "step:charge:2"):
        journal.saved(key, "charged before")
    context = attempt(journal, ANSWERED)
    await context.step("order", work(ran, "order"))
    assert await context.wait_for_user("Go on?") == "yes"
    assert await order(context, ran, "second order") == "charged"
    assert ran == ["charge"]


@pytest.mark.asyncio
async def test_a_finished_step_inside_one_whose_number_moved_stops_the_run():
    """An old run paused inside its second step with others inside."""
    journal, ran = Journal(), []
    for key in ("step:order:0", "step:charge:1", "step:charge:3"):
        journal.saved(key)
    journal.saved("step:second order:2", finished=False)
    context = attempt(journal, ANSWERED)
    await order(context, ran)
    with pytest.raises(ActivationError, match="'charge' already finished"):
        await order(context, ran, "second order")
    assert ran == []


# An outer step that is tried again after a step inside it failed.

_outers = iter(range(1000))


def retried(body, tries: int = 3):
    """A function step that runs ``body``, tried up to ``tries`` times."""

    @function(
        name=f"numbers_outer_{next(_outers)}",
        retries={"max_attempts": tries, "initial_interval_ms": 0},
    )
    async def outer(ctx):
        return await body()

    return outer


def flaky(ran: list[str], name: str, fails: int = 1):
    """Work that fails its first ``fails`` times."""

    def run():
        ran.append(name)
        if ran.count(name) <= fails:
            raise ConnectionError(f"{name} fails")
        return f"{name} done"

    return run


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [1, 2])
async def test_a_try_after_a_failure_runs_the_failed_inner_step_and_keeps_the_finished(fails):
    journal, ran = Journal(), []
    context = attempt(journal)

    async def body():
        await context.step("charge", work(ran, "charge"))
        return await context.step("call_api", flaky(ran, "call_api", fails))

    assert await context.step(retried(body)) == "call_api done"
    assert ran == ["charge", *["call_api"] * (fails + 1)]


@pytest.mark.asyncio
async def test_a_step_the_body_went_on_from_keeps_its_failure_on_the_next_try():
    """Otherwise the first choice and the fallback could both be charged."""
    journal, ran = Journal(), []
    context = attempt(journal)

    async def body():
        try:
            await context.step("card", flaky(ran, "card"))
        except ConnectionError:
            await context.step("bank", work(ran, "bank"))
        return await context.step("receipt", flaky(ran, "receipt"))

    assert await context.step(retried(body)) == "receipt done"
    assert ran == ["card", "bank", "receipt", "receipt"]


@pytest.mark.asyncio
@pytest.mark.parametrize("chained", [True, False])
async def test_the_error_that_ended_the_try_runs_again_though_a_step_followed_it(chained):
    journal, ran = Journal(), []
    context = attempt(journal)

    async def body():
        try:
            return await context.step("call_api", flaky(ran, "call_api"))
        except ConnectionError:
            await context.step("alert", work(ran, "alert"))
            if chained:
                raise RuntimeError("no answer")
            raise

    assert await context.step(retried(body)) == "call_api done"
    assert ran == ["call_api", "alert", "call_api"]


@pytest.mark.asyncio
@pytest.mark.parametrize("collect", [True, False])
async def test_steps_that_failed_side_by_side_all_run_again(collect):
    journal, ran = Journal(), []
    context = attempt(journal)

    async def lane(name):
        await context.step(name, flaky(ran, name))
        return await context.step(f"{name} next", work(ran, f"{name} next"))

    async def fine():
        await asyncio.sleep(0.01)
        await context.step("fine", work(ran, "fine"))
        await context.step("fine next", work(ran, "fine next"))

    async def body():
        results = await asyncio.gather(lane("a"), lane("b"), fine(), return_exceptions=collect)
        if any(isinstance(result, Exception) for result in results):
            raise RuntimeError("some failed")
        return "ok"

    if not collect:
        # The first error ends the try while other steps still run, so only
        # that the step gets through is fixed.
        assert await context.step(retried(body)) == "ok"
        return
    assert await context.step(retried(body, tries=2)) == "ok"
    assert sorted(ran) == ["a", "a", "a next", "b", "b", "b next", "fine", "fine next"]


@pytest.mark.asyncio
async def test_a_finished_step_deeper_inside_a_failed_one_keeps_its_result():
    journal, ran = Journal(), []
    context = attempt(journal)

    async def middle():
        await context.step("charge", work(ran, "charge"))
        return await context.step("call_api", flaky(ran, "call_api"))

    async def body():
        return await context.step("middle", middle)

    assert await context.step(retried(body)) == "call_api done"
    assert ran == ["charge", "call_api", "call_api"]


class Crash(BaseException):
    """The worker stops here."""


@pytest.mark.asyncio
@pytest.mark.parametrize("crash_after", ["first failure", "second try finished", "second failure"])
async def test_a_crash_around_the_tries_repeats_no_finished_step(crash_after):
    journal, ran, crashed = Journal(), [], []

    def crash_once(when):
        if crash_after == when and not crashed:
            crashed.append(when)
            raise Crash

    def outer(context):
        async def body():
            await context.step("charge", work(ran, "charge"))
            fails = 2 if crash_after == "second failure" else 1
            try:
                result = await context.step("call_api", flaky(ran, "call_api", fails))
            except ConnectionError:
                if ran.count("call_api") == 1:
                    crash_once("first failure")
                if ran.count("call_api") == 2:
                    crash_once("second failure")
                raise
            crash_once("second try finished")
            return result

        return body

    context = attempt(journal)
    step_once = retried(lambda: current(), tries=6)
    current = outer(context)
    with pytest.raises(Crash):
        await context.step(step_once)
    context = attempt(journal)
    current = outer(context)
    assert await context.step(step_once) == "call_api done"
    assert ran.count("charge") == 1
    assert ran.count("call_api") == (3 if crash_after == "second failure" else 2)


@pytest.mark.asyncio
async def test_a_caught_failure_replays_after_a_crash():
    journal, ran = Journal(), []

    async def order(context, crash):
        async def body():
            try:
                await context.step("card", flaky(ran, "card"))
            except ConnectionError as error:
                assert str(error) == "card fails"
                await context.step("bank", work(ran, "bank"))
            if crash:
                raise Crash
            return "paid"

        return await context.step("order", body)

    with pytest.raises(Crash):
        await order(attempt(journal), True)
    assert await order(attempt(journal), False) == "paid"
    assert ran == ["card", "bank"]


@pytest.mark.asyncio
async def test_a_step_an_old_version_finished_on_a_later_try_does_not_run_again():
    """0.20.1 gave each try new numbers: the first try's failed, the second's finished."""
    journal, ran = Journal(), []
    context = attempt(journal)

    async def body():
        return await context.step("charge", work(ran, "charge"))

    outer = retried(body, tries=5)
    journal.saved(f"step:{outer._agnt5_config.name}:0", finished=False)
    journal.saved("step:charge:1", failed="card declined")
    journal.saved("step:charge:2", "charged before")
    assert await context.step(outer) == "charged before"
    assert ran == []


@pytest.mark.asyncio
async def test_an_inner_step_finished_here_is_found_before_any_old_number_is_tried():
    """A step of the workflow's own can have the number, with other input."""
    journal, ran = Journal(), []

    async def charge(amount):
        ran.append(f"charge {amount}")
        return amount

    def body(context, crash):
        async def run():
            result = await context.step("charge", charge, 5)
            if crash:
                raise Crash
            return result

        return run

    context = attempt(journal)
    with pytest.raises(Crash):
        await context.step("order", body(context, True))
    await context.step("charge", charge, 9)
    context = attempt(journal)
    assert await context.step("order", body(context, False)) == 5
    assert ran == ["charge 5", "charge 9"]


@pytest.mark.asyncio
async def test_a_lookup_that_failed_connects_again(monkeypatch):
    connected = []

    class Lookups:
        def __init__(self, endpoint):
            assert endpoint == "http://runtime"

        async def connect(self):
            connected.append(self)

        async def get_memoized_step(self, project_id, run_id, step_key):
            if self is connected[0]:
                raise RuntimeError("certificate expired")
            return b"1"

    monkeypatch.setattr("agnt5.checkpoint.CheckpointClient", Lookups)
    transport = NativeActivationTransport(object(), "http://runtime")
    with pytest.raises(RuntimeError, match="certificate expired"):
        await transport.find_step("p", "r", "k")
    assert await asyncio.gather(*(transport.find_step("p", "r", "k") for _ in range(3))) == [
        True,
        True,
        True,
    ]
    assert len(connected) == 2
