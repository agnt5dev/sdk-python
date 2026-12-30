"""Every call of a step or a pause is its own, also when names repeat.

The same runs are played on each place a workflow can run: serverless, a worker
whose runtime offers no durable activations, and a worker with them. A run that
an earlier SDK version began keeps its old answers.
"""

import asyncio
import base64
import json
import logging
import sys

import pytest

from agnt5 import function
from agnt5._serialization import deserialize
from agnt5._step_identity import SavedSteps, StepCall
from agnt5.activation import (
    ActivationClient,
    ActivationCompletionReceipt,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationKind,
    activation_id,
)
from agnt5.exceptions import DurableSleepSuspension
from agnt5.serverless import (
    WorkerlessContext,
    WorkerlessSuspension,
    _checkpoint_payload_from_storage,
    _checkpoint_storage_from_payload,
)
from agnt5.workflow import WorkflowContext, WorkflowEntity

HOUR = 3600


class Crash(BaseException):
    """The worker dies here."""


class Clock:
    def __init__(self, monkeypatch):
        self.now = 1_800_000_000.0
        self.slept = []
        monkeypatch.setattr("time.time", lambda: self.now)

    async def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


class Run:
    """Plays the runtime's part: keeps what was saved and starts the workflow
    again after every pause and every crash."""

    def __init__(self, clock, body, crash_after=None):
        self.clock = clock
        self.body = body
        self.crash_after = crash_after
        self.ran = []
        self.paused = []
        self.points = 0

    def step(self, ctx, name, result, **options):
        async def work():
            self.ran.append(result)
            return result

        return ctx.step(name, work, **options)

    def point(self):
        self.points += 1
        if self.points == self.crash_after:
            raise Crash

    async def finish(self):
        for _ in range(20):
            ctx = self.start()
            try:
                return await self.body(self, ctx)
            except Crash:
                self.crashed(ctx)
            except (WorkerlessSuspension, DurableSleepSuspension) as pause:
                self.suspended(pause)
        raise AssertionError("the run never ended")


def over_the_wire(saved):
    """What the next invocation gets back of the checkpoint this one returned."""
    payload = json.dumps(_checkpoint_payload_from_storage(saved))
    return _checkpoint_storage_from_payload(json.loads(payload))


class ServerlessRun(Run):
    def __init__(self, clock, body, crash_after=None, saved=None):
        super().__init__(clock, body, crash_after)
        self.saved = saved or {}

    def start(self):
        return WorkerlessContext(
            invocation_id="run-1",
            run_id="run-1",
            attempt=1,
            component_name="wf",
            checkpoints=over_the_wire(self.saved),
        )

    def crashed(self, ctx):
        # As if the invocation had yielded here: a crash itself saves nothing.
        self.saved = ctx.checkpoint_snapshot()

    def suspended(self, pause):
        self.saved = pause.checkpoint
        self.paused.append(pause.timer_key)
        self.clock.now = max(self.clock.now, pause.ready_at_ms / 1000)


class Worker:
    async def emit_checkpoint(self, *_args, **_kwargs):
        return True


async def ignore(_event):
    return None


def quiet(ctx):
    ctx.emit = lambda _event: None
    ctx.emit_async = ignore
    ctx._emit_checkpoint_async = ignore
    return ctx


class OlderRuntimeRun(Run):
    """A worker of a runtime without durable activations. It sleeps in the
    worker, and a run's steps are saved when it asks the user something."""

    def __init__(self, clock, body, crash_after=None, saved=None):
        super().__init__(clock, body, crash_after)
        self.saved = [{"step_name": k, "result": v} for k, v in (saved or {}).items()]

    def start(self):
        entity = WorkflowEntity(run_id="run-1", component_name="wf")
        entity._step_events = json.loads(json.dumps(self.saved))
        entity._completed_steps = {e["step_name"]: e["result"] for e in entity._step_events}
        return quiet(WorkflowContext(workflow_entity=entity, run_id="run-1", worker=Worker()))

    def crashed(self, ctx):
        self.saved = ctx._workflow_entity.resume_step_events()


class Activations:
    """The runtime's record of a run's activations."""

    def __init__(self):
        self.done = {}
        self.begun = {}

    async def begin(self, request):
        ident = activation_id(
            request.project_id,
            request.run_id,
            request.parent_activation_id,
            request.kind,
            request.stable_key,
        )
        self.begun[ident] = request.stable_key
        replay = ident in self.done
        return ActivationDecision(
            kind=ActivationDecisionKind.REPLAY if replay else ActivationDecisionKind.EXECUTE,
            activation_id=ident,
            attempt=1,
            accepted_journal_offset=1,
            fence_token=b"" if replay else b"fence",
            replay_output=self.done.get(ident),
        )

    async def complete(self, **request):
        self.done[request["activation_id"]] = request["output"]
        return ActivationCompletionReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=2,
        )


class DurableRun(Run):
    """A worker with durable activations: the runtime holds steps and pauses."""

    by_reference = True

    def __init__(self, clock, body, crash_after=None, saved=None):
        super().__init__(clock, body, crash_after)
        self.activations = Activations()
        self.dispatch = {"completed_steps": saved} if saved else {}

    def start(self):
        entity = WorkflowEntity(run_id="run-1", component_name="wf")
        entity._completed_steps = dict(self.dispatch.get("completed_steps", {}))
        entity._step_events = list(self.dispatch.get("step_events", []))
        for event in entity._step_events:
            entity._completed_steps[event["step_name"]] = event["result"]
        metadata = {
            "project_id": "project-1",
            "worker_session_id": "session-1",
            "lease_id": "lease-1",
            "activation_artifact_sha256": base64.b64encode(b"a" * 32).decode(),
            "activation_definition_version": "v1",
            "component_name": "wf",
            "durable_activation_v1": "true",
            "durable_suspension_v1": "true",
        }
        if self.by_reference:
            metadata["resume_state_by_reference_v1"] = "true"
        for key in ("timer_key", "activation_id"):
            if key in self.dispatch:
                metadata[key] = self.dispatch[key]
        return quiet(
            WorkflowContext(
                workflow_entity=entity,
                run_id="run-1",
                worker=Worker(),
                activation_client=ActivationClient(self.activations),
                trace_metadata=metadata,
            )
        )

    def crashed(self, ctx):
        """The next worker gets the same dispatch again."""

    def suspended(self, pause):
        self.paused.append(pause.timer_key)
        self.dispatch = {
            **deserialize(pause.continuation),
            "timer_key": pause.timer_key,
            "activation_id": pause.activation_id,
        }


class DurableRunByValue(DurableRun):
    by_reference = False


@pytest.fixture
def clock(monkeypatch):
    clock = Clock(monkeypatch)

    class Asyncio:
        """The module as the workflow sees it, with this test's clock."""

        sleep = staticmethod(clock.sleep)

        def __getattr__(self, name):
            return getattr(asyncio, name)

    monkeypatch.setattr(sys.modules[WorkflowContext.__module__], "asyncio", Asyncio())
    return clock


NAME_KEYED = [ServerlessRun, OlderRuntimeRun]
ALL = [*NAME_KEYED, DurableRun, DurableRunByValue]


async def two_of_each(run, ctx):
    results = []
    for number in range(2):
        results.append(await run.step(ctx, "charge", f"charge-{number}"))
        run.point()
        await ctx.sleep(HOUR, name="wait")
        run.point()
    return results


@pytest.mark.parametrize("surface", ALL)
@pytest.mark.parametrize("crash_after", [None, 1, 2, 3, 4])
async def test_two_calls_of_one_name_are_two(clock, surface, crash_after):
    started = clock.now
    run = surface(clock, two_of_each, crash_after)
    assert await run.finish() == ["charge-0", "charge-1"]
    assert run.ran == ["charge-0", "charge-1"]
    if surface in NAME_KEYED:
        assert clock.now - started == pytest.approx(2 * HOUR, abs=1)
    if surface is not OlderRuntimeRun:
        assert len(run.paused) == len(set(run.paused)) == 2


@pytest.mark.parametrize("surface", [DurableRun, DurableRunByValue])
async def test_a_cancelled_pause_leaves_the_others_of_its_name(clock, surface):
    """The first pause waits for the runtime's decision when the second, which
    waits to hear it, is cancelled."""

    async def body(run, ctx):
        decided = asyncio.Event()
        begin = run.activations.begin

        async def slow_begin(request):
            await decided.wait()
            return await begin(request)

        run.activations.begin = slow_begin
        first = asyncio.create_task(ctx.sleep(HOUR, name="wait"))
        second = asyncio.create_task(ctx.sleep(HOUR, name="wait"))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second
        decided.set()
        run.activations.begin = begin
        await first
        run.point()
        await ctx.sleep(HOUR, name="wait")
        return "done"

    run = surface(clock, body)
    assert await run.finish() == "done"
    assert len(set(run.paused)) == 2


@pytest.mark.parametrize("surface", ALL)
async def test_unnamed_pauses_of_one_length_are_two(clock, surface):
    async def body(run, ctx):
        await ctx.sleep(HOUR)
        await ctx.sleep(HOUR)
        return "done"

    run = surface(clock, body)
    assert await run.finish() == "done"
    assert len(set(run.paused)) == 2 or clock.slept == [HOUR, HOUR]


async def begun_before(run, ctx):
    """The version before answered the second "charge" and the second "wait"
    from the first ones."""
    first = await run.step(ctx, "charge", "first")
    await ctx.sleep(HOUR, name="wait")
    second = await run.step(ctx, "charge", "second")
    await ctx.sleep(HOUR, name="wait")
    shipped = await run.step(ctx, "ship", "ship")
    await ctx.sleep(HOUR, name="wait-more")
    again = await run.step(ctx, "ship", "ship-again")
    return [first, second, shipped, again]


def saved_before(surface, steps, pauses):
    """What the version before saved. Its pauses are how long ago they began."""
    now = 1_800_000_000
    if surface is ServerlessRun:
        return {
            **{f"step:{k}": v for k, v in steps.items()},
            **{f"step:{k}": (now - ago) * 1000 for k, ago in pauses.items()},
        }
    return {
        **steps,
        **{f"sleep:{k}": {"start_time": now - ago, "duration": HOUR} for k, ago in pauses.items()},
    }


@pytest.mark.parametrize("surface", NAME_KEYED)
@pytest.mark.parametrize(
    "steps, pauses, ran, output, waited",
    [
        # "ship" was not reached, so its second call is a step of its own.
        (
            {"charge": "old"},
            {"wait": 2 * HOUR},
            ["ship", "ship-again"],
            ["old", "old", "ship", "ship-again"],
            HOUR,
        ),
        (
            {"charge": "old", "ship": "shipped"},
            {"wait": 2 * HOUR, "wait-more": 0},
            [],
            ["old", "old", "shipped", "shipped"],
            HOUR,
        ),
        # The open pause keeps its deadline: half of it is left.
        (
            {"charge": "old"},
            {"wait": HOUR / 2},
            ["ship", "ship-again"],
            ["old", "old", "ship", "ship-again"],
            1.5 * HOUR,
        ),
    ],
    ids=["before the second call", "after the second call", "in an open pause"],
)
@pytest.mark.parametrize("crash_after", [None, 1])
async def test_a_run_in_progress_keeps_its_old_answers(
    clock, surface, steps, pauses, ran, output, waited, crash_after
):
    async def body(run, ctx):
        result = await begun_before(run, ctx)
        run.point()
        return result

    started = clock.now
    run = surface(clock, body, crash_after, saved=saved_before(surface, steps, pauses))
    assert await run.finish() == output
    assert run.ran == ran
    assert clock.now - started == pytest.approx(waited, abs=1)


@pytest.mark.parametrize("surface", [DurableRun, DurableRunByValue])
@pytest.mark.parametrize("how", ["saved", "resumed", "replayed"])
async def test_a_durable_run_in_progress_keeps_its_old_pause(clock, surface, how, caplog):
    async def body(run, ctx):
        await ctx.sleep(HOUR, name="wait")
        await ctx.sleep(HOUR, name="wait")
        await ctx.sleep(HOUR, name="more")
        await ctx.sleep(HOUR, name="more")
        return "done"

    run = surface(clock, body)
    ident = activation_id("project-1", "run-1", "", ActivationKind.TIMER, "sleep:wait")
    if how == "saved":
        run.dispatch = {"completed_steps": {"sleep:wait": None}}
    elif how == "resumed":
        run.dispatch = {"timer_key": "sleep:wait", "activation_id": ident}
    else:
        run.activations.done[ident] = b""
    with caplog.at_level(logging.WARNING, "agnt5._step_identity"):
        assert await run.finish() == "done"
    # "wait" was already saved; "more" was not reached, so it gets both pauses.
    assert run.paused == ["sleep:more", "sleep#1:more"]
    assert len([r for r in caplog.records if "sleep:wait" in r.getMessage()]) == 1


async def test_a_pause_held_by_its_worker_is_known_as_new(clock):
    """The worker finishes a pause itself while a step is running. A replay
    must still tell the pause from one an earlier version finished."""
    release = asyncio.Event()

    async def body(run, ctx):
        async def slow():
            await release.wait()
            return "slow"

        async def pauses():
            await ctx.sleep(0.01, name="wait")
            release.set()

        await asyncio.gather(ctx.step("slow", slow), pauses())
        run.point()
        await ctx.sleep(HOUR, name="wait")
        return "done"

    run = DurableRun(clock, body, crash_after=1)
    complete = run.activations.complete

    async def written_again(**request):
        # The same JSON, spelled another way.
        output = json.dumps(json.loads(request["output"]), indent=1).encode()
        return await complete(**{**request, "output": output})

    run.activations.complete = written_again
    assert await run.finish() == "done"
    assert run.paused == ["sleep#1:wait"]


async def test_two_pauses_of_one_name_started_together_are_two(clock):
    async def body(run, ctx):
        await asyncio.gather(ctx.sleep(0.01, name="wait"), ctx.sleep(0.01, name="wait"))
        return "done"

    run = DurableRun(clock, body)
    ctx = run.start()
    with pytest.raises(DurableSleepSuspension):
        await body(run, ctx)
    await asyncio.sleep(0.05)
    assert set(run.activations.begun.values()) == {"sleep:wait", "sleep#1:wait"}


@pytest.mark.parametrize("surface", NAME_KEYED)
async def test_the_version_before_finds_finished_steps(clock, surface):
    """It knows a step by its bare name, whichever call the result is of."""

    async def body(run, ctx):
        async def declined():
            raise ValueError("declined")

        with pytest.raises(ValueError):
            await ctx.step("charge", declined)
        await run.step(ctx, "charge", "charged")
        run.point()

    run = surface(clock, body, crash_after=1)
    ctx = run.start()
    with pytest.raises(Crash):
        await body(run, ctx)
    run.crashed(ctx)
    saved = run.saved
    if surface is OlderRuntimeRun:
        saved = {f"step:{e['step_name']}": e["result"] for e in saved}
    assert saved["step:charge"] == "charged"


@pytest.mark.parametrize("surface", NAME_KEYED)
async def test_a_failed_call_is_not_the_next_one(clock, surface):
    """A step in the workflow's own retry loop doesn't run again once it
    succeeded, nor give its result to a later call."""
    attempts = []

    async def charge():
        attempts.append(len(attempts))
        if len(attempts) == 1:
            raise ValueError("declined")
        return f"charge-{len(attempts)}"

    async def body(run, ctx):
        charged = None
        while charged is None:
            try:
                charged = await ctx.step("charge", charge)
            except Exception as error:
                assert str(error) == "declined"
        run.point()
        return [charged, await run.step(ctx, "charge", "second order")]

    run = surface(clock, body, crash_after=1)
    assert await run.finish() == ["charge-2", "second order"]
    assert len(attempts) == 2


@pytest.mark.parametrize("surface", NAME_KEYED)
async def test_a_failed_step_is_tried_again(clock, surface):
    attempts = []

    async def charge():
        attempts.append(1)
        if len(attempts) == 1:
            raise ValueError("declined")
        return "charged"

    async def body(run, ctx):
        try:
            result = await ctx.step("charge", charge)
        except ValueError:
            result = "declined"
        run.point()
        return result

    assert await surface(clock, body, crash_after=1).finish() == "charged"


@pytest.mark.parametrize("surface", NAME_KEYED)
@pytest.mark.parametrize("failures", [1, 10])
@pytest.mark.parametrize("names", [["charge"], ["charge", "charge"], ["nes/ted", "charge"]])
async def test_a_retry_stopped_inside_its_step_goes_on(clock, surface, failures, names):  # noqa: F811
    """A retry that hasn't finished can have saved steps inside it. The run goes
    on with that retry, and doesn't go back to the call that failed."""
    bodies = []

    async def body(run, ctx):
        for attempt in range(failures + 1):

            async def order(attempt=attempt):
                bodies.append(attempt)
                if len(bodies) <= failures:
                    raise ValueError("busy")
                for number, name in enumerate(names):
                    await run.step(ctx, name, f"{name} {number}")
                run.point()
                return attempt

            try:
                return await ctx.step("ord#er", order)
            except ValueError:
                pass

    run = surface(clock, body, crash_after=1)
    assert await run.finish() == failures
    assert run.ran == [f"{name} {number}" for number, name in enumerate(names)]
    # The failures, the stopped try, and the same try again.
    assert bodies == [*range(failures + 1), failures]


async def test_a_retry_stopped_after_reading_the_time_goes_on(clock):
    tries = []

    async def body(run, ctx):
        for attempt in range(2):

            async def order(attempt=attempt):
                tries.append(attempt)
                if len(tries) == 1:
                    raise ValueError("busy")
                await ctx.now()
                run.point()
                return attempt

            try:
                return await ctx.step("order", order)
            except ValueError:
                pass

    assert await ServerlessRun(clock, body, crash_after=1).finish() == 1
    assert tries == [0, 1, 1]


@pytest.mark.parametrize("surface", NAME_KEYED)
async def test_a_finished_step_named_like_a_key_does_not_run_again(clock, surface):
    """An earlier version saved these names as they are. They stay finished, also
    once this version has saved steps of the names inside them."""
    names = ["step#1:charge", "step@charge", "fail#0:charge"]

    async def body(run, ctx):
        old = [await run.step(ctx, name, "again") for name in names]
        run.point()
        new = [await run.step(ctx, "charge", number) for number in range(3)]
        run.point()
        return old, new

    saved = saved_before(surface, {name: f"old {name}" for name in names}, {})
    run = surface(clock, body, crash_after=2, saved=saved)
    assert await run.finish() == ([f"old {name}" for name in names], [0, 1, 2])
    assert run.ran == [0, 1, 2]


@pytest.mark.parametrize("surface", [DurableRun, DurableRunByValue])
async def test_a_step_can_have_the_name_of_a_pause(clock, surface):
    async def body(run, ctx):
        first = await run.step(ctx, "sleep:wait", "step")
        run.point()
        await ctx.sleep(HOUR, name="wait")
        await ctx.sleep(HOUR, name="wait")
        return first

    run = surface(clock, body, crash_after=1)
    assert await run.finish() == "step"
    assert run.ran == ["step"] and len(run.paused) == 2


class CountedDict(dict):
    """Counts how often one of its entries is looked at."""

    looks = 0

    def _count(self, entries):
        for entry in entries:
            self.looks += 1
            yield entry

    def __iter__(self):
        return self._count(super().__iter__())

    def items(self):
        return self._count(super().items())

    def __getitem__(self, key):
        self.looks += 1
        return super().__getitem__(key)

    def __contains__(self, key):
        self.looks += 1
        return super().__contains__(key)

    def get(self, key, default=None):
        self.looks += 1
        return super().get(key, default)


def test_replaying_many_failures_stays_cheap():
    """The work grows with the number of failures, not with its square or cube."""

    def looks(failures):
        saved = CountedDict(
            {
                f"__agnt5__/fail#{number}:order": {"message": "busy", "type": "ValueError"}
                for number in range(failures)
            }
        )
        saved[f"__agnt5__/step#{failures}:order"] = "ordered"
        steps = SavedSteps(lambda: saved, saved.__setitem__)
        for _ in range(failures):
            with pytest.raises(ValueError, match="busy"):
                steps.result(steps.next("order"))
        assert steps.result(steps.next("order")) == (True, "ordered")
        return saved.looks

    assert looks(200) < 2.5 * looks(100)


def test_steps_inside_a_call_count_for_that_call():
    """They say how far "order" got, and nothing about other names, also when a
    name looks like a position."""
    failed = {"message": "busy", "type": "ValueError"}
    saved = {
        **{f"__agnt5__/fail#{number}:order": failed for number in (9, 10)},
        "__agnt5__/fail#0:refund": failed,
        "charge": 1,
        "__agnt5__/step@charge": "order#10/0",
        "__agnt5__/step#order#10/1:charge": 1,
        "refund#3/0:x": 1,
        "__agnt5__/step@refund#3/0:x": 0,
    }
    steps = SavedSteps(lambda: saved, saved.__setitem__)
    with pytest.raises(ValueError, match="busy"):
        steps.result(StepCall("order", 9))
    assert steps.result(StepCall("order", 10)) == (False, None)
    assert steps.result(StepCall("refund", 0)) == (False, None)


@pytest.mark.parametrize("surface", NAME_KEYED)
async def test_a_reused_old_answer_is_logged_once_per_run(clock, surface, caplog):
    async def body(run, ctx):
        for _ in range(3):
            await run.step(ctx, "charge", "again")
        run.point()
        return "done"

    run = surface(clock, body, crash_after=1, saved=saved_before(surface, {"charge": "secret"}, {}))
    with caplog.at_level(logging.WARNING, "agnt5._step_identity"):
        assert await run.finish() == "done"
    assert run.ran == []
    warned = [r.getMessage() for r in caplog.records if r.name == "agnt5._step_identity"]
    assert len(warned) == 1 and "charge" in warned[0]
    assert "secret" not in caplog.text


@pytest.mark.parametrize("surface", [OlderRuntimeRun, DurableRun])
async def test_an_explicit_key_names_the_step(clock, surface):
    async def body(run, ctx):
        results = [
            await run.step(ctx, "charge", "a", key="order-a"),
            await run.step(ctx, "charge", "b", key="order-b"),
            await run.step(ctx, "charge", "again", key="order-a"),
        ]
        run.point()
        return results

    run = surface(clock, body, crash_after=1)
    assert await run.finish() == ["a", "b", "a"]
    assert run.ran == ["a", "b"]


async def test_a_step_named_like_an_explicit_key_is_its_own(clock):
    @function(name="step_identity_ship")
    async def ship(ctx, order: str) -> str:
        return f"shipped {order}"

    async def body(run, ctx):
        results = [
            await run.step(ctx, "charge", "keyed", key="order-a"),
            await run.step(ctx, "step:charge:order-a", "named"),
            await run.step(ctx, "charge:order-a", "short"),
            await ctx.step(ship, "a", key="order-a"),
            await run.step(ctx, "step:step_identity_ship:order-a", "named ship"),
            await run.step(ctx, "a:b", "one", key="c"),
            await run.step(ctx, "a", "other", key="b:c"),
        ]
        run.point()
        return results

    run = OlderRuntimeRun(clock, body, crash_after=1)
    expected = ["keyed", "named", "short", "shipped a", "named ship", "one", "other"]
    assert await run.finish() == expected
    assert run.ran == ["keyed", "named", "short", "named ship", "one", "other"]


@pytest.mark.parametrize("crash_after", [None, 1, 2])
async def test_a_retried_step_with_a_key_keeps_its_finished_inner_step(clock, crash_after):
    async def body(run, ctx):
        async def order():
            charged = await run.step(ctx, "charge", "charged")
            run.point()
            if run.points < 2:
                raise ValueError("busy")
            return [charged, await run.step(ctx, "ship", "shipped")]

        while True:
            try:
                return await ctx.step("order", order, key="order-42")
            except ValueError:
                pass

    run = OlderRuntimeRun(clock, body, crash_after)
    assert await run.finish() == ["charged", "shipped"]
    assert run.ran == ["charged", "shipped"]


async def test_a_run_saved_without_its_explicit_keys_keeps_its_old_answers(clock):
    async def body(run, ctx):
        return [
            await run.step(ctx, "charge", "a", key="order-a"),
            await run.step(ctx, "charge", "b", key="order-b"),
        ]

    run = OlderRuntimeRun(clock, body, saved={"charge": "old"})
    assert await run.finish() == ["old", "old"]
    assert run.ran == []


async def test_an_explicit_key_finds_a_function_step(clock):
    calls = []

    @function(name="step_identity_charge")
    async def charge(ctx, order: str) -> str:
        calls.append(order)
        return order

    async def body(run, ctx):
        first = await ctx.step(charge, "a", key="order-a")
        run.point()
        return first

    assert await OlderRuntimeRun(clock, body, crash_after=1).finish() == "a"
    assert calls == ["a"]
    old = OlderRuntimeRun(clock, body, saved={"step_identity_charge_0": "old"})
    assert await old.finish() == "old"
    assert calls == ["a"]


@pytest.mark.parametrize("surface", NAME_KEYED)
async def test_time_read_inside_each_step_stays_its_own(clock, surface):
    async def body(run, ctx):
        async def stamp():
            return (await ctx.now()).isoformat()

        first = await ctx.step("stamp", stamp)
        run.point()
        return [first, await ctx.step("stamp", stamp), (await ctx.now()).isoformat()]

    result = await surface(clock, body, crash_after=1).finish()
    assert len(result) == 3


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("name", ["order", "order:42", "a/b", "50%"])
async def test_a_time_read_before_the_upgrade_is_read_again(clock, name, nested):
    """The step it was read in hadn't finished. Its scope was the step's bare name."""
    reads = []

    async def body(run, ctx):
        async def stamp():
            reads.append([(await ctx.now()).timestamp(), (await ctx.now()).timestamp()])
            run.point()

        async def around():
            await ctx.step(name, stamp)

        await ctx.step("around", around) if nested else await ctx.step(name, stamp)

    saved = {f"step:{name}/now:clock:0": str(1_700_000_000 * 10**9)}
    run = ServerlessRun(clock, body, crash_after=1, saved=saved)
    await run.finish()
    assert reads[0][0] == 1_700_000_000
    # Read by this version, and kept the same way.
    assert reads[1] == reads[0] and reads[0][1] != reads[0][0]


async def test_a_time_read_in_a_step_is_not_a_nested_steps(clock):
    async def body(run, ctx):
        async def stamp():
            reads.append((await ctx.now()).timestamp())

        async def around():
            await ctx.step("stamp", stamp)

        await ctx.step("stamp", stamp)
        run.point()
        await ctx.step("around", around)

    reads = []
    run = ServerlessRun(clock, body, crash_after=1)
    first = run.start()
    with pytest.raises(Crash):
        await body(run, first)
    run.crashed(first)
    run.saved["step:stamp/now:clock:0"] = str(1_700_000_000 * 10**9)
    await run.finish()
    assert reads[1] > 1_700_000_000


@pytest.mark.parametrize("surface", NAME_KEYED)
@pytest.mark.parametrize("crash_after", [None, 1, 2, 3])
async def test_a_step_inside_a_finished_step_is_not_the_next_one(clock, surface, crash_after):
    """A replay skips the finished step's body, so it doesn't count what ran inside."""

    async def body(run, ctx):
        async def order():
            inside = await run.step(ctx, "charge", "inside")
            run.point()
            return inside

        first = await ctx.step("order", order)
        run.point()
        second = await run.step(ctx, "charge", "outside")
        run.point()
        await ctx.sleep(HOUR, name="wait")
        return [first, second]

    run = surface(clock, body, crash_after)
    assert await run.finish() == ["inside", "outside"]
    assert run.ran == ["inside", "outside"]


@pytest.mark.parametrize("surface", NAME_KEYED)
async def test_names_that_look_like_keys_stay_apart(clock, surface):
    """Names go into the saved keys, so the characters that join a key's parts
    must not let one call pass for another."""

    async def body(run, ctx):
        async def inner(outer, name, result):
            await ctx.step(outer, lambda: run.step(ctx, name, result))
            run.point()

        await run.step(ctx, "charge", "root")
        await run.step(ctx, "c", "c")
        await inner("x", "charge", "in x")
        await inner("x", "charge", "in second x")
        await inner("x#1", "charge", "in x#1")
        await run.step(ctx, "b/0:c", "b/0:c")
        await inner("a", "b/0:c", "in a")
        await inner("a/0:b", "c", "in a/0:b")
        # A name like the key of a second "charge".
        await run.step(ctx, "__agnt5__/step#1:charge", "looks like a key")
        await run.step(ctx, "charge", "second")
        run.point()
        for name in ("wait", "wait", "wait#1"):
            await ctx.sleep(HOUR, name=name)

    every_step = [
        "root", "c", "in x", "in second x", "in x#1", "b/0:c", "in a", "in a/0:b",
        "looks like a key", "second",
    ]  # fmt: skip
    for crash_after in (None, 1, 2, 3, 4, 5, 6):
        run = surface(clock, body, crash_after)
        await run.finish()
        assert run.ran == every_step
        assert len(set(run.paused)) == len(run.paused)
