"""``ctx.now()``: the run's time, recorded so a retry or a replay reads it again."""

import asyncio
import base64
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from agnt5 import StepContext, function, step, tool, workflow
from agnt5._run_clock import RunClock, instant
from agnt5._serialization import serialize
from agnt5.activation import (
    ActivationClient,
    ActivationCompletionReceipt,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationFailureReceipt,
    ActivationWriteOutcome,
    ActivationWriteResult,
    activation_id,
)
from agnt5.agent import AgentContext
from agnt5.context import Context, _current_context, set_current_context
from agnt5.exceptions import ActivationError, ActivationErrorCode
from agnt5.function import FunctionContext
from agnt5.progress import begin_execution, end_execution_scope
from agnt5.scorer import ScorerContext
from agnt5.serverless import WorkerlessContext, _WorkerlessAgentContext, _WorkerlessFunctionContext
from agnt5.worker._executors import ExecutorMixin
from agnt5.workflow import WorkflowContext, WorkflowEntity

SECOND = 1_000_000_000
HOUR = 3600 * SECOND
# 2027-01-15T08:00:00.123Z and some nanoseconds that must be cut off.
RUN_TIME_NS = 1_800_000_000_123_456_789
RUN_TIME = datetime(2027, 1, 15, 8, 0, 0, 123000, tzinfo=timezone.utc)


class Clocks:
    """The machine's two clocks, moved by hand."""

    def __init__(self, monkeypatch):
        self.wall = 1_700_000_000 * SECOND
        self.steady = 50 * SECOND
        monkeypatch.setattr("agnt5._run_clock.time.time_ns", lambda: self.wall)
        monkeypatch.setattr("agnt5._run_clock.time.monotonic_ns", lambda: self.steady)

    def advance(self, ns):
        self.wall += ns
        self.steady += ns


@pytest.fixture
def clocks(monkeypatch):
    return Clocks(monkeypatch)


def identify(request):
    return activation_id(
        request.project_id,
        request.run_id,
        request.parent_activation_id,
        request.kind,
        request.stable_key,
    )


class JournalTransport:
    """A runtime whose recorded results outlive the contexts that wrote them."""

    def __init__(self):
        self.begun = []
        self.committed = {}
        self.attempts = {}
        self.error = None

    async def begin(self, request):
        if self.error:
            raise self.error
        self.begun.append(request)
        identity = identify(request)
        replay = identity in self.committed
        if not replay:
            self.attempts[identity] = self.attempts.get(identity, 0) + 1
        return ActivationDecision(
            kind=ActivationDecisionKind.REPLAY if replay else ActivationDecisionKind.EXECUTE,
            activation_id=identity,
            attempt=self.attempts.get(identity, 1),
            accepted_journal_offset=1,
            fence_token=b"" if replay else b"fence",
            replay_output=self.committed.get(identity),
        )

    async def complete(self, **request):
        self.committed[request["activation_id"]] = request["output"]
        return ActivationCompletionReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=2,
        )

    async def fail(self, **request):
        return ActivationFailureReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=2,
            status="RETRY_READY" if request["retryable"] else "FAILED",
        )


class Worker:
    async def emit_event_async(self, **event):
        pass

    def queue_event(self, **event):
        pass


def run_context(transport, run_time_ns=None, **changes):
    """A fresh dispatch of the same run, as a retry or a resume makes."""
    metadata = {
        "project_id": "project-1",
        "worker_session_id": "worker-session",
        "lease_id": "lease-1",
        "durable_activation_v1": "true",
        "activation_artifact_sha256": base64.b64encode(b"a" * 32).decode(),
        "activation_definition_version": "v1",
        "component_name": "workflow",
        **changes,
    }
    if run_time_ns is not None:
        metadata["run_time_ns"] = str(run_time_ns)
    return WorkflowContext(
        workflow_entity=WorkflowEntity(run_id="run-1", component_name="workflow"),
        run_id="run-1",
        worker=Worker(),
        activation_client=ActivationClient(transport),
        trace_metadata=metadata,
    )


def keys(transport):
    return [request.stable_key for request in transport.begun]


@pytest.mark.asyncio
async def test_reads_are_utc_to_the_millisecond_and_recorded_by_position(clocks):
    transport = JournalTransport()
    ctx = run_context(transport, RUN_TIME_NS)
    first = await ctx.now()
    clocks.advance(1500 * 1_000_000)
    second = await ctx.now()

    assert first == RUN_TIME
    assert first.tzinfo is timezone.utc
    assert second - first == timedelta(milliseconds=1500)
    assert keys(transport) == ["now:clock:0", "now:clock:1"]
    # Text, because nanoseconds don't fit every language's number.
    assert list(transport.committed.values()) == [
        b'"1800000000123000000"',
        b'"1800000001623000000"',
    ]


@pytest.mark.asyncio
async def test_a_retry_reads_the_recorded_times_again(clocks):
    transport = JournalTransport()
    ctx = run_context(transport, RUN_TIME_NS)
    first = [await ctx.now(), await ctx.now()]

    clocks.advance(HOUR)
    retry = run_context(transport, RUN_TIME_NS + HOUR)
    assert [await retry.now(), await retry.now()] == first
    # A third read is new, and takes the retry's own time.
    assert await retry.now() == RUN_TIME + timedelta(hours=1)


@pytest.mark.asyncio
async def test_a_replayed_value_later_than_the_clock_holds_the_next_read(clocks):
    transport = JournalTransport()
    recorded = await run_context(transport, RUN_TIME_NS).now()

    resumed = run_context(transport, RUN_TIME_NS - HOUR)
    assert await resumed.now() == recorded
    assert await resumed.now() == recorded
    assert keys(transport)[-1] == "now:clock:1"


@pytest.mark.asyncio
async def test_a_machine_clock_set_back_never_moves_the_run_back(clocks):
    ctx = run_context(JournalTransport())
    first = await ctx.now()
    clocks.wall -= HOUR
    assert await ctx.now() == first


@pytest.mark.asyncio
async def test_a_wrong_machine_clock_does_not_matter_when_the_runtime_sends_the_time(clocks):
    clocks.wall += HOUR
    ctx = run_context(JournalTransport(), RUN_TIME_NS)
    clocks.wall -= 3 * HOUR
    assert await ctx.now() == RUN_TIME


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value", [None, "", "soon", "-5", "1.5", " 1800000000000000000", "1_8", "٣", "9" * 30]
)
async def test_without_a_usable_run_time_it_is_the_machines_clock(clocks, value):
    ctx = run_context(JournalTransport(), value)
    clocks.wall += 2 * SECOND
    assert await ctx.now() == instant(clocks.wall)


@pytest.mark.asyncio
async def test_time_counts_from_when_the_assignment_arrived(clocks):
    _execution, token = begin_execution()
    try:
        # Reading a large input takes a while before the handler's context exists.
        clocks.advance(3 * SECOND)
        ctx = run_context(JournalTransport(), RUN_TIME_NS)
        assert await ctx.now() == RUN_TIME + timedelta(seconds=3)
    finally:
        end_execution_scope(token)


@pytest.mark.asyncio
async def test_reading_the_time_does_not_renumber_the_workflows_steps(clocks):
    async def work():
        return 1

    transport = JournalTransport()
    ctx = run_context(transport)
    await ctx.now()
    await ctx.step("work", work)
    plain = JournalTransport()
    await run_context(plain).step("work", work)
    assert keys(transport)[1:] == keys(plain)


@pytest.mark.asyncio
@pytest.mark.parametrize("captured", [True, False])
async def test_inside_a_step_reads_count_under_that_step(clocks, captured):
    transport = JournalTransport()
    fail = True

    async def body(ctx):
        value = await ctx.now()
        if fail:
            raise RuntimeError("stop here")
        return value.isoformat()

    async def run():
        # As the worker does for each dispatch.
        _execution, token = begin_execution()
        try:
            return await handler(run_context(transport, RUN_TIME_NS))
        finally:
            end_execution_scope(token)

    async def handler(ctx):
        outer = await ctx.now()

        @step
        async def inner(step_ctx: StepContext):
            return await body(ctx if captured else step_ctx)

        clocks.advance(SECOND)
        inside = await ctx.step(inner, key="inner")
        return outer, inside, await ctx.now()

    with pytest.raises(RuntimeError):
        await run()
    fail = False
    clocks.advance(HOUR)
    outer, inside, after = await run()
    # The step runs again on the retry and reads what its first attempt read.
    assert inside == (RUN_TIME + timedelta(seconds=1)).isoformat()
    # A replayed step skips its body, which must not shift the reads after it.
    assert await run() == (outer, inside, after)


@pytest.mark.asyncio
async def test_a_step_retried_in_place_reads_its_first_time(clocks):
    seen = []

    @step(retries={"max_attempts": 2, "initial_interval_ms": 1})
    async def flaky(ctx: StepContext):
        seen.append(await ctx.now())
        clocks.advance(SECOND)
        if len(seen) == 1:
            raise RuntimeError("again")

    await run_context(JournalTransport(), RUN_TIME_NS).step(flaky)
    assert seen == [RUN_TIME, RUN_TIME]


@pytest.mark.asyncio
async def test_a_plain_callable_step_keeps_its_own_count(clocks):
    transport = JournalTransport()

    async def run():
        ctx = run_context(transport, RUN_TIME_NS)

        async def body():
            return (await ctx.now()).isoformat()

        inside = await ctx.step("read", body)
        clocks.advance(SECOND)
        return inside, await ctx.now()

    first = await run()
    assert first[1] == RUN_TIME + timedelta(seconds=1)
    assert await run() == first


@pytest.mark.asyncio
async def test_functions_tools_and_agents_record_under_one_count(clocks):
    transport = JournalTransport()

    async def run():
        ctx = run_context(transport, RUN_TIME_NS)
        shared = {
            "run_id": ctx.run_id,
            "trace_metadata": ctx._trace_metadata,
        }
        token = set_current_context(ctx)
        try:
            function_ctx = FunctionContext(
                correlation_id="c",
                parent_correlation_id="p",
                activation_client=ctx._activation_client,
                **shared,
            )
            agent_ctx = AgentContext(agent_name="a", parent_context=ctx, **shared)
        finally:
            _current_context.reset(token)

        @tool
        async def clock(ctx: Context) -> str:
            """Read the time."""
            return (await ctx.now()).isoformat()

        values = [await ctx.now()]
        clocks.advance(SECOND)
        values.append(await function_ctx.now())
        clocks.advance(SECOND)
        values.append(await agent_ctx.now())
        clocks.advance(SECOND)
        values.append(datetime.fromisoformat(await clock.invoke(agent_ctx)))
        return values

    first = await run()
    assert first == [RUN_TIME + timedelta(seconds=n) for n in range(4)]
    assert keys(transport)[:3] == [f"now:clock:{n}" for n in range(3)]
    assert keys(transport)[4] == "now:clock:0"
    assert await run() == first


@pytest.mark.asyncio
async def test_a_time_that_cannot_be_recorded_is_an_activation_error(clocks):
    transport = JournalTransport()
    transport.error = ActivationError(ActivationErrorCode.STALE_AUTHORITY, "lease lost")
    with pytest.raises(ActivationError):
        await run_context(transport).now()

    ctx = run_context(JournalTransport())
    ctx._activation_client = None
    with pytest.raises(ActivationError) as caught:
        await ctx.now()
    assert caught.value.code is ActivationErrorCode.DURABILITY_UNAVAILABLE


class WritingTransport(JournalTransport):
    """A runtime that records a step from one write after it runs."""

    def __init__(self):
        super().__init__()
        self.writes = []

    async def write(self, write):
        self.writes.append(write.request.stable_key)
        identity = identify(write.request)
        self.committed[identity] = write.completed.output
        return ActivationWriteResult(
            outcome=ActivationWriteOutcome.WRITTEN, activation_id=identity, attempt=1
        )


@pytest.mark.asyncio
async def test_one_write_records_a_read_when_the_run_takes_step_writes(clocks):
    transport = WritingTransport()
    ctx = run_context(
        transport, RUN_TIME_NS, activation_writes_v1="true", activations_recorded="none"
    )
    first = [await ctx.now(), await ctx.now()]
    assert transport.writes == ["now:clock:0", "now:clock:1"]
    assert transport.begun == []

    clocks.advance(HOUR)
    retry = run_context(transport, RUN_TIME_NS)
    assert [await retry.now(), await retry.now()] == first


@pytest.mark.asyncio
async def test_a_workflow_without_durable_activations_records_through_its_steps(clocks):
    entity = WorkflowEntity(run_id="run-legacy", component_name="workflow")

    async def run():
        ctx = WorkflowContext(workflow_entity=entity, run_id="run-legacy", worker=Worker())

        async def body():
            return (await ctx.now()).isoformat()

        inside = await ctx.step("read", body)
        clocks.advance(SECOND)
        after = await ctx.now()
        clocks.advance(SECOND)
        assert ctx._step_counter == 1
        return inside, after, await ctx.now()

    first = await run()
    assert len({datetime.fromisoformat(first[0]), *first[1:]}) == 3
    assert await run() == first


@pytest.mark.asyncio
async def test_a_step_still_passes_a_step_key_argument_to_its_handler():
    entity = WorkflowEntity(run_id="run-args", component_name="workflow")
    ctx = WorkflowContext(workflow_entity=entity, run_id="run-args", worker=Worker())

    async def save(step_key="unset"):
        return step_key

    assert await ctx.step("save", save, step_key="abc") == "abc"


@pytest.mark.asyncio
async def test_without_a_worker_it_is_the_machines_time_and_nothing_is_recorded(clocks):
    entity = WorkflowEntity(run_id="local", component_name="workflow")
    contexts = [
        WorkflowContext(workflow_entity=entity, run_id="local"),
        FunctionContext(run_id="local-f", correlation_id="c", parent_correlation_id="p"),
        AgentContext(run_id="local-a", agent_name="a"),
        ScorerContext(run_id="local-s", correlation_id="c", parent_correlation_id="p"),
    ]
    for ctx in contexts:
        assert await ctx.now() == instant(clocks.wall)
        clocks.advance(SECOND)
        assert await ctx.now() == instant(clocks.wall)
    assert entity._completed_steps == {}


def workerless(checkpoints=None, metadata=None):
    return WorkerlessContext(
        invocation_id="i",
        run_id="run-w",
        attempt=0,
        component_name="w",
        checkpoints=checkpoints,
        metadata=metadata,
    )


@pytest.mark.asyncio
async def test_serverless_resumes_with_the_recorded_times(clocks):
    metadata = {"run_time_ns": str(RUN_TIME_NS)}

    async def run(ctx):
        async def body():
            return (await ctx.now()).isoformat()

        first = await ctx.now()
        clocks.advance(SECOND)
        inside = await ctx.step("read", body)
        clocks.advance(SECOND)
        return first, inside, await ctx.now()

    ctx = workerless(metadata=metadata)
    values = await run(ctx)
    assert values[0] == RUN_TIME
    assert values[2] == RUN_TIME + timedelta(seconds=2)

    clocks.advance(HOUR)
    resumed = workerless(ctx.checkpoint_snapshot(), metadata)
    assert await run(resumed) == values


@pytest.mark.asyncio
async def test_serverless_functions_and_agents_share_the_invocations_reads(clocks):
    parent = workerless(metadata={"run_time_ns": str(RUN_TIME_NS)})
    values = []
    for ctx in (
        parent,
        _WorkerlessFunctionContext(parent),
        _WorkerlessAgentContext(parent, "a", "s"),
    ):
        values.append(await ctx.now())
        clocks.advance(SECOND)
    assert values == [RUN_TIME + timedelta(seconds=n) for n in range(3)]
    assert len(parent.checkpoint_snapshot()) == 3


@pytest.mark.asyncio
async def test_the_real_clock_is_close():
    ctx = run_context(JournalTransport())
    first = await ctx.now()
    await asyncio.sleep(0.01)
    second = await ctx.now()
    assert first < second
    assert abs(second.timestamp() - time.time()) < 5


def test_an_instant_keeps_its_millisecond():
    assert instant(RUN_TIME_NS) == RUN_TIME
    assert RunClock({"run_time_ns": str(RUN_TIME_NS)}).read() % 1_000_000 == 0


@pytest.mark.asyncio
async def test_a_workflow_called_directly_in_a_run_reads_that_runs_time(clocks, monkeypatch):
    transport = JournalTransport()
    metadata = {**run_context(transport)._trace_metadata, "run_time_ns": str(RUN_TIME_NS)}
    read = []

    @function
    async def clock_in_child(ctx: FunctionContext) -> None:
        read.append(await ctx.now())

    @workflow
    async def clock_child(ctx: WorkflowContext) -> None:
        read.append(await ctx.now())
        await ctx.step(clock_in_child)

    @function
    async def clock_parent(ctx: FunctionContext) -> None:
        await clock_child()
        read.append(await ctx.now())

    class Executor(ExecutorMixin):
        _rust_worker = Worker()

        def _activation_client_for_metadata(self, metadata):
            return ActivationClient(transport)

    async def drop(self, events):
        pass

    monkeypatch.setattr(Context, "emit_async", drop)
    monkeypatch.setattr(Context, "emit_batch_async", drop)

    async def run():
        read.clear()
        request = SimpleNamespace(
            invocation_id="run-1",
            input_data=serialize({}),
            runtime_context=None,
            metadata=metadata,
            attempt=0,
            component_name="clock_parent",
        )
        _execution, token = begin_execution()
        try:
            await Executor()._execute_function(
                clock_parent._agnt5_config, request.input_data, request
            )
        finally:
            end_execution_scope(token)
        return list(read)

    first = await run()
    assert first == [RUN_TIME, RUN_TIME, RUN_TIME]
    assert keys(transport) == ["now:clock:0", "now:clock:1", "now:clock:2"]
    clocks.advance(HOUR)
    assert await run() == first


@pytest.mark.asyncio
async def test_a_workflow_called_directly_in_a_serverless_run_reads_that_runs_time(clocks):
    @function
    async def serverless_clock_in_child(ctx: FunctionContext) -> str:
        return (await ctx.now()).isoformat()

    @workflow
    async def serverless_clock_child(ctx: WorkflowContext) -> list:
        return [(await ctx.now()).isoformat(), await ctx.step(serverless_clock_in_child)]

    async def run(ctx):
        token = set_current_context(ctx)
        try:
            return await serverless_clock_child()
        finally:
            _current_context.reset(token)

    ctx = workerless(metadata={"run_time_ns": str(RUN_TIME_NS)})
    first = await run(ctx)
    assert first == [RUN_TIME.isoformat()] * 2
    clocks.advance(HOUR)
    assert await run(workerless(ctx.checkpoint_snapshot(), ctx.metadata)) == first
