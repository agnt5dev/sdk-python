"""ctx.timers: timers set by key on the run's own agent instance."""

from __future__ import annotations

import base64
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from agnt5._core import InstanceTimerError

from agnt5.activation import (
    ActivationClient,
    ActivationCompletionReceipt,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationFailureReceipt,
    activation_id,
)
from agnt5.agent import AgentContext, Timer
from agnt5.agent.instance_tools import current_instance_turn, enter_instance_turn
from agnt5.exceptions import (
    ActivationError,
    ActivationErrorCode,
    AgentEventError,
    AgentInstancesUnavailableError,
    InvalidTimerError,
)

RUN_ID = "61676e35-0100-8000-8000-000000000001"
DUE_AT_NS = 1_767_225_600_000_000_000  # 2026-01-01T00:00:00Z
SET_AT_NS = DUE_AT_NS - 3_600_000_000_000


def native_timer(**overrides):
    fields = {
        "timer_id": "timer-abc",
        "key": "check-ci",
        "state": "pending",
        "due_at_ns": DUE_AT_NS,
        "thread_id": "pr-42",
        "content": b'{"message":"check CI"}',
        "set_at_ns": SET_AT_NS,
        "set_by_run_id": RUN_ID,
        "event_id": None,
        "taken_by_run_id": None,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


class FakeWorker:
    """The native worker's instance-timer calls, answered from a script."""

    def __init__(self, answer=None):
        self.sets = []
        self.answer = answer if answer is not None else native_timer()

    async def set_instance_timer_async(
        self, run_id, metadata, key, delay_ms, content, step_key, thread_id
    ):
        self.sets.append(
            {
                "run_id": run_id,
                "metadata": metadata,
                "key": key,
                "delay_ms": delay_ms,
                "content": json.loads(content),
                "step_key": step_key,
                "thread_id": thread_id,
            }
        )
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer


class ReplayTransport:
    """Keeps each completed step's output and replays it on the next begin."""

    def __init__(self):
        self.outputs = {}
        self.failed = []

    async def begin(self, request):
        aid = activation_id(
            request.project_id,
            request.run_id,
            request.parent_activation_id,
            request.kind,
            request.stable_key,
        )
        if aid in self.outputs:
            return ActivationDecision(
                kind=ActivationDecisionKind.REPLAY,
                activation_id=aid,
                attempt=1,
                accepted_journal_offset=2,
                replay_output=self.outputs[aid],
            )
        return ActivationDecision(
            kind=ActivationDecisionKind.EXECUTE,
            activation_id=aid,
            attempt=1,
            accepted_journal_offset=1,
            fence_token=b"fence",
        )

    async def complete(self, **request):
        self.outputs[request["activation_id"]] = request["output"]
        return ActivationCompletionReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=2,
        )

    async def fail(self, **request):
        self.failed.append(request)
        return ActivationFailureReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=2,
            status="FAILED",
        )


def lease_metadata(durable: bool = False) -> dict:
    metadata = {
        "project_id": "project",
        "dispatch_mode": "pull",
        "worker_session_id": "session-1",
        "lease_id": "lease-7",
        "traceparent": "00-trace-span-01",
    }
    if durable:
        metadata.update(
            {
                "durable_activation_v1": "true",
                "component_name": "support",
                "activation_artifact_sha256": base64.b64encode(b"a" * 32).decode(),
                "activation_definition_version": "v1",
            }
        )
    return metadata


def context(worker, *, durable: bool = False, transport=None) -> AgentContext:
    ctx = AgentContext(
        run_id=RUN_ID,
        agent_name="support",
        worker=worker,
        trace_metadata=lease_metadata(durable),
    )
    if durable:
        ctx._activation_client = ActivationClient(transport or ReplayTransport())
    return ctx


@pytest.fixture
def instance_turn():
    token = enter_instance_turn(RUN_ID, "pr-42")
    yield
    current_instance_turn.reset(token)


async def test_set_returns_the_timer(instance_turn):
    worker = FakeWorker()
    ctx = context(worker)

    timer = await ctx.timers.set(timedelta(hours=1), {"pull_request": 42}, key="check-ci")

    assert timer == Timer(
        key="check-ci",
        timer_id="timer-abc",
        state="pending",
        due_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        thread_id="pr-42",
        content={"message": "check CI"},
        set_at=datetime(2025, 12, 31, 23, tzinfo=timezone.utc),
        set_by_run_id=RUN_ID,
        event_id=None,
        taken_by_run_id=None,
    )
    sent = worker.sets[0]
    assert sent["run_id"] == RUN_ID
    assert sent["key"] == "check-ci"
    assert sent["delay_ms"] == 3_600_000
    assert sent["content"] == {"pull_request": 42}
    assert sent["thread_id"] == "pr-42"
    assert sent["step_key"] == "timer_set:check-ci:0"
    # The run's lease goes with the request; trace context doesn't.
    assert sent["metadata"]["lease_id"] == "lease-7"
    assert sent["metadata"]["worker_session_id"] == "session-1"
    assert "traceparent" not in sent["metadata"]


async def test_string_content_becomes_a_message(instance_turn):
    worker = FakeWorker()

    await context(worker).timers.set(timedelta(minutes=5), "check CI")

    assert worker.sets[0]["content"] == {"message": "check CI"}


async def test_each_unkeyed_set_names_its_own_step(instance_turn):
    worker = FakeWorker()
    ctx = context(worker)

    await ctx.timers.set(timedelta(minutes=5), "check CI")
    await ctx.timers.set(timedelta(minutes=5), "check CI")

    assert [sent["key"] for sent in worker.sets] == [None, None]
    assert [sent["step_key"] for sent in worker.sets] == ["timer_set:auto:0", "timer_set:auto:1"]


async def test_a_negative_delay_or_empty_key_is_refused_before_asking(instance_turn):
    worker = FakeWorker()
    ctx = context(worker)

    with pytest.raises(ValueError, match="negative"):
        await ctx.timers.set(timedelta(seconds=-1), "x")
    with pytest.raises(ValueError, match="empty"):
        await ctx.timers.set(timedelta(minutes=1), "x", key="")
    with pytest.raises(TypeError):
        await ctx.timers.set(60, "x")

    assert worker.sets == []


async def test_a_run_that_isnt_an_instance_run_cannot_set_timers():
    worker = FakeWorker()

    with pytest.raises(AgentInstancesUnavailableError) as raised:
        await context(worker).timers.set(timedelta(minutes=1), "x")

    assert raised.value.reason == "not_an_instance"
    assert raised.value.code == "AGENT_INSTANCES_UNAVAILABLE"
    assert raised.value.retryable is False
    assert worker.sets == []


async def test_a_runtime_without_timer_keys_raises_unsupported_runtime(instance_turn):
    worker = FakeWorker(InstanceTimerError("INSTANCE_TIMERS_NOT_ENABLED", "off"))

    with pytest.raises(AgentInstancesUnavailableError) as raised:
        await context(worker).timers.set(timedelta(minutes=1), "x")

    assert raised.value.reason == "unsupported_runtime"


@pytest.mark.parametrize(
    ("code", "error_type"),
    [
        ("INVALID_ARGUMENT", InvalidTimerError),
        ("STALE_AUTHORITY", ActivationError),
        ("UNAVAILABLE", AgentEventError),
    ],
)
async def test_refusals_raise_typed_errors(instance_turn, code, error_type):
    worker = FakeWorker(InstanceTimerError(code, "refused"))

    with pytest.raises(error_type) as raised:
        await context(worker).timers.set(timedelta(minutes=1), "x", key="k")

    if error_type is ActivationError:
        assert raised.value.code is ActivationErrorCode.STALE_AUTHORITY
    elif error_type is AgentEventError:
        assert raised.value.code == "UNAVAILABLE"
        assert raised.value.retryable is True


async def test_replayed_set_returns_recorded_timer(instance_turn):
    transport = ReplayTransport()
    first_worker = FakeWorker()
    first = await context(first_worker, durable=True, transport=transport).timers.set(
        timedelta(hours=1), "check CI", key="check-ci"
    )

    # A new attempt of the run replays the step: the runtime isn't asked again,
    # and the timer is the one first set, whatever the runtime would say now.
    replay_worker = FakeWorker(native_timer(timer_id="timer-other", state="taken"))
    replayed = await context(replay_worker, durable=True, transport=transport).timers.set(
        timedelta(hours=1), "check CI", key="check-ci"
    )

    assert replayed == first
    assert replay_worker.sets == []


async def test_a_replayed_unsupported_runtime_answer_raises_again(instance_turn):
    transport = ReplayTransport()
    off = FakeWorker(InstanceTimerError("INSTANCE_TIMERS_NOT_ENABLED", "off"))
    with pytest.raises(AgentInstancesUnavailableError):
        await context(off, durable=True, transport=transport).timers.set(
            timedelta(minutes=1), "x", key="k"
        )

    on = FakeWorker()
    with pytest.raises(AgentInstancesUnavailableError):
        await context(on, durable=True, transport=transport).timers.set(
            timedelta(minutes=1), "x", key="k"
        )
    assert on.sets == []


class EventRecorder:
    def __init__(self):
        self.events = []

    async def emit_now_async(self, event):
        self.events.append(event)


def followup_context(worker) -> AgentContext:
    ctx = context(worker)
    ctx._emitter = EventRecorder()
    return ctx


async def test_schedule_followup_warns_that_it_is_deprecated(instance_turn):
    from agnt5.agent.instance_tools import schedule_followup_tool

    with pytest.warns(DeprecationWarning, match=r"ctx\.timers\.set"):
        await schedule_followup_tool().handler(
            followup_context(FakeWorker()), delay_seconds=60, message="check CI"
        )


async def test_schedule_followup_sets_a_timer_by_key(instance_turn):
    from agnt5.agent.instance_tools import schedule_followup_tool

    worker = FakeWorker()
    ctx = followup_context(worker)

    with pytest.warns(DeprecationWarning):
        result = await schedule_followup_tool().handler(
            ctx, delay_seconds=60, message="check CI", key="check-ci"
        )

    assert result == {"timer_id": "timer-abc", "due_in_seconds": 60}
    assert worker.sets[0]["key"] == "check-ci"
    assert worker.sets[0]["delay_ms"] == 60_000
    assert worker.sets[0]["content"] == {"message": "check CI"}
    assert ctx._emitter.events == [], "nothing is asked on the journal"


async def test_schedule_followup_gives_each_unkeyed_call_its_own_timer(instance_turn):
    from agnt5.agent.instance_tools import schedule_followup_tool

    worker = FakeWorker()
    ctx = followup_context(worker)
    tool = schedule_followup_tool()

    # The same delay and message twice: two calls, two steps, two timers.
    with pytest.warns(DeprecationWarning):
        await tool.handler(ctx, delay_seconds=60, message="check CI")
        await tool.handler(ctx, delay_seconds=60, message="check CI")

    assert [sent["key"] for sent in worker.sets] == [None, None]
    assert worker.sets[0]["step_key"] != worker.sets[1]["step_key"]


async def test_schedule_followup_falls_back_when_the_runtime_lacks_timer_keys(instance_turn):
    from agnt5.agent.instance_tools import followup_timer_id, schedule_followup_tool

    worker = FakeWorker(InstanceTimerError("INSTANCE_TIMERS_NOT_ENABLED", "off"))
    ctx = followup_context(worker)

    with pytest.warns(DeprecationWarning):
        result = await schedule_followup_tool().handler(
            ctx, delay_seconds=60, message="check CI", key="check-ci"
        )

    assert result == {"timer_id": followup_timer_id(RUN_ID, "check-ci"), "due_in_seconds": 60}
    (event,) = ctx._emitter.events
    assert event.event_type == "instance.followup_requested"
    data = event.to_dict()
    assert data["followup_key"] == "check-ci"
    assert data["conversation_id"] == "pr-42"
    assert data["content"] == {"message": "check CI"}


async def test_schedule_followup_keeps_its_range_errors(instance_turn):
    from agnt5.agent.instance_tools import schedule_followup_tool

    worker = FakeWorker()
    ctx = followup_context(worker)

    with pytest.warns(DeprecationWarning):
        result = await schedule_followup_tool().handler(ctx, delay_seconds=-1, message="check CI")

    assert result == {"error": "delay_seconds must be between 0 and 2592000"}
    assert worker.sets == [] and ctx._emitter.events == []
