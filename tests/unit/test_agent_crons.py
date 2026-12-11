"""ctx.crons: recurring crons set by key on the run's own agent instance."""

from __future__ import annotations

import base64
import dataclasses
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from agnt5._core import InstanceCronError

import agnt5
from agnt5.activation import (
    ActivationClient,
    ActivationCompletionReceipt,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationFailureReceipt,
    activation_id,
)
from agnt5.agent import AgentContext, Cron
from agnt5.agent.instance_tools import current_instance_turn, enter_instance_turn
from agnt5.exceptions import (
    ActivationError,
    ActivationErrorCode,
    AgentEventError,
    AgentInstancesUnavailableError,
    CronLimitError,
    CronNotFoundError,
    CronTooLargeError,
    InvalidCronError,
)

RUN_ID = "61676e35-0100-8000-8000-000000000001"
NEXT_NS = 1_767_600_000_000_000_000  # 2026-01-05T08:00:00Z
LAST_NS = NEXT_NS - 7 * 86_400_000_000_000


def native_cron(**overrides):
    fields = {
        "key": "weekly-summary",
        "cron": "0 9 * * 1",
        "timezone": "Europe/Berlin",
        "content": b'{"message":"summarize"}',
        "thread_id": None,
        "missed": "fire_once",
        "version": 1,
        "next_occurrence_ns": NEXT_NS,
        "last_fired_ns": None,
        "set_by_run_id": RUN_ID,
        "set_at_ns": NEXT_NS - 1,
        "state": "active",
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def set_answer(outcome="set", cron=None, **refusal):
    fields = {"reason": None, "limit": None, "size_bytes": None, "limit_bytes": None}
    fields.update(refusal)
    if cron is None and outcome in ("set", "unchanged"):
        cron = native_cron()
    return SimpleNamespace(outcome=outcome, cron=cron, **fields)


def cancelled(outcome, **cron):
    return SimpleNamespace(
        outcome=outcome,
        cron=None if outcome == "not_found" else native_cron(**cron),
    )


class FakeWorker:
    """The native worker's instance-cron calls, answered from a script."""

    def __init__(self, answer=None):
        self.sets = []
        self.cancels = []
        self.lists = []
        self.answer = answer if answer is not None else set_answer()

    def _answer(self):
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer

    async def set_instance_cron_async(
        self, run_id, metadata, key, cron, timezone, content, thread_id, missed, step_key
    ):
        self.sets.append(
            {
                "run_id": run_id,
                "metadata": metadata,
                "key": key,
                "cron": cron,
                "timezone": timezone,
                "content": json.loads(content),
                "thread_id": thread_id,
                "missed": missed,
                "step_key": step_key,
            }
        )
        return self._answer()

    async def cancel_instance_cron_async(self, run_id, metadata, key, step_key):
        self.cancels.append(
            {"run_id": run_id, "metadata": metadata, "key": key, "step_key": step_key}
        )
        return self._answer()

    async def list_instance_crons_async(self, run_id, metadata):
        self.lists.append({"run_id": run_id, "metadata": metadata})
        return self._answer()


class ReplayTransport:
    """Keeps each completed step's output and replays it on the next begin."""

    def __init__(self):
        self.outputs = {}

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
                "component_name": "reviewer",
                "activation_artifact_sha256": base64.b64encode(b"a" * 32).decode(),
                "activation_definition_version": "v1",
            }
        )
    return metadata


def context(worker, *, durable: bool = False, transport=None) -> AgentContext:
    ctx = AgentContext(
        run_id=RUN_ID,
        agent_name="reviewer",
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


async def weekly(ctx, **overrides):
    arguments = {
        "cron": "0 9 * * 1",
        "timezone": "Europe/Berlin",
        "content": "summarize",
    }
    arguments.update(overrides)
    return await ctx.crons.set("weekly-summary", **arguments)


# set


async def test_set_returns_the_cron(instance_turn):
    worker = FakeWorker()
    ctx = context(worker)

    cron = await weekly(ctx, content={"report": "weekly"})

    assert cron == Cron(
        key="weekly-summary",
        cron="0 9 * * 1",
        timezone="Europe/Berlin",
        content={"message": "summarize"},
        thread_id=None,
        missed="fire_once",
        version=1,
        next_occurrence_at=datetime(2026, 1, 5, 8, tzinfo=timezone.utc),
        last_fired_at=None,
        set_by_run_id=RUN_ID,
    )
    sent = worker.sets[0]
    assert sent["run_id"] == RUN_ID
    assert sent["key"] == "weekly-summary"
    assert sent["cron"] == "0 9 * * 1"
    assert sent["timezone"] == "Europe/Berlin"
    assert sent["content"] == {"report": "weekly"}
    assert sent["thread_id"] is None
    assert sent["missed"] == "fire_once"
    assert sent["step_key"] == "cron_set:weekly-summary:0"
    # The run's lease goes with the request; trace context doesn't.
    assert sent["metadata"]["lease_id"] == "lease-7"
    assert sent["metadata"]["worker_session_id"] == "session-1"
    assert "traceparent" not in sent["metadata"]


async def test_string_content_becomes_a_message_and_options_are_sent(instance_turn):
    worker = FakeWorker(
        set_answer(cron=native_cron(thread_id="standup", missed="skip", last_fired_ns=LAST_NS))
    )

    cron = await weekly(context(worker), thread_id="standup", missed="skip")

    sent = worker.sets[0]
    assert sent["content"] == {"message": "summarize"}
    assert sent["thread_id"] == "standup"
    assert sent["missed"] == "skip"
    assert cron.thread_id == "standup"
    assert cron.missed == "skip"
    assert cron.last_fired_at == datetime(2025, 12, 29, 8, tzinfo=timezone.utc)


async def test_an_unchanged_set_returns_the_cron_as_it_stands(instance_turn):
    worker = FakeWorker(set_answer("unchanged", cron=native_cron(version=3)))

    cron = await weekly(context(worker))

    assert cron.version == 3


async def test_a_cron_with_no_occurrence_ahead_has_no_next_occurrence(instance_turn):
    worker = FakeWorker(set_answer(cron=native_cron(next_occurrence_ns=None)))

    assert (await weekly(context(worker))).next_occurrence_at is None


async def test_bad_arguments_are_refused_before_asking(instance_turn):
    worker = FakeWorker()
    ctx = context(worker)

    with pytest.raises(ValueError, match="key"):
        await ctx.crons.set("", cron="* * * * *", timezone="UTC", content="x")
    with pytest.raises(ValueError, match="missed"):
        await weekly(ctx, missed="later")
    with pytest.raises(ValueError, match="thread_id"):
        await weekly(ctx, thread_id="")
    with pytest.raises(TypeError):
        await weekly(ctx, timezone=None)
    with pytest.raises(TypeError):
        await weekly(ctx, content=["x"])

    assert worker.sets == []


@pytest.mark.parametrize(
    ("answer", "error_type", "fields"),
    [
        (
            set_answer("invalid", reason="unknown time zone 'Mars/Base'"),
            InvalidCronError,
            {"reason": "unknown time zone 'Mars/Base'", "code": "INVALID_CRON"},
        ),
        (
            set_answer("limit_reached", limit=20),
            CronLimitError,
            {"limit": 20, "code": "CRON_LIMIT_REACHED"},
        ),
        (
            set_answer("too_large", size_bytes=70_000, limit_bytes=65_536),
            CronTooLargeError,
            {"size_bytes": 70_000, "limit_bytes": 65_536, "code": "CRON_TOO_LARGE"},
        ),
    ],
)
async def test_a_refused_set_raises_its_typed_error(instance_turn, answer, error_type, fields):
    with pytest.raises(error_type) as raised:
        await weekly(context(FakeWorker(answer)))

    assert isinstance(raised.value, AgentEventError)
    assert raised.value.retryable is False
    for name, value in fields.items():
        assert getattr(raised.value, name) == value


async def test_an_unknown_set_outcome_is_refused(instance_turn):
    with pytest.raises(AgentEventError) as raised:
        await weekly(context(FakeWorker(set_answer("unknown"))))

    assert raised.value.code == "INTERNAL_ERROR"


async def test_a_run_that_isnt_an_instance_run_cannot_use_crons():
    worker = FakeWorker()
    ctx = context(worker)

    for call in (weekly(ctx), ctx.crons.cancel("weekly-summary"), ctx.crons.list()):
        with pytest.raises(AgentInstancesUnavailableError) as raised:
            await call
        assert raised.value.reason == "not_an_instance"
        assert raised.value.code == "NOT_AN_INSTANCE"

    assert worker.sets == worker.cancels == worker.lists == []


async def test_a_runtime_without_crons_raises_unsupported_runtime(instance_turn):
    worker = FakeWorker(InstanceCronError("INSTANCE_CRONS_NOT_ENABLED", "off", False))
    ctx = context(worker)

    for call in (weekly(ctx), ctx.crons.cancel("weekly-summary"), ctx.crons.list()):
        with pytest.raises(AgentInstancesUnavailableError) as raised:
            await call
        assert raised.value.reason == "unsupported_runtime"
        assert raised.value.code == "AGENT_INSTANCES_UNSUPPORTED"
        assert "Crons" in str(raised.value)


@pytest.mark.parametrize(
    ("code", "error_type"),
    [
        ("INVALID_INPUT", InvalidCronError),
        ("STALE_AUTHORITY", ActivationError),
        ("SERVICE_UNAVAILABLE", AgentEventError),
    ],
)
async def test_refusals_raise_typed_errors(instance_turn, code, error_type):
    # The native client passes sdk-core's code and its retry verdict.
    worker = FakeWorker(InstanceCronError(code, "refused", code == "SERVICE_UNAVAILABLE"))

    with pytest.raises(error_type) as raised:
        await weekly(context(worker))

    if error_type is ActivationError:
        assert raised.value.code is ActivationErrorCode.STALE_AUTHORITY
    elif error_type is AgentEventError:
        assert raised.value.code == "SERVICE_UNAVAILABLE"
        assert raised.value.retryable is True


async def test_two_tool_calls_in_one_run_name_their_steps_apart(instance_turn):
    from agnt5.activation import _reset_current_activation, _set_current_activation

    worker = FakeWorker()
    ctx = context(worker)

    for parent in ("actv1_tool_a", "actv1_tool_b"):
        token = _set_current_activation(
            ActivationDecision(
                kind=ActivationDecisionKind.EXECUTE,
                activation_id=parent,
                attempt=1,
                accepted_journal_offset=1,
            )
        )
        try:
            worker.answer = set_answer()
            await weekly(ctx)
            worker.answer = cancelled("cancelled", state="cancelled")
            await ctx.crons.cancel("weekly-summary")
        finally:
            _reset_current_activation(token)

    assert [sent["step_key"] for sent in worker.sets] == [
        "actv1_tool_a/cron_set:weekly-summary:0",
        "actv1_tool_b/cron_set:weekly-summary:0",
    ]
    assert [sent["step_key"] for sent in worker.cancels] == [
        "actv1_tool_a/cron_cancel:weekly-summary:0",
        "actv1_tool_b/cron_cancel:weekly-summary:0",
    ]


async def test_replayed_set_returns_recorded_cron(instance_turn):
    transport = ReplayTransport()
    first = await weekly(context(FakeWorker(), durable=True, transport=transport))

    # A new attempt of the run replays the step: the runtime isn't asked
    # again, and the cron is the one first set, whatever it is now.
    later = FakeWorker(set_answer(cron=native_cron(version=9)))
    replayed = await weekly(context(later, durable=True, transport=transport))

    assert replayed == first
    assert later.sets == []


async def test_a_replayed_refusal_raises_again_without_asking(instance_turn):
    transport = ReplayTransport()
    with pytest.raises(CronLimitError):
        await weekly(
            context(
                FakeWorker(set_answer("limit_reached", limit=20)),
                durable=True,
                transport=transport,
            )
        )

    later = FakeWorker()
    with pytest.raises(CronLimitError) as raised:
        await weekly(context(later, durable=True, transport=transport))
    assert raised.value.limit == 20
    assert later.sets == []


async def test_a_replayed_unsupported_runtime_answer_raises_again(instance_turn):
    transport = ReplayTransport()
    off = FakeWorker(InstanceCronError("INSTANCE_CRONS_NOT_ENABLED", "off", False))
    with pytest.raises(AgentInstancesUnavailableError):
        await weekly(context(off, durable=True, transport=transport))

    on = FakeWorker()
    with pytest.raises(AgentInstancesUnavailableError):
        await weekly(context(on, durable=True, transport=transport))
    assert on.sets == []


# cancel


@pytest.mark.parametrize("outcome", ["cancelled", "already_cancelled"])
async def test_cancel_returns_the_cron_now_cancelled(instance_turn, outcome):
    worker = FakeWorker(cancelled(outcome, next_occurrence_ns=None))

    cron = await context(worker).crons.cancel("weekly-summary")

    assert cron.key == "weekly-summary"
    assert cron.next_occurrence_at is None
    sent = worker.cancels[0]
    assert sent["run_id"] == RUN_ID
    assert sent["key"] == "weekly-summary"
    assert sent["step_key"] == "cron_cancel:weekly-summary:0"
    assert sent["metadata"]["lease_id"] == "lease-7"


async def test_cancel_of_an_unknown_key_raises_cron_not_found(instance_turn):
    with pytest.raises(CronNotFoundError) as raised:
        await context(FakeWorker(cancelled("not_found"))).crons.cancel("nope")

    assert raised.value.key == "nope"
    assert raised.value.code == "CRON_NOT_FOUND"
    assert raised.value.retryable is False


async def test_cancel_with_an_empty_key_or_unknown_outcome_is_refused(instance_turn):
    worker = FakeWorker(cancelled("cancelled"))
    with pytest.raises(ValueError):
        await context(worker).crons.cancel("")
    assert worker.cancels == []

    worker.answer = SimpleNamespace(outcome="unknown", cron=native_cron())
    with pytest.raises(AgentEventError) as raised:
        await context(worker).crons.cancel("weekly-summary")
    assert raised.value.code == "INTERNAL_ERROR"


async def test_a_replayed_cancel_that_found_nothing_raises_again(instance_turn):
    transport = ReplayTransport()
    with pytest.raises(CronNotFoundError):
        await context(
            FakeWorker(cancelled("not_found")), durable=True, transport=transport
        ).crons.cancel("weekly-summary")

    later = FakeWorker(cancelled("cancelled"))
    with pytest.raises(CronNotFoundError):
        await context(later, durable=True, transport=transport).crons.cancel("weekly-summary")
    assert later.cancels == []


# list


async def test_list_returns_the_instances_crons(instance_turn):
    worker = FakeWorker([native_cron(key="a"), native_cron(key="b", thread_id="standup")])

    crons = await context(worker).crons.list()

    assert [cron.key for cron in crons] == ["a", "b"]
    assert crons[1].thread_id == "standup"
    assert worker.lists[0]["run_id"] == RUN_ID
    assert worker.lists[0]["metadata"]["lease_id"] == "lease-7"


async def test_a_replayed_list_returns_the_recorded_crons(instance_turn):
    transport = ReplayTransport()
    first = await context(
        FakeWorker([native_cron()]), durable=True, transport=transport
    ).crons.list()

    # A new attempt of the run replays the list, so a run that branches on
    # it takes the same path, whatever the instance's crons are now.
    later = FakeWorker([])
    replayed = await context(later, durable=True, transport=transport).crons.list()

    assert replayed == first
    assert len(first) == 1
    assert later.lists == []


# Types and exports


def test_cron_is_frozen_and_has_the_specs_fields():
    assert [field.name for field in dataclasses.fields(Cron)] == [
        "key",
        "cron",
        "timezone",
        "content",
        "thread_id",
        "missed",
        "version",
        "next_occurrence_at",
        "last_fired_at",
        "set_by_run_id",
    ]
    cron = Cron("k", "* * * * *", "UTC", {}, None, "fire_once", 1, None, None, None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cron.key = "other"  # type: ignore[misc]


def test_the_cron_names_are_exported():
    for name in (
        "Cron",
        "MissedFire",
        "Crons",
        "AsyncCrons",
        "InvalidCronError",
        "CronLimitError",
        "CronTooLargeError",
        "CronNotFoundError",
    ):
        assert name in agnt5.__all__, name
        assert getattr(agnt5, name) is not None
    assert agnt5.Cron is Cron
    for error in (InvalidCronError, CronLimitError, CronTooLargeError, CronNotFoundError):
        assert issubclass(error, AgentEventError)
