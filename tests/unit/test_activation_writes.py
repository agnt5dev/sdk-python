"""One write per ordinary step, and the classic calls it falls back to."""

import asyncio
import base64
import contextvars
import hashlib
import json
import logging
import os
from dataclasses import replace

import pytest

from agnt5 import _core
from agnt5 import activation as activation_module
from agnt5.activation import (
    ActivationClient,
    ActivationCompletionReceipt,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationEvidence,
    ActivationFailureReceipt,
    ActivationKind,
    ActivationRecoveryPolicy,
    ActivationUsage,
    ActivationWrite,
    ActivationWriteCompletion,
    ActivationWriteFailure,
    ActivationWriteOutcome,
    ActivationWriteResult,
    BeginActivationRequest,
    ChildActivationLinkage,
    ChildJoinPolicy,
    ModelCallBounds,
    NativeActivationTransport,
    activation_id,
    step_write_eligible,
    uses_activation_writes,
)
from agnt5.exceptions import ActivationError, ActivationErrorCode
from agnt5.function import FunctionRegistry, function
from agnt5.workflow import WorkflowContext, WorkflowEntity

WRITES_ON = {
    "durable_activation_v1": "true",
    "activation_writes_v1": "true",
    "activations_recorded": "none",
}


@pytest.fixture(autouse=True)
def clear_function_registry():
    FunctionRegistry.clear()
    yield
    FunctionRegistry.clear()


def step_id(key, run_id="run-1", parent=""):
    return activation_id("project-1", run_id, parent, ActivationKind.STEP, key)


class WritesTransport:
    """A runtime that takes step writes. ``answer`` decides each write;
    by default every write is WRITTEN, as for a step with nothing recorded."""

    def __init__(self, answer=None, begin_answer=None):
        self.calls = []
        self.answer = answer or (lambda write, index: None)
        # Decides each begin from the default EXECUTE answer; None keeps it.
        self.begin_answer = begin_answer or (lambda request, decision: None)
        # Set when a write arrives, so a test can wait for one in place of a
        # clock.
        self.wrote = asyncio.Event()

    def kinds(self):
        return [call[0] for call in self.calls]

    def writes(self):
        return [call[1] for call in self.calls if call[0] == "write"]

    async def begin(self, request):
        self.calls.append(("begin", request))
        decision = ActivationDecision(
            kind=ActivationDecisionKind.EXECUTE,
            activation_id=activation_id(
                request.project_id,
                request.run_id,
                request.parent_activation_id,
                request.kind,
                request.stable_key,
            ),
            attempt=1,
            accepted_journal_offset=11,
            fence_token=b"begin-fence",
        )
        return self.begin_answer(request, decision) or decision

    async def complete(self, **request):
        self.calls.append(("complete", request))
        return ActivationCompletionReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=12,
        )

    async def fail(self, **request):
        self.calls.append(("fail", request))
        return ActivationFailureReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=12,
            status="RETRY_READY" if request["retryable"] else "FAILED",
        )

    async def write(self, write):
        self.calls.append(("write", write))
        self.wrote.set()
        answer = self.answer(write, len(self.writes()) - 1)
        if isinstance(answer, Exception):
            raise answer
        if answer is not None:
            return answer
        return written(write)


def written(write, outcome=ActivationWriteOutcome.WRITTEN):
    request = write.request
    if write.completed is not None:
        status = "COMPLETED"
    elif write.failed is not None:
        status = "RETRY_READY" if write.failed.retryable else "FAILED"
    else:
        status = "ACTIVE"
    return ActivationWriteResult(
        outcome=outcome,
        activation_id=activation_id(
            request.project_id,
            request.run_id,
            request.parent_activation_id,
            request.kind,
            request.stable_key,
        ),
        attempt=write.attempt,
        accepted_journal_offset=40,
        status=status,
        fence_token=b"late-fence" if status == "ACTIVE" else b"",
    )


def workflow_context(transport, *, client=None, run_id="run-1", writes=True):
    entity = WorkflowEntity(run_id=run_id, component_name="workflow")
    context = WorkflowContext(
        workflow_entity=entity,
        run_id=run_id,
        activation_client=client or ActivationClient(transport),
        trace_metadata={
            "project_id": "project-1",
            "worker_session_id": "session-1",
            "lease_id": "lease-1",
            "activation_artifact_sha256": base64.b64encode(b"a" * 32).decode(),
            "activation_definition_version": "v1",
            "activation_definition_config": '["object",[]]',
            "component_name": "workflow",
            **(WRITES_ON if writes else {"durable_activation_v1": "true"}),
        },
    )
    context.emit = lambda _event: None

    async def capture_checkpoint(_event):
        return None

    context._emit_checkpoint_async = capture_checkpoint
    return context, entity


def step_request(**overrides):
    request = BeginActivationRequest(
        project_id="project-1",
        run_id="run-1",
        parent_activation_id="",
        kind=ActivationKind.STEP,
        stable_key="step:load:0",
        input_digest=b"i" * 32,
        definition_digest=b"d" * 32,
        recovery_policy=ActivationRecoveryPolicy.DURABLE_STEPS,
        worker_session_id="session-1",
        run_authority=b"run-1",
        lease_authority=b"lease-1",
    )
    return replace(request, **overrides)


# --- Gating ---------------------------------------------------------------


def test_a_dispatch_writes_steps_only_with_the_capability_and_the_mark():
    assert uses_activation_writes(WRITES_ON)
    for missing in WRITES_ON:
        metadata = {key: value for key, value in WRITES_ON.items() if key != missing}
        assert not uses_activation_writes(metadata), missing
    # A run assigned with activations recorded, as a retried or resumed one is.
    assert not uses_activation_writes({**WRITES_ON, "activations_recorded": "some"})
    assert not uses_activation_writes(None)


def test_only_ordinary_steps_are_written():
    assert step_write_eligible(step_request())
    assert step_write_eligible(
        step_request(recovery_policy=ActivationRecoveryPolicy.IDEMPOTENT_RETRY)
    )
    for kind in (
        ActivationKind.MODEL,
        ActivationKind.TOOL,
        ActivationKind.CHILD,
        ActivationKind.TIMER,
    ):
        assert not step_write_eligible(step_request(kind=kind)), kind
    for policy in (
        ActivationRecoveryPolicy.UNKNOWN_OUTCOME,
        ActivationRecoveryPolicy.COMPENSATE,
        ActivationRecoveryPolicy.FAIL,
    ):
        assert not step_write_eligible(step_request(recovery_policy=policy)), policy
    assert not step_write_eligible(step_request(requires_confirmation=True))
    assert not step_write_eligible(
        step_request(model_bounds=ModelCallBounds("openai", "openai/gpt", 0, 10))
    )
    assert not step_write_eligible(
        step_request(
            child=ChildActivationLinkage("c", "child_1", "s", b"d" * 32, ChildJoinPolicy.REQUIRED)
        )
    )


# --- WRITTEN and REPLAYED -------------------------------------------------


@pytest.mark.asyncio
async def test_a_fresh_step_is_recorded_with_one_write_and_no_begin():
    transport = WritesTransport()
    context, entity = workflow_context(transport)
    seen = {}

    async def load():
        seen["activation"] = context.activation
        # The body runs before anything is sent.
        assert transport.calls == []
        return {"value": 42}

    assert await context.step("load", load) == {"value": 42}

    assert transport.kinds() == ["write"]
    [write] = transport.writes()
    assert write.request.stable_key == "step:load:0"
    assert write.attempt == 1
    assert write.started_at_ms > 0
    assert write.failed is None
    assert json.loads(write.completed.output) == {"value": 42}
    assert seen["activation"].activation_id == step_id("step:load:0")
    assert seen["activation"].attempt == 1
    assert entity.get_completed_step("step:load:0") == {"value": 42}
    assert context._step_event_stack == []
    assert context.activation is None


@pytest.mark.asyncio
async def test_a_replayed_write_settles_the_step_like_a_written_one():
    transport = WritesTransport(
        lambda write, _index: written(write, ActivationWriteOutcome.REPLAYED)
    )
    context, entity = workflow_context(transport)

    async def load():
        return 7

    assert await context.step("load", load) == 7
    assert transport.kinds() == ["write"]
    assert entity.get_completed_step("step:load:0") == 7


@pytest.mark.asyncio
async def test_a_write_receipt_for_another_attempt_is_an_unknown_outcome():
    transport = WritesTransport(lambda write, _index: replace(written(write), attempt=2))
    context, _ = workflow_context(transport)

    async def load():
        return 1

    with pytest.raises(ActivationError) as caught:
        await context.step("load", load)
    assert caught.value.code is ActivationErrorCode.UNKNOWN_OUTCOME


@pytest.mark.asyncio
async def test_a_failed_step_is_written_with_its_error_and_raises_it():
    transport = WritesTransport()
    context, _ = workflow_context(transport)
    error = ValueError("boom")

    async def load():
        raise error

    with pytest.raises(ValueError) as caught:
        await context.step("load", load)
    assert caught.value is error
    [write] = transport.writes()
    assert write.completed is None
    assert write.failed.error_code == "STEP_FAILED"
    assert write.failed.retryable is False
    assert json.loads(write.failed.error_data) == {"message": "boom", "type": "ValueError"}
    assert transport.kinds() == ["write"]


@pytest.mark.asyncio
async def test_a_retry_ready_failure_writes_the_next_attempt():
    transport = WritesTransport()
    context, _ = workflow_context(transport)
    attempts = []

    @function(name="flaky", retries={"max_attempts": 3, "initial_interval_ms": 0})
    async def flaky(ctx):
        attempts.append(ctx.attempt)
        if len(attempts) < 3:
            raise ValueError("temporary")
        return 42

    assert await context.step(flaky, key="once") == 42
    assert attempts == [0, 1, 2]
    writes = transport.writes()
    assert [write.attempt for write in writes] == [1, 2, 3]
    assert [write.failed.retryable for write in writes[:2]] == [True, True]
    assert writes[2].completed is not None
    assert transport.kinds() == ["write", "write", "write"]


# --- DECIDED --------------------------------------------------------------


def decided(write, decision_kind, **fields):
    result = written(write, ActivationWriteOutcome.DECIDED)
    return replace(
        result,
        decision=ActivationDecision(
            kind=decision_kind,
            activation_id=result.activation_id,
            attempt=fields.pop("attempt", 1),
            accepted_journal_offset=9,
            **fields,
        ),
    )


@pytest.mark.asyncio
async def test_a_decided_replay_returns_the_recorded_result_and_the_run_goes_classic():
    transport = WritesTransport(
        lambda write, index: decided(
            write, ActivationDecisionKind.REPLAY, replay_output=b'"recorded"'
        )
        if index == 0
        else None
    )
    context, entity = workflow_context(transport)

    async def load():
        return "ours"

    async def save():
        return "saved"

    assert await context.step("load", load) == "recorded"
    assert entity.get_completed_step("step:load:0") == "recorded"
    # The worker no longer knows what the run has recorded.
    assert await context.step("save", save) == "saved"
    assert transport.kinds() == ["write", "begin", "complete"]
    assert transport.calls[1][1].stable_key == "step:save:1"
    assert context._step_event_stack == []
    assert context.activation is None


@pytest.mark.asyncio
async def test_a_decided_execute_begins_the_step_and_records_what_already_ran():
    transport = WritesTransport(
        lambda write, _index: decided(write, ActivationDecisionKind.EXECUTE, attempt=2)
    )
    context, _ = workflow_context(transport)
    runs = 0

    async def load():
        nonlocal runs
        runs += 1
        return {"value": 42}

    assert await context.step("load", load) == {"value": 42}
    assert runs == 1
    assert transport.kinds() == ["write", "begin", "complete"]
    complete = transport.calls[2][1]
    assert complete["fence_token"] == b"begin-fence"
    assert json.loads(complete["output"]) == {"value": 42}
    assert context._step_event_stack == []


@pytest.mark.asyncio
async def test_a_decided_wait_raises_what_a_begin_would():
    transport = WritesTransport(
        lambda write, _index: decided(write, ActivationDecisionKind.WAIT, attempt=1)
    )
    context, _ = workflow_context(transport)
    runs = 0

    async def load():
        nonlocal runs
        runs += 1
        return 1

    with pytest.raises(ActivationError) as caught:
        await context.step("load", load)
    assert caught.value.code is ActivationErrorCode.CONTENDED
    assert transport.kinds() == ["write"]
    # The body ran once, before the write; the answer doesn't run it again.
    assert runs == 1


# --- REFUSED, RETRY and NOT_ATTEMPTED -------------------------------------


@pytest.mark.asyncio
async def test_a_refused_write_raises_the_runtimes_error():
    transport = WritesTransport(
        lambda write, _index: replace(
            written(write, ActivationWriteOutcome.REFUSED),
            error_code="STALE_AUTHORITY",
            message="the lease is gone",
        )
    )
    context, _ = workflow_context(transport)
    runs = 0

    async def load():
        nonlocal runs
        runs += 1
        return 1

    with pytest.raises(ActivationError) as caught:
        await context.step("load", load)
    assert caught.value.code is ActivationErrorCode.STALE_AUTHORITY
    assert "the lease is gone" in str(caught.value)
    assert transport.kinds() == ["write"]
    assert runs == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome", [ActivationWriteOutcome.RETRY, ActivationWriteOutcome.NOT_ATTEMPTED]
)
async def test_an_undecided_answer_is_an_unknown_outcome_and_not_resent(outcome):
    # sdk-core's queue resends these until they settle; one reaching Python
    # means something is wrong, and resending it here would hide that.
    transport = WritesTransport(lambda write, _index: written(write, outcome))
    context, _ = workflow_context(transport)

    async def load():
        return 1

    with pytest.raises(ActivationError) as caught:
        await context.step("load", load)
    assert caught.value.code is ActivationErrorCode.UNKNOWN_OUTCOME
    assert transport.kinds() == ["write"]


# --- UNSUPPORTED and the other classic fallbacks --------------------------


@pytest.mark.asyncio
async def test_an_unsupported_write_records_the_step_classically_without_running_it_again():
    transport = WritesTransport(
        lambda write, _index: ActivationWriteResult(outcome=ActivationWriteOutcome.UNSUPPORTED)
    )
    client = ActivationClient(transport)
    context, entity = workflow_context(transport, client=client)
    runs = 0

    async def load():
        nonlocal runs
        runs += 1
        return 5

    assert await context.step("load", load) == 5
    assert runs == 1
    assert transport.kinds() == ["write", "begin", "complete"]
    assert entity.get_completed_step("step:load:0") == 5

    # The runtime takes no writes: every later step, in any run, is classic.
    other, _ = workflow_context(transport, client=client, run_id="run-2")
    assert await other.step("load", load) == 5
    assert transport.kinds()[3:] == ["begin", "complete"]


@pytest.mark.asyncio
async def test_a_failed_step_falls_back_with_its_error_when_writes_are_unsupported():
    transport = WritesTransport(
        lambda write, _index: ActivationWriteResult(outcome=ActivationWriteOutcome.UNSUPPORTED)
    )
    context, _ = workflow_context(transport)
    error = ValueError("boom")
    runs = 0

    async def load():
        nonlocal runs
        runs += 1
        raise error

    with pytest.raises(ValueError) as caught:
        await context.step("load", load)
    assert caught.value is error
    assert runs == 1
    assert transport.kinds() == ["write", "begin", "fail"]
    assert transport.calls[2][1]["fence_token"] == b"begin-fence"


def unsupported(maybe_written=False):
    return lambda _write, _index: ActivationWriteResult(
        outcome=ActivationWriteOutcome.UNSUPPORTED,
        message="no WriteActivations",
        maybe_written=maybe_written,
    )


@pytest.mark.asyncio
async def test_a_write_that_may_have_landed_then_unsupported_replays_what_was_recorded():
    # An earlier send may have recorded the step; the classic begin replays
    # it, so the recorded result is used and the body doesn't run again.
    transport = WritesTransport(
        unsupported(maybe_written=True),
        begin_answer=lambda _request, decision: replace(
            decision,
            kind=ActivationDecisionKind.REPLAY,
            fence_token=b"",
            replay_output=b'"recorded"',
        ),
    )
    context, entity = workflow_context(transport)
    runs = 0

    async def load():
        nonlocal runs
        runs += 1
        return "ours"

    assert await context.step("load", load) == "recorded"
    assert runs == 1
    assert transport.kinds() == ["write", "begin"]
    assert entity.get_completed_step("step:load:0") == "recorded"


@pytest.mark.asyncio
async def test_a_write_that_may_have_landed_then_unsupported_runs_again_as_the_admitted_attempt():
    # An earlier send may have recorded attempt 1 as a failure left to retry;
    # the classic begin admits attempt 2, so the body runs again as that
    # attempt instead of recording attempt 1's outcome under it.
    transport = WritesTransport(
        unsupported(maybe_written=True),
        begin_answer=lambda _request, decision: replace(decision, attempt=2),
    )
    context, _ = workflow_context(transport)
    runs = []

    async def load():
        runs.append(context.activation.attempt)
        return len(runs)

    assert await context.step("load", load) == 2
    assert runs == [1, 2]
    assert transport.kinds() == ["write", "begin", "complete"]
    complete = transport.calls[2][1]
    assert complete["attempt"] == 2
    assert json.loads(complete["output"]) == 2


@pytest.mark.asyncio
async def test_a_decided_execute_for_another_attempt_runs_the_body_again():
    transport = WritesTransport(
        lambda write, _index: decided(write, ActivationDecisionKind.EXECUTE, attempt=3),
        begin_answer=lambda _request, decision: replace(decision, attempt=3),
    )
    context, _ = workflow_context(transport)
    runs = 0

    async def load():
        nonlocal runs
        runs += 1
        return runs

    assert await context.step("load", load) == 2
    assert runs == 2
    assert transport.kinds() == ["write", "begin", "complete"]
    assert transport.calls[2][1]["attempt"] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer, admitted_attempt",
    [
        (
            lambda write, index: unsupported(maybe_written=True)(write, index)
            if index == 0
            else None,
            2,
        ),
        (
            lambda write, index: decided(write, ActivationDecisionKind.EXECUTE, attempt=3)
            if index == 0
            else None,
            3,
        ),
    ],
    ids=["unsupported-maybe-written", "decided-execute"],
)
async def test_a_step_run_again_as_the_admitted_attempt_leaves_no_activation_behind(
    answer, admitted_attempt
):
    # The body runs once under the write's attempt and again under the one
    # the begin admits: the second admission replaces the first, so the step
    # isn't the current activation once it ends.
    transport = WritesTransport(
        answer, begin_answer=lambda _request, decision: replace(decision, attempt=admitted_attempt)
    )
    context, _ = workflow_context(transport)
    seen = []

    async def load():
        seen.append(context.activation.attempt)
        return 1

    async def save():
        seen.append(context.activation.activation_id)
        return 2

    assert activation_module.current_activation() is None
    assert await context.step("load", load) == 1
    assert seen == [1, admitted_attempt]
    assert activation_module.current_activation() is None
    assert context.activation is None
    assert context._step_event_stack == []
    assert await context.step("save", save) == 2
    assert seen[-1] == step_id("step:save:1")
    assert context._step_event_stack == []


@pytest.mark.asyncio
async def test_a_step_after_one_run_again_has_the_identity_a_classic_run_gives_it():
    from agnt5.step import step

    @step
    async def load() -> int:
        return 1

    @step
    async def save() -> int:
        return 2

    async def identities(transport, writes=True):
        context, _ = workflow_context(transport, writes=writes)
        await context.step(load)
        await context.step(save)
        return [
            (request.stable_key, request.parent_activation_id)
            for request in (
                call.request if kind == "write" else call
                for kind, call in transport.calls
                if kind in ("write", "begin")
            )
        ]

    async def isolated(coroutine):
        # Each run gets its own context, as each invocation does.
        return await asyncio.get_running_loop().create_task(
            coroutine, context=contextvars.Context()
        )

    rerun = WritesTransport(
        lambda write, index: unsupported(maybe_written=True)(write, index) if index == 0 else None,
        begin_answer=lambda _request, decision: replace(decision, attempt=2),
    )
    after_rerun = await isolated(identities(rerun))
    classic = await isolated(identities(WritesTransport(), writes=False))
    save_after_rerun = [identity for identity in after_rerun if "save" in identity[0]]
    save_classic = [identity for identity in classic if "save" in identity[0]]
    assert save_after_rerun[-1] == save_classic[-1]


@pytest.mark.asyncio
async def test_writes_turn_off_for_the_session_and_come_back_for_a_new_one(caplog):
    transport = WritesTransport(
        lambda write, _index: unsupported()(write, _index)
        if write.request.worker_session_id == "session-1"
        else None
    )
    client = ActivationClient(transport)

    async def load():
        return 1

    with caplog.at_level(logging.INFO, logger="agnt5.activation"):
        first, _ = workflow_context(transport, client=client)
        assert await first.step("load", load) == 1
        second, _ = workflow_context(transport, client=client, run_id="run-2")
        assert await second.step("load", load) == 1
    # sdk-core's write queue warns once when it turns the session's writes
    # off; Python adds no second warning of its own.
    assert [r for r in caplog.records if r.name == "agnt5.activation"] == []
    assert client.writes_off_for("session-1")
    assert transport.kinds() == ["write", "begin", "complete", "begin", "complete"]

    # The worker registered again and its new session negotiated step writes.
    third, _ = workflow_context(transport, client=client, run_id="run-3")
    third._trace_metadata["worker_session_id"] = "session-2"
    assert await third.step("load", load) == 1
    assert transport.kinds()[5:] == ["write"]
    assert not client.writes_off_for("session-2")


@pytest.mark.asyncio
@pytest.mark.parametrize("late", [False, True], ids=["outcome-write", "late-begin"])
async def test_a_decided_write_is_logged_by_sdk_core_alone(monkeypatch, caplog, late):
    # sdk-core's write queue logs every DECIDED answer at info, the late
    # begin's and the outcome's, so Python doesn't log it a second time.
    if late:
        monkeypatch.setattr(activation_module, "_LATE_BEGIN_SECONDS", 0)
    transport = WritesTransport(
        lambda write, index: decided(
            write, ActivationDecisionKind.REPLAY, replay_output=b'"recorded"'
        )
        if index == 0
        else None,
        begin_answer=lambda _request, decision: replace(
            decision,
            kind=ActivationDecisionKind.REPLAY,
            fence_token=b"",
            replay_output=b'"recorded"',
        ),
    )
    context, _ = workflow_context(transport)

    async def load():
        if late:
            await asyncio.wait_for(transport.wrote.wait(), 5)
        return "ours"

    with caplog.at_level(logging.DEBUG, logger="agnt5.activation"):
        assert await context.step("load", load) == "recorded"
    assert transport.kinds() == (["write", "begin"] if late else ["write"])
    assert [r for r in caplog.records if r.levelno >= logging.INFO] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata",
    [
        # An older runtime: the session never negotiated step writes.
        {"durable_activation_v1": "true", "activations_recorded": "none"},
        # A retried or resumed run: assigned with activations recorded.
        {"durable_activation_v1": "true", "activation_writes_v1": "true"},
    ],
)
async def test_a_dispatch_without_writes_uses_the_classic_calls(metadata):
    transport = WritesTransport()
    context, _ = workflow_context(transport, writes=False)
    context._trace_metadata.update(metadata)

    async def load():
        return 1

    assert await context.step("load", load) == 1
    assert transport.kinds() == ["begin", "complete"]


@pytest.mark.asyncio
async def test_a_transport_without_writes_uses_the_classic_calls():
    inner = WritesTransport()

    class ClassicOnly:
        begin = inner.begin
        complete = inner.complete
        fail = inner.fail

    context, _ = workflow_context(ClassicOnly())

    async def load():
        return 1

    assert await context.step("load", load) == 1
    assert inner.kinds() == ["begin", "complete"]


@pytest.mark.asyncio
async def test_model_calls_and_other_kinds_keep_the_classic_calls():
    transport = WritesTransport()
    client = ActivationClient(transport)
    request = step_request(
        kind=ActivationKind.MODEL,
        model_bounds=ModelCallBounds("openai", "openai/gpt", 0, 10),
    )
    result, _receipt = await client.run(
        request,
        lambda: _value("answer"),
        encode_output=lambda value: json.dumps(value).encode(),
        decode_output=json.loads,
        latency_ms=lambda: 0,
        step_writes=activation_module.StepWrites(),
    )
    assert result == "answer"
    assert transport.kinds() == ["begin", "complete"]


async def _value(value):
    return value


# --- The work's error survives a failure to record it ---------------------


class FailUnreachable(WritesTransport):
    async def fail(self, **request):
        self.calls.append(("fail", request))
        raise RuntimeError("fail rpc down")


@pytest.mark.asyncio
async def test_a_classic_failure_that_cannot_be_recorded_keeps_the_works_error():
    # Every step on a runtime without step writes takes this path.
    transport = FailUnreachable()
    context, _ = workflow_context(transport, writes=False)
    error = ValueError("user error")

    async def load():
        raise error

    with pytest.raises(RuntimeError, match="fail rpc down") as caught:
        await context.step("load", load)
    assert caught.value.__context__ is error
    assert transport.kinds() == ["begin", "fail"]


@pytest.mark.asyncio
async def test_a_recording_error_with_its_own_context_chains_the_works_error_last():
    class FailWrapped(WritesTransport):
        async def fail(self, **request):
            try:
                raise ConnectionError("reset")
            except ConnectionError:
                raise RuntimeError("fail rpc down")

    client = ActivationClient(FailWrapped())
    error = ValueError("user error")

    async def body():
        raise error

    with pytest.raises(RuntimeError) as caught:
        await client.run(
            step_request(),
            body,
            encode_output=lambda value: b"1",
            decode_output=lambda value: value,
            latency_ms=lambda: 0,
        )
    assert isinstance(caught.value.__context__, ConnectionError)
    assert caught.value.__context__.__context__ is error


@pytest.mark.asyncio
async def test_a_failed_step_whose_write_cannot_be_sent_keeps_the_works_error():
    transport = WritesTransport(
        lambda write, _index: ActivationError(ActivationErrorCode.UNKNOWN_OUTCOME, "lost")
    )
    context, _ = workflow_context(transport)
    error = ValueError("user error")

    async def load():
        raise error

    with pytest.raises(ActivationError) as caught:
        await context.step("load", load)
    assert caught.value.code is ActivationErrorCode.UNKNOWN_OUTCOME
    assert caught.value.__context__ is error


# --- One identity, one body ------------------------------------------------


@pytest.mark.asyncio
async def test_the_same_step_twice_at_once_is_contended_and_runs_once():
    transport = WritesTransport()
    context, _ = workflow_context(transport)
    release = asyncio.Event()
    runs = 0

    async def load():
        nonlocal runs
        runs += 1
        await release.wait()
        return 1

    first = asyncio.ensure_future(context.step("load", load, key="same"))
    await asyncio.sleep(0)
    with pytest.raises(ActivationError) as caught:
        await context.step("load", load, key="same")
    assert caught.value.code is ActivationErrorCode.CONTENDED
    release.set()
    assert await first == 1
    assert runs == 1


@pytest.mark.asyncio
async def test_the_same_step_again_replays_through_the_classic_begin():
    class Replaying(WritesTransport):
        async def begin(self, request):
            decision = await super().begin(request)
            return replace(
                decision,
                kind=ActivationDecisionKind.REPLAY,
                fence_token=b"",
                replay_output=b"1",
            )

    transport = Replaying()
    context, _ = workflow_context(transport)
    runs = 0

    async def load():
        nonlocal runs
        runs += 1
        return 1

    assert await context.step("load", load, key="same") == 1
    assert await context.step("load", load, key="same") == 1
    assert runs == 1
    assert transport.kinds() == ["write", "begin"]


# --- The late begin -------------------------------------------------------


@pytest.mark.asyncio
async def test_a_long_step_writes_its_start_then_its_outcome(monkeypatch):
    # The step outlasts the threshold: it waits for its late begin to arrive.
    monkeypatch.setattr(activation_module, "_LATE_BEGIN_SECONDS", 0)
    transport = WritesTransport()
    context, _ = workflow_context(transport)

    async def load():
        await asyncio.wait_for(transport.wrote.wait(), 5)
        # The start is recorded while the step still runs.
        assert len(transport.writes()) == 1
        return 3

    assert await context.step("load", load) == 3
    start, finish = transport.writes()
    assert start.completed is None and start.failed is None
    assert finish.completed is not None
    assert start.attempt == finish.attempt == 1
    assert start.started_at_ms == finish.started_at_ms
    assert start.request == finish.request


@pytest.mark.asyncio
async def test_a_short_step_sends_no_late_begin(monkeypatch):
    # A threshold the test outlasts: the late begin of a step that ended
    # first must be dropped, not merely not due yet.
    monkeypatch.setattr(activation_module, "_LATE_BEGIN_SECONDS", 0.05)
    transport = WritesTransport()
    context, _ = workflow_context(transport)

    async def load():
        return 3

    assert await context.step("load", load) == 3
    await asyncio.sleep(0.2)
    [write] = transport.writes()
    assert write.completed is not None


@pytest.mark.asyncio
async def test_a_started_step_is_settled_under_its_fence_when_writes_turn_off(monkeypatch):
    monkeypatch.setattr(activation_module, "_LATE_BEGIN_SECONDS", 0)
    transport = WritesTransport(
        lambda write, index: ActivationWriteResult(outcome=ActivationWriteOutcome.UNSUPPORTED)
        if index == 1
        else None
    )
    context, _ = workflow_context(transport)

    async def load():
        await asyncio.wait_for(transport.wrote.wait(), 5)
        return 3

    assert await context.step("load", load) == 3
    # A begin would answer EXECUTE with the late begin's fence for a step
    # active under this attempt, so the step is settled under it directly.
    assert transport.kinds() == ["write", "write", "complete"]
    complete = transport.calls[2][1]
    assert complete["fence_token"] == b"late-fence"
    assert complete["attempt"] == 1


def _landed_then_unsupported(write, index):
    # The outcome's write: sdk-core resent it after a send that got no answer
    # (and may have landed), then the runtime answered UNSUPPORTED.
    if index == 1:
        return unsupported(maybe_written=True)(write, index)
    return None


@pytest.mark.asyncio
async def test_a_started_step_whose_outcome_may_have_landed_replays_through_a_begin(
    monkeypatch,
):
    # The runtime settles a step a second time only for an exact resend of
    # what it recorded, latency included. A completion recomputed here would
    # differ and be refused, so the classic begin decides, and replays it.
    monkeypatch.setattr(activation_module, "_LATE_BEGIN_SECONDS", 0)
    transport = WritesTransport(
        _landed_then_unsupported,
        begin_answer=lambda _request, decision: replace(
            decision,
            kind=ActivationDecisionKind.REPLAY,
            fence_token=b"",
            replay_output=b"3",
        ),
    )
    context, entity = workflow_context(transport)
    runs = 0

    async def load():
        nonlocal runs
        runs += 1
        await asyncio.wait_for(transport.wrote.wait(), 5)
        return 3

    assert await context.step("load", load) == 3
    assert runs == 1
    assert transport.kinds() == ["write", "write", "begin"]
    assert entity.get_completed_step("step:load:0") == 3
    assert context.activation is None


@pytest.mark.asyncio
async def test_a_started_step_whose_outcome_did_not_land_completes_under_the_begins_fence(
    monkeypatch,
):
    # The begin answers EXECUTE for the attempt that ran: nothing settled it,
    # so the body's outcome is recorded without running it again.
    monkeypatch.setattr(activation_module, "_LATE_BEGIN_SECONDS", 0)
    transport = WritesTransport(_landed_then_unsupported)
    context, _ = workflow_context(transport)
    runs = 0

    async def load():
        nonlocal runs
        runs += 1
        await asyncio.wait_for(transport.wrote.wait(), 5)
        return 3

    assert await context.step("load", load) == 3
    assert runs == 1
    assert transport.kinds() == ["write", "write", "begin", "complete"]
    complete = transport.calls[3][1]
    assert complete["fence_token"] == b"begin-fence"
    assert complete["attempt"] == 1
    assert json.loads(complete["output"]) == 3


@pytest.mark.asyncio
async def test_a_late_begin_answered_decided_turns_writes_off_at_once(monkeypatch):
    # The worker no longer knows what the run has recorded from the moment
    # the late begin is answered, so a step that starts while the first one
    # still runs uses the classic calls, not only steps after it ends.
    monkeypatch.setattr(activation_module, "_LATE_BEGIN_SECONDS", 0)
    transport = WritesTransport(
        lambda write, index: decided(write, ActivationDecisionKind.EXECUTE, attempt=1)
        if index == 0
        else None
    )
    context, _ = workflow_context(transport)
    load_may_end = asyncio.Event()

    async def load():
        await asyncio.wait_for(load_may_end.wait(), 5)
        return 1

    async def save():
        return 2

    async def save_while_load_runs():
        await asyncio.wait_for(transport.wrote.wait(), 5)
        await asyncio.sleep(0)
        try:
            return await context.step("save", save)
        finally:
            load_may_end.set()

    assert await asyncio.gather(context.step("load", load), save_while_load_runs()) == [1, 2]
    calls = [
        (kind, call.request.stable_key if kind == "write" else getattr(call, "stable_key", None))
        for kind, call in transport.calls
    ]
    # load's late begin, then save with the classic calls while load runs,
    # then load's own classic settlement.
    assert calls == [
        ("write", "step:load:0"),
        ("begin", "step:save:1"),
        ("complete", None),
        ("begin", "step:load:0"),
        ("complete", None),
    ]


def _late_begin_refused(write):
    return replace(
        written(write, ActivationWriteOutcome.REFUSED),
        error_code="INVALID_ARGUMENT",
        message="no",
        fence_token=b"",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True], ids=["completed", "failed"])
@pytest.mark.parametrize(
    "late_answer",
    [
        lambda write: ActivationError(ActivationErrorCode.UNKNOWN_OUTCOME, "lost"),
        _late_begin_refused,
        lambda write: replace(written(write), attempt=2),
        lambda write: replace(written(write), fence_token=b""),
    ],
    ids=["error", "refused", "another-attempt", "no-fence"],
)
async def test_a_long_step_writes_its_outcome_when_its_start_was_not_recorded(
    monkeypatch, late_answer, fails
):
    # The start only shows the step as running. The outcome's write carries
    # everything the step's records need, so it goes when the start failed.
    monkeypatch.setattr(activation_module, "_LATE_BEGIN_SECONDS", 0)
    transport = WritesTransport(lambda write, index: late_answer(write) if index == 0 else None)
    context, _ = workflow_context(transport)
    runs = 0

    async def load():
        nonlocal runs
        runs += 1
        await asyncio.wait_for(transport.wrote.wait(), 5)
        if fails:
            raise ValueError("boom")
        return 3

    if fails:
        with pytest.raises(ValueError, match="boom"):
            await context.step("load", load)
    else:
        assert await context.step("load", load) == 3
    assert runs == 1
    assert transport.kinds() == ["write", "write"]
    start, finish = transport.writes()
    assert start.completed is None and start.failed is None
    assert (finish.failed if fails else finish.completed) is not None
    assert finish.attempt == start.attempt == 1
    assert finish.started_at_ms == start.started_at_ms


@pytest.mark.asyncio
async def test_a_long_step_whose_start_and_outcome_both_fail_raises_the_outcomes_error(
    monkeypatch,
):
    monkeypatch.setattr(activation_module, "_LATE_BEGIN_SECONDS", 0)
    transport = WritesTransport(
        lambda _write, index: ActivationError(
            ActivationErrorCode.UNKNOWN_OUTCOME, "start lost" if index == 0 else "outcome lost"
        )
    )
    context, _ = workflow_context(transport)

    async def load():
        await asyncio.wait_for(transport.wrote.wait(), 5)
        return 3

    with pytest.raises(ActivationError, match="outcome lost"):
        await context.step("load", load)
    assert transport.kinds() == ["write", "write"]


@pytest.mark.asyncio
async def test_a_child_fails_when_its_parent_step_cannot_be_started(monkeypatch):
    # The start's write and the classic begin both fail: the child must not
    # begin under a parent the runtime may not have as active.
    monkeypatch.setattr(activation_module, "_LATE_BEGIN_SECONDS", 60)

    class ParentCannotStart(WritesTransport):
        async def begin(self, request):
            if request.kind == ActivationKind.STEP:
                self.calls.append(("begin", request))
                raise ActivationError(ActivationErrorCode.UNKNOWN_OUTCOME, "unreachable")
            return await super().begin(request)

    transport = ParentCannotStart(
        lambda _write, index: ActivationError(ActivationErrorCode.UNKNOWN_OUTCOME, "lost")
        if index == 0
        else None
    )
    client = ActivationClient(transport)
    context, _ = workflow_context(transport, client=client)

    async def delegate():
        await client.begin(child_request(context.activation.activation_id))
        return "done"

    with pytest.raises(ActivationError, match="unreachable"):
        await asyncio.wait_for(context.step("delegate", delegate), 5)
    assert call_kinds(transport) == [
        ("write", ActivationKind.STEP),
        ("begin", ActivationKind.STEP),
    ]


@pytest.mark.asyncio
async def test_a_child_begun_in_a_written_step_records_the_steps_start_first(monkeypatch):
    # Far longer than the test: the start must go because of the child.
    monkeypatch.setattr(activation_module, "_LATE_BEGIN_SECONDS", 60)
    transport = WritesTransport()
    client = ActivationClient(transport)
    context, _ = workflow_context(transport, client=client)

    async def delegate():
        parent = context.activation.activation_id
        await client.begin(
            step_request(
                kind=ActivationKind.CHILD,
                stable_key="child:helper",
                parent_activation_id=parent,
                child=ChildActivationLinkage(
                    "child:helper", "child_1", "s", b"d" * 32, ChildJoinPolicy.REQUIRED
                ),
            )
        )
        return "done"

    assert await asyncio.wait_for(context.step("delegate", delegate), 5) == "done"
    start, child, finish = transport.calls
    assert start[0] == "write" and start[1].completed is None
    assert child[0] == "begin" and child[1].kind == ActivationKind.CHILD
    assert finish[0] == "write" and finish[1].completed is not None


@pytest.mark.asyncio
async def test_a_child_in_a_written_step_begins_the_step_classically_without_writes(monkeypatch):
    monkeypatch.setattr(activation_module, "_LATE_BEGIN_SECONDS", 60)
    transport = WritesTransport(
        lambda write, _index: ActivationWriteResult(outcome=ActivationWriteOutcome.UNSUPPORTED)
    )
    client = ActivationClient(transport)
    context, _ = workflow_context(transport, client=client)

    async def delegate():
        parent = context.activation.activation_id
        await client.begin(
            step_request(
                kind=ActivationKind.CHILD,
                stable_key="child:helper",
                parent_activation_id=parent,
            )
        )
        return "done"

    assert await asyncio.wait_for(context.step("delegate", delegate), 5) == "done"
    assert transport.kinds() == ["write", "begin", "begin", "complete"]
    step_begin, child_begin = transport.calls[1][1], transport.calls[2][1]
    assert step_begin.kind == ActivationKind.STEP
    assert child_begin.kind == ActivationKind.CHILD
    assert transport.calls[3][1]["fence_token"] == b"begin-fence"


def call_kinds(transport):
    """Each call with the activation kind it was for."""

    kinds = []
    for kind, call in transport.calls:
        if kind == "write":
            kinds.append((kind, call.request.kind))
        elif kind == "begin":
            kinds.append((kind, call.kind))
        else:
            kinds.append((kind, None))
    return kinds


def child_request(parent):
    return step_request(
        kind=ActivationKind.CHILD,
        stable_key="child:helper",
        parent_activation_id=parent,
        child=ChildActivationLinkage(
            "child:helper", "child_1", "s", b"d" * 32, ChildJoinPolicy.REQUIRED
        ),
    )


async def _delegate_then_save(context, client, transport):
    """A step that starts a child, then a second step of the invocation."""

    async def delegate():
        await client.begin(child_request(context.activation.activation_id))
        return "done"

    async def save():
        return "saved"

    assert await asyncio.wait_for(context.step("delegate", delegate), 5) == "done"
    assert await context.step("save", save) == "saved"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "late_answer, stops_writes",
    [
        (lambda write: decided(write, ActivationDecisionKind.EXECUTE, attempt=1), True),
        (
            lambda write: replace(
                written(write, ActivationWriteOutcome.REFUSED),
                error_code="INVALID_ARGUMENT",
                message="no",
            ),
            False,
        ),
        (lambda write: ActivationError(ActivationErrorCode.UNKNOWN_OUTCOME, "lost"), False),
    ],
    ids=["decided", "refused", "error"],
)
async def test_a_child_begins_after_a_classic_begin_when_the_late_begin_records_nothing(
    monkeypatch, late_answer, stops_writes
):
    monkeypatch.setattr(activation_module, "_LATE_BEGIN_SECONDS", 60)
    transport = WritesTransport(lambda write, index: late_answer(write) if index == 0 else None)
    client = ActivationClient(transport)
    context, _ = workflow_context(transport, client=client)

    await _delegate_then_save(context, client, transport)

    kinds = call_kinds(transport)
    # The late begin, then the step's classic begin before the child's, and
    # the step settled under that begin's fence.
    assert kinds[:4] == [
        ("write", ActivationKind.STEP),
        ("begin", ActivationKind.STEP),
        ("begin", ActivationKind.CHILD),
        ("complete", None),
    ]
    assert transport.calls[3][1]["fence_token"] == b"begin-fence"
    # DECIDED ends step writes for the invocation; a refusal or an error
    # affects only the step it answered.
    assert transport.kinds()[4:] == (["begin", "complete"] if stops_writes else ["write"])


@pytest.mark.asyncio
async def test_a_classic_begin_for_a_child_that_does_not_execute_is_not_kept(monkeypatch):
    monkeypatch.setattr(activation_module, "_LATE_BEGIN_SECONDS", 60)

    def replay_steps(request, decision):
        if request.kind == ActivationKind.STEP:
            return replace(
                decision,
                kind=ActivationDecisionKind.REPLAY,
                fence_token=b"",
                replay_output=b'"recorded"',
            )
        return None

    transport = WritesTransport(unsupported(), begin_answer=replay_steps)
    client = ActivationClient(transport)
    context, _ = workflow_context(transport, client=client)

    async def delegate():
        await client.begin(child_request(context.activation.activation_id))
        return "done"

    # The child's begin went ahead and the runtime decided it; the step's own
    # outcome gets the same REPLAY decision.
    assert await asyncio.wait_for(context.step("delegate", delegate), 5) == "recorded"
    assert call_kinds(transport) == [
        ("write", ActivationKind.STEP),
        ("begin", ActivationKind.STEP),
        ("begin", ActivationKind.CHILD),
        ("begin", ActivationKind.STEP),
    ]


@pytest.mark.asyncio
async def test_a_model_call_in_a_written_step_does_not_record_the_steps_start(monkeypatch):
    monkeypatch.setattr(activation_module, "_LATE_BEGIN_SECONDS", 60)
    transport = WritesTransport()
    client = ActivationClient(transport)
    context, _ = workflow_context(transport, client=client)

    async def ask():
        await client.begin(
            step_request(
                kind=ActivationKind.MODEL,
                stable_key="model:ask",
                parent_activation_id=context.activation.activation_id,
                model_bounds=ModelCallBounds("openai", "openai/gpt", 0, 10),
            )
        )
        return "answer"

    assert await context.step("ask", ask) == "answer"
    begin, finish = transport.calls
    assert begin[0] == "begin" and begin[1].kind == ActivationKind.MODEL
    assert finish[0] == "write" and finish[1].completed is not None


# --- The native boundary --------------------------------------------------


class NativeWriteResult:
    def __init__(self, **fields):
        self.outcome = "WRITTEN"
        self.activation_id = "activation-1"
        self.attempt = 1
        self.accepted_journal_offset = 40
        self.status = "COMPLETED"
        self.fence_token = []
        self.decision = None
        self.error_code = ""
        self.message = ""
        self.maybe_written = False
        self.__dict__.update(fields)


class NativeDecision:
    def __init__(self, **fields):
        self.kind = "REPLAY"
        self.activation_id = "activation-1"
        self.attempt = 1
        self.accepted_journal_offset = 9
        self.fence_token = []
        self.replay_output = b"42"
        self.message = ""
        self.__dict__.update(fields)


class NativeWriter:
    def __init__(self, result):
        self.result = result
        self.calls = []

    async def write_activation(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


@pytest.mark.asyncio
async def test_the_native_transport_sends_the_write_and_reads_its_answer():
    native = NativeWriter(NativeWriteResult())
    transport = NativeActivationTransport(native)
    request = step_request(display_name="load", input_data=b"{}")
    result = await transport.write(
        ActivationWrite(
            request,
            2,
            1_700_000_000_000,
            completed=ActivationWriteCompletion(b"42", ActivationUsage(latency_ms=12)),
        )
    )

    assert result.outcome is ActivationWriteOutcome.WRITTEN
    assert result.accepted_journal_offset == 40
    [(args, kwargs)] = native.calls
    assert args[0:2] == ("project-1", "run-1")
    assert args[3] == int(ActivationKind.STEP)
    assert args[14:16] == (2, 1_700_000_000_000)
    output, digest, usage, evidence = kwargs["completed"]
    assert bytes(output) == b"42"
    assert bytes(digest) == hashlib.sha256(b"42").digest()
    assert usage[3] == 12
    assert evidence == []
    assert "failed" not in kwargs


@pytest.mark.asyncio
async def test_the_native_transport_reads_a_decision_and_an_unknown_outcome():
    transport = NativeActivationTransport(
        NativeWriter(NativeWriteResult(outcome="DECIDED", decision=NativeDecision()))
    )
    result = await transport.write(ActivationWrite(step_request(), 1, 0))
    assert result.outcome is ActivationWriteOutcome.DECIDED
    assert result.decision.kind is ActivationDecisionKind.REPLAY
    assert result.decision.replay_output == b"42"

    transport = NativeActivationTransport(NativeWriter(NativeWriteResult(outcome="SOMETHING_NEW")))
    result = await transport.write(ActivationWrite(step_request(), 1, 0))
    assert result.outcome is ActivationWriteOutcome.UNSPECIFIED


@pytest.mark.asyncio
async def test_the_native_transport_maps_a_write_error_to_an_activation_error():
    class Failing:
        async def write_activation(self, *args, **kwargs):
            raise RuntimeError(
                'AGNT5_ACTIVATION_ERROR:{"code":"UNKNOWN_OUTCOME","message":"stopped",'
                '"activationId":"","attempt":1}'
            )

    with pytest.raises(ActivationError) as caught:
        await NativeActivationTransport(Failing()).write(ActivationWrite(step_request(), 1, 0))
    assert caught.value.code is ActivationErrorCode.UNKNOWN_OUTCOME


@pytest.mark.asyncio
async def test_an_unknown_outcome_from_the_queue_keeps_its_detail():
    # sdk-core names the run, the step, the attempts, the last cause and
    # whether the write may have been recorded; Python passes it on whole.
    detail = (
        "WriteActivations did not settle step `step:load:0` of run `run-1` after 20 "
        "attempts (last cause: RETRY: no leader); it may have been written: yes"
    )

    class GivingUp:
        async def write_activation(self, *args, **kwargs):
            raise RuntimeError(
                "AGNT5_ACTIVATION_ERROR:"
                + json.dumps(
                    {"code": "UNKNOWN_OUTCOME", "message": detail, "activationId": "", "attempt": 1}
                )
            )

    with pytest.raises(ActivationError) as caught:
        await NativeActivationTransport(GivingUp()).write(ActivationWrite(step_request(), 1, 0))
    assert caught.value.code is ActivationErrorCode.UNKNOWN_OUTCOME
    assert detail in str(caught.value)


@pytest.mark.asyncio
async def test_the_native_transport_reads_maybe_written():
    transport = NativeActivationTransport(
        NativeWriter(NativeWriteResult(outcome="UNSUPPORTED", maybe_written=True))
    )
    result = await transport.write(ActivationWrite(step_request(), 1, 0))
    assert result.outcome is ActivationWriteOutcome.UNSUPPORTED
    assert result.maybe_written is True


def _bridge_probe():
    """The native bridge's argument mapping, from the extension's
    ``bridge-probe`` build. CI builds it; the published wheels leave it out,
    so a local build without it skips these tests."""

    describe = getattr(_core, "_describe_activation_write", None)
    if describe is None:
        if os.environ.get("CI"):
            pytest.fail("CI must build the extension with --features bridge-probe")
        pytest.skip("the extension was built without the bridge-probe feature")
    return describe


class DescribingNative:
    """The compiled bridge's own conversion behind ``write_activation``: it
    records the fields of the write it would send."""

    def __init__(self):
        self.described = []
        self._describe = _bridge_probe()

    async def write_activation(self, *args, **kwargs):
        self.described.append(json.loads(self._describe(*args, **kwargs)))
        return NativeWriteResult()


def distinct_request():
    # Every field distinct, so an argument in the wrong place shows.
    return BeginActivationRequest(
        project_id="project-a",
        run_id="run-b",
        parent_activation_id="parent-c",
        kind=ActivationKind.STEP,
        stable_key="step:d:0",
        input_digest=b"\x01" * 32,
        definition_digest=b"\x02" * 32,
        recovery_policy=ActivationRecoveryPolicy.IDEMPOTENT_RETRY,
        worker_session_id="session-e",
        run_authority=b"run-authority-f",
        lease_authority=b"lease-authority-g",
        display_name="display-h",
        input_data=b'{"i":1}',
        display_parent_correlation_id="correlation-j",
    )


@pytest.mark.asyncio
async def test_every_write_argument_lands_in_its_field_across_the_native_bridge():
    native = DescribingNative()
    request = distinct_request()
    await NativeActivationTransport(native).write(
        ActivationWrite(
            request,
            7,
            1_700_000_000_123,
            completed=ActivationWriteCompletion(
                b'"out"',
                ActivationUsage(
                    tokens_in=11,
                    tokens_out=12,
                    cost_usd=0.5,
                    latency_ms=13,
                    provider="provider-k",
                    model="model-l",
                    cached_tokens=14,
                ),
                evidence=(ActivationEvidence("kind-m", b"payload-n", b"\x03" * 32),),
            ),
        )
    )
    [described] = native.described
    begin = described["begin"]
    assert begin == {
        "project_id": "project-a",
        "run_id": "run-b",
        "parent_activation_id": "parent-c",
        "kind": int(ActivationKind.STEP),
        "stable_key": "step:d:0",
        "input_digest": list(b"\x01" * 32),
        "definition_digest": list(b"\x02" * 32),
        "recovery_policy": int(ActivationRecoveryPolicy.IDEMPOTENT_RETRY),
        "worker_session_id": "session-e",
        "run_authority": list(b"run-authority-f"),
        "lease_authority": list(b"lease-authority-g"),
        "display_name": "display-h",
        "input_data": list(b'{"i":1}'),
        "display_parent_correlation_id": "correlation-j",
    }
    assert described["scope"] == {
        "worker_session_id": "session-e",
        "project_id": "project-a",
        "run_id": "run-b",
        "run_authority": list(b"run-authority-f"),
        "lease_authority": list(b"lease-authority-g"),
    }
    assert described["attempt"] == 7
    assert described["started_at_ms"] == 1_700_000_000_123
    completed = described["outcome"]["completed"]
    assert completed["output"] == list(b'"out"')
    assert completed["output_digest"] == list(hashlib.sha256(b'"out"').digest())
    assert completed["usage"] == {
        "tokens_in": 11,
        "tokens_out": 12,
        "cost_usd": 0.5,
        "latency_ms": 13,
        "provider": "provider-k",
        "model": "model-l",
        "cached_tokens": 14,
    }
    assert completed["evidence"] == [
        {"evidence_type": "kind-m", "payload": list(b"payload-n"), "sha256": list(b"\x03" * 32)}
    ]


@pytest.mark.asyncio
async def test_a_failed_write_and_a_late_begin_cross_the_native_bridge_whole():
    native = DescribingNative()
    transport = NativeActivationTransport(native)
    request = distinct_request()
    await transport.write(
        ActivationWrite(
            request,
            2,
            5,
            failed=ActivationWriteFailure(
                error_code="STEP_FAILED",
                error_data=b'{"message":"boom"}',
                retryable=True,
                latency_ms=21,
                evidence=(ActivationEvidence("kind-o", b"payload-p", b"\x04" * 32),),
                usage=ActivationUsage(tokens_in=1, tokens_out=2, cost_usd=0.25, latency_ms=21),
            ),
        )
    )
    await transport.write(ActivationWrite(request, 3, 6))
    failed_write, late_begin = native.described
    failed = failed_write["outcome"]["failed"]
    assert failed["error_code"] == "STEP_FAILED"
    assert failed["error_data"] == list(b'{"message":"boom"}')
    assert failed["retryable"] is True
    assert failed["latency_ms"] == 21
    assert failed["evidence"] == [
        {"evidence_type": "kind-o", "payload": list(b"payload-p"), "sha256": list(b"\x04" * 32)}
    ]
    assert failed["usage"]["tokens_in"] == 1
    assert failed["usage"]["tokens_out"] == 2
    assert failed["usage"]["cost_usd"] == 0.25
    assert failed["usage"]["latency_ms"] == 21
    # A step's error is recorded with an unknown external outcome.
    assert failed["external_outcome_certainty"] != 0
    assert (failed_write["attempt"], failed_write["started_at_ms"]) == (2, 5)
    # A late begin carries no outcome.
    assert late_begin["outcome"] is None
    assert (late_begin["attempt"], late_begin["started_at_ms"]) == (3, 6)
    assert late_begin["begin"] == failed_write["begin"]


def test_the_native_bridge_refuses_a_write_with_two_outcomes():
    describe = _bridge_probe()
    usage = (0, 0, 0.0, 0, "", "", 0, 0)
    with pytest.raises(RuntimeError, match="one outcome"):
        describe(
            "p",
            "r",
            "",
            1,
            "k",
            [],
            [],
            0,
            "s",
            [],
            [],
            "",
            [],
            "",
            1,
            0,
            completed=([], [], usage, []),
            failed=("E", [], False, 0, [], None),
        )
