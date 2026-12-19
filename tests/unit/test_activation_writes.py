"""One write per ordinary step, and the classic calls it falls back to."""

import asyncio
import base64
import hashlib
import json
from dataclasses import replace

import pytest

from agnt5 import activation as activation_module
from agnt5.activation import (
    ActivationClient,
    ActivationCompletionReceipt,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationFailureReceipt,
    ActivationKind,
    ActivationRecoveryPolicy,
    ActivationUsage,
    ActivationWrite,
    ActivationWriteCompletion,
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


@pytest.fixture(autouse=True)
def fast_resends(monkeypatch):
    monkeypatch.setattr(activation_module, "_WRITE_RESEND_BACKOFF_SECONDS", 0)


def step_id(key, run_id="run-1", parent=""):
    return activation_id("project-1", run_id, parent, ActivationKind.STEP, key)


class WritesTransport:
    """A runtime that takes step writes. ``answer`` decides each write;
    by default every write is WRITTEN, as for a step with nothing recorded."""

    def __init__(self, answer=None):
        self.calls = []
        self.answer = answer or (lambda write, index: None)

    def kinds(self):
        return [call[0] for call in self.calls]

    def writes(self):
        return [call[1] for call in self.calls if call[0] == "write"]

    async def begin(self, request):
        self.calls.append(("begin", request))
        return ActivationDecision(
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
        answer = self.answer(write, len(self.writes()) - 1)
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

    async def load():
        return 1

    with pytest.raises(ActivationError) as caught:
        await context.step("load", load)
    assert caught.value.code is ActivationErrorCode.CONTENDED
    assert transport.kinds() == ["write"]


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

    async def load():
        return 1

    with pytest.raises(ActivationError) as caught:
        await context.step("load", load)
    assert caught.value.code is ActivationErrorCode.STALE_AUTHORITY
    assert "the lease is gone" in str(caught.value)
    assert transport.kinds() == ["write"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome", [ActivationWriteOutcome.RETRY, ActivationWriteOutcome.NOT_ATTEMPTED]
)
async def test_an_undecided_write_is_sent_again_unchanged(outcome):
    transport = WritesTransport(lambda write, index: written(write, outcome) if index < 2 else None)
    context, _ = workflow_context(transport)

    async def load():
        return 1

    assert await context.step("load", load) == 1
    writes = transport.writes()
    assert len(writes) == 3
    assert writes[0] == writes[1] == writes[2]


@pytest.mark.asyncio
async def test_a_write_that_never_settles_is_an_unknown_outcome():
    transport = WritesTransport(
        lambda write, _index: replace(
            written(write, ActivationWriteOutcome.RETRY), message="partition has no leader"
        )
    )
    context, _ = workflow_context(transport)

    async def load():
        return 1

    with pytest.raises(ActivationError) as caught:
        await context.step("load", load)
    assert caught.value.code is ActivationErrorCode.UNKNOWN_OUTCOME
    assert "partition has no leader" in str(caught.value)
    assert len(transport.writes()) == activation_module._WRITE_RESEND_ATTEMPTS
    assert "begin" not in transport.kinds()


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
    monkeypatch.setattr(activation_module, "_LATE_BEGIN_SECONDS", 0.01)
    transport = WritesTransport()
    context, _ = workflow_context(transport)

    async def load():
        await asyncio.sleep(0.1)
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
async def test_a_short_step_sends_no_late_begin():
    transport = WritesTransport()
    context, _ = workflow_context(transport)

    async def load():
        return 3

    assert await context.step("load", load) == 3
    await asyncio.sleep(0)
    assert len(transport.writes()) == 1


@pytest.mark.asyncio
async def test_a_started_step_is_settled_under_its_fence_when_writes_turn_off(monkeypatch):
    monkeypatch.setattr(activation_module, "_LATE_BEGIN_SECONDS", 0.01)
    transport = WritesTransport(
        lambda write, index: ActivationWriteResult(outcome=ActivationWriteOutcome.UNSUPPORTED)
        if index == 1
        else None
    )
    context, _ = workflow_context(transport)

    async def load():
        await asyncio.sleep(0.1)
        return 3

    assert await context.step("load", load) == 3
    # A begin would answer WAIT for a step active under this attempt.
    assert transport.kinds() == ["write", "write", "complete"]
    complete = transport.calls[2][1]
    assert complete["fence_token"] == b"late-fence"
    assert complete["attempt"] == 1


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
