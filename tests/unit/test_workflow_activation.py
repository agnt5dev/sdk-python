import asyncio
import base64
import json

import pytest
from pydantic import BaseModel

from agnt5.activation import (
    ActivationClient,
    ActivationCompletionReceipt,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationFailureReceipt,
    ActivationKind,
    ActivationRecoveryPolicy,
    activation_id,
)
from agnt5.events import Completed, Started
from agnt5.exceptions import (
    ActivationError,
    ActivationErrorCode,
    DurableSleepSuspension,
    WaitingForUserInputException,
)
from agnt5.function import FunctionContext, FunctionRegistry, function
from agnt5.lm import GenerateRequest, GenerateResponse, LMClient
from agnt5.lm.events import LMCompleted, LMContentBlockDelta
from agnt5.workflow import WorkflowContext, WorkflowEntity, WorkflowState


@pytest.fixture(autouse=True)
def clear_function_registry():
    FunctionRegistry.clear()
    yield
    FunctionRegistry.clear()


class WorkflowActivationTransport:
    def __init__(self):
        self.begin_requests = []
        self.complete_requests = []
        self.fail_requests = []
        self.replay_output = None
        self.complete_error = None

    async def begin(self, request):
        self.begin_requests.append(request)
        return ActivationDecision(
            kind=(
                ActivationDecisionKind.REPLAY
                if self.replay_output is not None
                else ActivationDecisionKind.EXECUTE
            ),
            activation_id=activation_id(
                request.project_id,
                request.run_id,
                request.parent_activation_id,
                request.kind,
                request.stable_key,
            ),
            attempt=1,
            accepted_journal_offset=11,
            fence_token=b"fence-1" if self.replay_output is None else b"",
            replay_output=self.replay_output,
        )

    async def complete(self, **request):
        self.complete_requests.append(request)
        if self.complete_error is not None:
            raise self.complete_error
        return ActivationCompletionReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=12,
        )

    async def fail(self, **request):
        self.fail_requests.append(request)
        return ActivationFailureReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=12,
            status="FAILED",
        )


def activation_context(transport, *, worker=None, run_id="run-1", trace_metadata=None):
    entity = WorkflowEntity(run_id=run_id, component_name="workflow")
    context = WorkflowContext(
        workflow_entity=entity,
        run_id=run_id,
        worker=worker,
        activation_client=ActivationClient(transport),
        trace_metadata={
            "project_id": "project-1",
            "worker_session_id": "session-1",
            "lease_id": "lease-1",
            "activation_artifact_sha256": base64.b64encode(b"a" * 32).decode(),
            "activation_definition_version": "v1",
            "activation_definition_config": '["object",[]]',
            "component_name": "workflow",
            **(trace_metadata or {}),
        },
    )
    events = []
    if worker is None:
        context.emit = events.append

        async def capture_checkpoint(event):
            events.append(event)

        context._emit_checkpoint_async = capture_checkpoint
    return context, entity, events


def durable_sleep_context(transport):
    context, entity, events = activation_context(transport)
    context._trace_metadata["durable_suspension_v1"] = "true"
    return context, entity, events


@pytest.mark.parametrize("hook_error", [None, asyncio.CancelledError, BaseException])
async def test_payload_capture_does_not_change_durable_completion_or_replay(monkeypatch, hook_error):
    from agnt5._capture import SpanPayloadPolicy
    from agnt5._serialization import serialize

    monkeypatch.setenv("AGNT5_CAPTURE_CONTENT_MODE", "full")
    payload = {"message": "private message", "bot_token": "synthetic-bot-secret"}
    transport = WorkflowActivationTransport()
    context, entity, _events = activation_context(transport)
    calls = []

    def redact(value):
        calls.append(value)
        value.clear()
        if hook_error is not None:
            raise hook_error("synthetic-hook-secret")
        return {"message": "application redacted"}

    context._span_payload_policy = SpanPayloadPolicy(redact)

    @function
    async def echo(ctx, payload: dict) -> dict:
        return payload

    assert await context.step(echo, payload=payload) == payload
    assert len(calls) == 2
    committed = transport.complete_requests[0]["output"]
    assert committed == serialize(payload)
    assert payload["message"] == "private message"
    assert list(entity._completed_steps.values()) == [payload]

    transport.replay_output = committed
    replay, _entity, _events = activation_context(transport)
    replay._span_payload_policy = SpanPayloadPolicy(redact)
    assert await replay.step(echo, payload=payload) == payload
    assert len(calls) == 2
    assert len(transport.complete_requests) == 1


@pytest.mark.asyncio
async def test_durable_sleep_yields_typed_timer_authority_without_local_wait():
    transport = WorkflowActivationTransport()
    context, entity, _events = durable_sleep_context(transport)

    with pytest.raises(DurableSleepSuspension) as caught:
        await context.sleep(2.5, name="backoff")

    suspension = caught.value
    assert suspension.timer_key == "sleep:backoff"
    assert suspension.delay_ms == 2500
    assert suspension.attempt == 1
    assert suspension.fence_token == b"fence-1"
    assert len(suspension.input_digest) == 32
    assert len(suspension.definition_digest) == 32
    assert not entity.has_completed_step("sleep:backoff")
    assert transport.begin_requests[0].kind is ActivationKind.TIMER
    assert transport.begin_requests[0].display_name == "sleep:backoff"
    assert json.loads(transport.begin_requests[0].input_data) == {
        "delay_ms": 2500,
        "timer_key": "sleep:backoff",
    }
    assert transport.complete_requests == []


@pytest.mark.asyncio
async def test_durable_sleep_serializes_typed_completed_step_outputs():
    class TypedOutput(BaseModel):
        value: int

    transport = WorkflowActivationTransport()
    context, entity, _events = durable_sleep_context(transport)
    entity.record_step_completion(
        "step:typed:0",
        "typed",
        {"value": 42},
        TypedOutput(value=42),
    )

    with pytest.raises(DurableSleepSuspension) as caught:
        await context.sleep(1, name="backoff")

    continuation = json.loads(caught.value.continuation)
    assert continuation["completed_steps"]["step:typed:0"] == {"value": 42}


@pytest.mark.asyncio
async def test_durable_sleep_resume_completes_only_matching_timer_activation():
    transport = WorkflowActivationTransport()
    context, entity, _events = durable_sleep_context(transport)
    context._trace_metadata.update(
        {
            "timer_key": "sleep:backoff",
            "activation_id": activation_id(
                "project-1",
                "run-1",
                "",
                ActivationKind.TIMER,
                "sleep:backoff",
            ),
        }
    )

    await context.sleep(2.5, name="backoff")

    assert entity.has_completed_step("sleep:backoff")
    assert transport.begin_requests == []


@pytest.mark.asyncio
async def test_durable_sleep_replay_skips_an_earlier_completed_timer():
    transport = WorkflowActivationTransport()
    context, entity, _events = durable_sleep_context(transport)
    entity.record_step_completion(
        "sleep:first",
        "sleep",
        {"delay_ms": 1000, "timer_key": "sleep:first"},
        None,
    )
    context._trace_metadata.update(
        {
            "timer_key": "sleep:second",
            "activation_id": activation_id(
                "project-1",
                "run-1",
                "",
                ActivationKind.TIMER,
                "sleep:second",
            ),
        }
    )

    await context.sleep(1, name="first")
    await context.sleep(1, name="second")

    assert entity.has_completed_step("sleep:first")
    assert entity.has_completed_step("sleep:second")
    assert transport.begin_requests == []


@pytest.mark.asyncio
async def test_sleep_zero_is_noop_and_negative_is_rejected():
    transport = WorkflowActivationTransport()
    context, _entity, _events = durable_sleep_context(transport)

    await context.sleep(0, name="noop")
    with pytest.raises(ValueError, match="negative"):
        await context.sleep(-1, name="invalid")

    assert transport.begin_requests == []


@pytest.mark.asyncio
async def test_checkpoint_form_uses_activation_and_memoizes_only_after_ack():
    transport = WorkflowActivationTransport()
    context, entity, events = activation_context(transport)
    executed = False

    async def load():
        nonlocal executed
        executed = True
        assert len(transport.begin_requests) == 1
        assert not entity.has_completed_step("step:load:0")
        return {"value": 42}

    result = await context.step("load", load)

    assert executed
    assert result == {"value": 42}
    assert transport.begin_requests[0].stable_key == "step:load:0"
    assert len(transport.complete_requests) == 1
    assert entity.get_completed_step("step:load:0") == {"value": 42}
    # The activation is the step boundary record: nothing decorative is emitted.
    assert events == []
    assert transport.begin_requests[0].display_name == "load"
    assert json.loads(transport.begin_requests[0].input_data) == {
        "step_name": "load",
        "handler_name": "checkpoint",
        "input": {"args": [], "kwargs": {}},
    }
    assert transport.complete_requests[0]["usage"].latency_ms >= 0
    assert context._step_event_stack == []
    assert context.activation is None


@pytest.mark.asyncio
async def test_checkpoint_form_replays_without_executing_user_code():
    transport = WorkflowActivationTransport()
    transport.replay_output = b'{"cached":true}'
    context, entity, events = activation_context(transport)

    async def must_not_run():
        raise AssertionError("user code ran on REPLAY")

    result = await context.step("load", must_not_run)

    assert result == {"cached": True}
    assert transport.complete_requests == []
    assert entity.get_completed_step("step:load:0") == {"cached": True}
    assert events == []
    assert transport.begin_requests[0].display_name == "load"
    assert context._step_event_stack == []


@pytest.mark.asyncio
async def test_checkpoint_form_does_not_return_or_memoize_when_completion_ack_is_lost():
    transport = WorkflowActivationTransport()
    transport.complete_error = ActivationError(
        ActivationErrorCode.UNKNOWN_OUTCOME,
        "completion acknowledgement was lost",
    )
    context, entity, events = activation_context(transport)

    with pytest.raises(ActivationError) as caught:
        await context.step("load", lambda: "value")

    assert caught.value.code is ActivationErrorCode.UNKNOWN_OUTCOME
    assert not entity.has_completed_step("step:load:0")
    assert events == []
    assert context._step_event_stack == []
    assert context.activation is None


@pytest.mark.asyncio
async def test_checkpoint_form_waits_for_failure_receipt_before_raising_user_error():
    transport = WorkflowActivationTransport()
    context, entity, events = activation_context(transport)

    async def fail():
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        await context.step("load", fail)

    assert len(transport.fail_requests) == 1
    assert transport.fail_requests[0]["external_outcome_certainty"] == "UNKNOWN"
    assert transport.fail_requests[0]["latency_ms"] >= 0
    assert not entity.has_completed_step("step:load:0")
    assert events == []
    assert context._step_event_stack == []


@pytest.mark.asyncio
async def test_function_form_uses_same_activation_boundary_and_explicit_key():
    transport = WorkflowActivationTransport()
    context, entity, events = activation_context(transport)
    executed = False

    observed = {}

    @function
    async def load(ctx: FunctionContext, item: str):
        nonlocal executed
        executed = True
        assert ctx._trace_metadata["project_id"] == "project-1"
        assert not entity.has_completed_step("step:load:item-42")
        observed["activation"] = context.activation
        observed["stack"] = list(context._step_event_stack)
        return {"item": item}

    result = await context.step(load, "record", key="item-42")

    assert executed
    assert result == {"item": "record"}
    assert transport.begin_requests[0].stable_key == "step:load:item-42"
    assert transport.begin_requests[0].display_name == "load_0"
    assert json.loads(transport.begin_requests[0].input_data) == {
        "step_name": "load_0",
        "handler_name": "load",
        "input": {"args": ["record"], "kwargs": {}},
    }
    assert entity.get_completed_step("step:load:item-42") == {"item": "record"}
    # Only the nested function.* pair is emitted; it parents to the activation.
    step_activation_id = activation_id(
        "project-1", "run-1", "", ActivationKind.STEP, "step:load:item-42"
    )
    assert [type(event) for event in events] == [Started, Completed]
    assert all(event.component_type.value == "function" for event in events)
    assert all(event.parent_correlation_id == step_activation_id for event in events)
    assert events[0].correlation_id == events[1].correlation_id
    assert observed["activation"] is not None
    assert observed["activation"].activation_id == step_activation_id
    assert observed["stack"] == [step_activation_id]
    assert context._step_event_stack == []
    assert context.activation is None


@pytest.mark.asyncio
async def test_parallel_durable_steps_keep_task_local_event_stacks():
    transport = WorkflowActivationTransport()
    context, _entity, _events = activation_context(transport)
    second_admitted = asyncio.Event()
    first_completed = asyncio.Event()
    first_activation_id = activation_id(
        "project-1", "run-1", "", ActivationKind.STEP, "step:first:0"
    )
    second_activation_id = activation_id(
        "project-1", "run-1", "", ActivationKind.STEP, "step:second:1"
    )
    original_complete = transport.complete

    async def complete_in_order(**request):
        receipt = await original_complete(**request)
        if request["activation_id"] == first_activation_id:
            first_completed.set()
        return receipt

    transport.complete = complete_in_order
    observed_stacks = {}

    async def first():
        await second_admitted.wait()
        observed_stacks["first"] = list(context._step_event_stack)
        return "first"

    async def second():
        second_admitted.set()
        await first_completed.wait()
        observed_stacks["second"] = list(context._step_event_stack)
        return "second"

    results = await context.parallel(
        context.step("first", first),
        context.step("second", second),
    )

    assert results == ["first", "second"]
    assert observed_stacks == {
        "first": [first_activation_id],
        "second": [second_activation_id],
    }
    assert context._step_event_stack == []


@pytest.mark.asyncio
async def test_function_form_propagates_activation_client_to_nested_model_call():
    transport = WorkflowActivationTransport()
    context, _entity, _events = activation_context(transport)

    @function
    async def load(ctx: FunctionContext):
        client = LMClient(provider="openai")

        async def generate(request: GenerateRequest) -> GenerateResponse:
            del request
            return GenerateResponse(text="nested durable result")

        client.generate = generate
        return await client._generate_durable(
            GenerateRequest(model="openai/gpt-4o-mini"),
            ctx,
        )

    result = await context.step(load)

    assert result.text == "nested durable result"
    assert [request.kind for request in transport.begin_requests] == [
        ActivationKind.STEP,
        ActivationKind.MODEL,
    ]
    step_request, model_request = transport.begin_requests
    assert model_request.parent_activation_id == activation_id(
        step_request.project_id,
        step_request.run_id,
        step_request.parent_activation_id,
        step_request.kind,
        step_request.stable_key,
    )
    assert model_request.display_name == "openai/gpt-4o-mini"


@pytest.mark.asyncio
async def test_function_form_replay_skips_registered_function():
    transport = WorkflowActivationTransport()
    transport.replay_output = b'{"cached":true}'
    context, entity, events = activation_context(transport)

    @function
    async def load(_ctx: FunctionContext):
        raise AssertionError("registered function ran on REPLAY")

    result = await context.step(load)

    assert result == {"cached": True}
    assert entity.get_completed_step("step:load:0") == {"cached": True}
    assert events == []


@pytest.mark.asyncio
async def test_keyed_steps_gathered_replace_batch_on_the_activation_path():
    """The fan-out that replaces ctx.batch() gives each item its own stable key."""
    transport = WorkflowActivationTransport()
    context, entity, _events = activation_context(transport)
    items = [{"x": 1}, {"x": 2}, {"x": 3}]

    @function
    async def double(x: int) -> int:
        return x * 2

    results = await asyncio.gather(
        *(context.step(double, **item, key=f"item-{i}") for i, item in enumerate(items))
    )

    assert results == [2, 4, 6]
    assert sorted(request.stable_key for request in transport.begin_requests) == [
        "step:double:item-0",
        "step:double:item-1",
        "step:double:item-2",
    ]
    assert [entity.get_completed_step(f"step:double:item-{i}") for i in range(3)] == [2, 4, 6]


@pytest.mark.asyncio
async def test_function_form_does_not_memoize_when_completion_ack_is_lost():
    transport = WorkflowActivationTransport()
    transport.complete_error = ActivationError(
        ActivationErrorCode.UNKNOWN_OUTCOME,
        "completion acknowledgement was lost",
    )
    context, entity, events = activation_context(transport)

    @function
    async def load(_ctx: FunctionContext):
        return "value"

    with pytest.raises(ActivationError) as caught:
        await context.step(load)

    assert caught.value.code is ActivationErrorCode.UNKNOWN_OUTCOME
    assert not entity.has_completed_step("step:load:0")
    assert [type(event) for event in events] == [Started, Completed]
    assert all(event.component_type.value == "function" for event in events)
    assert context._step_event_stack == []


@pytest.mark.asyncio
async def test_sibling_agents_on_same_model_have_distinct_durable_activations(monkeypatch, fake_rust_lm):

    from agnt5.agent import Agent

    transport = WorkflowActivationTransport()
    context, _entity, _events = activation_context(transport)
    context._trace_metadata["durable_activation_v1"] = "true"
    seen = {}
    original_begin = transport.begin

    async def reject_collisions(request):
        identity = (request.parent_activation_id, request.kind, request.stable_key)
        if identity in seen and seen[identity] != request.input_digest:
            raise ActivationError(
                ActivationErrorCode.NON_DETERMINISTIC_REPLAY,
                "stable activation key was reused with different durable semantics",
            )
        seen[identity] = request.input_digest
        return await original_begin(request)

    transport.begin = reject_collisions

    async def generate(**kwargs):
        return GenerateResponse(text="done")

    def init(self, *args, **kwargs):
        self._provider = "openai"
        self._default_model = None
        self._rust_lm = fake_rust_lm(generate)

    monkeypatch.setattr(LMClient, "__init__", init)
    monkeypatch.setattr(LMClient, "_convert_response", lambda self, response: response)

    for name in ("context_builder", "code_reviewer"):
        agent = Agent(
            name=name,
            model="openai/gpt-4.1-mini",
            instructions=name,
            before_model_callback=lambda ctx, request: None,
        )
        await agent.run(f"Perform {name}", context=context)

    requests = [r for r in transport.begin_requests if r.kind is ActivationKind.MODEL]
    assert len(requests) == 2
    assert [r.stable_key for r in requests] == [
        "model:openai/gpt-4.1-mini:0",
        "model:openai/gpt-4.1-mini:1",
    ]


@pytest.mark.asyncio
async def test_model_keys_do_not_shift_when_an_earlier_parent_is_replayed():
    async def execute(skip_first):
        transport = WorkflowActivationTransport()
        context, _entity, _events = activation_context(transport)
        keys = {}

        async def allocate(name):
            keys[name] = context.allocate_activation_key("model", "shared-model")

        if not skip_first:
            await context.step("first", lambda: allocate("first"))
        await context.step("second", lambda: allocate("second"))
        return keys

    initial = await execute(False)
    resumed = await execute(True)
    assert initial["first"] == initial["second"] == resumed["second"] == "model:shared-model:0"


def test_agent_allocation_state_is_fresh_for_a_new_invocation():
    from agnt5.agent.context import AgentContext

    first, _entity, _events = activation_context(WorkflowActivationTransport())
    replay, _entity, _events = activation_context(WorkflowActivationTransport())
    for owner in (first, replay):
        child = AgentContext(run_id=owner.run_id, agent_name="one", parent_context=owner)
        sibling = AgentContext(run_id=owner.run_id, agent_name="two", parent_context=owner)
        assert child.allocate_activation_key("tool", "shared") == "tool:shared:0"
        assert sibling.allocate_activation_key("tool", "shared") == "tool:shared:1"


@pytest.mark.asyncio
@pytest.mark.parametrize("managed", [False, True])
async def test_registered_step_retries_until_success(managed):
    class RetryTransport(WorkflowActivationTransport):
        async def begin(self, request):
            decision = await super().begin(request)
            from dataclasses import replace

            return replace(decision, attempt=len(self.fail_requests) + 1)

        async def fail(self, **request):
            receipt = await super().fail(**request)
            from dataclasses import replace

            return replace(receipt, status="RETRY_READY" if request["retryable"] else "FAILED")

    transport = RetryTransport()
    context, _, _ = activation_context(transport)
    if not managed:
        context._activation_client = None
    attempts = []

    @function(name="retry_step", retries={"max_attempts": 3, "initial_interval_ms": 0})
    async def flaky(ctx):
        attempts.append(ctx.attempt)
        if len(attempts) < 3:
            raise ValueError("temporary")
        return 42

    assert await context.step(flaky, key="once") == 42
    assert attempts == [0, 1, 2]
    if managed:
        assert [request["retryable"] for request in transport.fail_requests] == [True, True]
        assert {request.stable_key for request in transport.begin_requests} == {
            "step:retry_step:once"
        }
        assert len(transport.complete_requests) == 1
    else:
        assert attempts == [0, 1, 2]


@pytest.mark.asyncio
async def test_retry_exhaustion_preserves_exception_and_marks_final_attempt_nonretryable():
    from dataclasses import replace

    class RetryTransport(WorkflowActivationTransport):
        async def begin(self, request):
            return replace(await super().begin(request), attempt=len(self.fail_requests) + 1)

        async def fail(self, **request):
            return replace(
                await super().fail(**request),
                status="RETRY_READY" if request["retryable"] else "FAILED",
            )

    transport = RetryTransport()
    context, _, _ = activation_context(transport)
    error = ValueError("permanent")

    @function(name="always_fails", retries={"max_attempts": 2, "initial_interval_ms": 0})
    async def failing(ctx):
        raise error

    with pytest.raises(ValueError) as caught:
        await context.step(failing)
    assert caught.value is error
    assert [request["retryable"] for request in transport.fail_requests] == [True, False]
    assert not transport.complete_requests


@pytest.mark.asyncio
@pytest.mark.parametrize("managed", [False, True])
async def test_registered_step_does_not_retry_a_tool_that_cannot_pause(managed):
    """It fails the same way every attempt, and a retry reruns the work before it."""
    from dataclasses import replace

    from agnt5.exceptions import ToolCannotPauseError

    class RetryTransport(WorkflowActivationTransport):
        async def begin(self, request):
            return replace(await super().begin(request), attempt=len(self.fail_requests) + 1)

        async def fail(self, **request):
            return replace(
                await super().fail(**request),
                status="RETRY_READY" if request["retryable"] else "FAILED",
            )

    transport = RetryTransport()
    context, _, _ = activation_context(transport)
    if not managed:
        context._activation_client = None
    attempts = []

    @function(name="asks_a_person", retries={"max_attempts": 3, "initial_interval_ms": 0})
    async def asks_a_person(ctx):
        attempts.append(ctx.attempt)
        raise ToolCannotPauseError("cannot pause here", tool_name="request_approval")

    with pytest.raises(ToolCannotPauseError):
        await context.step(asks_a_person)
    assert attempts == [0]
    if managed:
        assert [request["retryable"] for request in transport.fail_requests] == [False]


def _step_request(context, key):
    from agnt5.activation import activation_request_from_context

    return activation_request_from_context(
        context,
        kind=ActivationKind.STEP,
        stable_key=key,
        input_value={},
        recovery_policy=ActivationRecoveryPolicy.DURABLE_STEPS,
        display_name=key,
    )


def _run_step(context, key, release):
    async def body():
        await release.wait()
        return key

    return context._activation_client.run(
        _step_request(context, key),
        body,
        encode_output=lambda value: json.dumps(value).encode(),
        decode_output=json.loads,
        latency_ms=lambda: 0,
    )


@pytest.mark.asyncio
async def test_durable_sleep_holds_the_lease_while_a_step_is_in_flight():
    transport = WorkflowActivationTransport()
    context, entity, _events = durable_sleep_context(transport)
    release = asyncio.Event()
    step = asyncio.create_task(_run_step(context, "step:slow", release))
    await asyncio.sleep(0)

    await context.sleep(0.01, name="backoff")

    assert entity.has_completed_step("sleep:backoff")
    assert not step.done(), "the step must keep running under the lease"
    timer_request = next(r for r in transport.begin_requests if r.stable_key == "sleep:backoff")
    assert [request["activation_id"] for request in transport.complete_requests] == [
        activation_id(
            timer_request.project_id, "run-1", "", ActivationKind.TIMER, "sleep:backoff"
        )
    ]
    release.set()
    assert (await step)[0] == "step:slow"


@pytest.mark.asyncio
async def test_durable_sleep_suspends_for_the_remainder_once_steps_finish():
    transport = WorkflowActivationTransport()
    context, entity, _events = durable_sleep_context(transport)
    release = asyncio.Event()
    step = asyncio.create_task(_run_step(context, "step:quick", release))
    await asyncio.sleep(0)
    asyncio.get_running_loop().call_later(0.01, release.set)

    with pytest.raises(DurableSleepSuspension) as caught:
        await context.sleep(5, name="backoff")

    assert (await step)[0] == "step:quick"
    assert 0 < caught.value.delay_ms < 5000
    assert not entity.has_completed_step("sleep:backoff")


@pytest.mark.asyncio
async def test_durable_sleep_replays_a_timer_that_completed_in_process():
    transport = WorkflowActivationTransport()
    transport.replay_output = b"null"
    context, entity, _events = durable_sleep_context(transport)

    await context.sleep(5, name="backoff")

    assert entity.has_completed_step("sleep:backoff")
    assert transport.complete_requests == []


@pytest.mark.asyncio
async def test_concurrent_sleeps_with_no_steps_do_not_strand_each_other():
    class YieldingTransport(WorkflowActivationTransport):
        async def begin(self, request):
            await asyncio.sleep(0)
            return await super().begin(request)

    transport = YieldingTransport()
    context, entity, _events = durable_sleep_context(transport)

    results = await asyncio.gather(
        context.sleep(0.01, name="first"),
        context.sleep(5, name="second"),
        return_exceptions=True,
    )

    assert results[0] is None, "the shorter sleep ran while the other was open"
    assert isinstance(results[1], DurableSleepSuspension)
    assert entity.has_completed_step("sleep:first")


@pytest.mark.asyncio
async def test_in_flight_counts_are_per_run():
    client = ActivationClient(WorkflowActivationTransport())
    with client.track("run-1"):
        with client.track("run-2"):
            assert client.in_flight("run-1") == 1
        assert client.in_flight("run-2") == 0
    assert client.in_flight("run-1") == 0


@pytest.mark.asyncio
async def test_drain_ignores_the_step_it_is_called_from():
    transport = WorkflowActivationTransport()
    context, _entity, _events = durable_sleep_context(transport)
    client = context._activation_client

    async def body():
        await asyncio.wait_for(client.drain("run-1"), timeout=2)
        return "drained"

    result, _receipt = await client.run(
        _step_request(context, "step:outer"),
        body,
        encode_output=lambda value: json.dumps(value).encode(),
        decode_output=json.loads,
        latency_ms=lambda: 0,
    )
    assert result == "drained"


def _run_body(context, key, body):
    return context._activation_client.run(
        _step_request(context, key),
        body,
        encode_output=lambda value: json.dumps(value).encode(),
        decode_output=json.loads,
        latency_ms=lambda: 0,
    )


@pytest.mark.asyncio
async def test_concurrent_pauses_do_not_wait_for_each_other():
    transport = WorkflowActivationTransport()
    context, _entity, _events = activation_context(transport)

    async def asks(question):
        await context.wait_for_user(question)

    results = await asyncio.wait_for(
        asyncio.gather(
            _run_body(context, "step:first", lambda: asks("First?")),
            _run_body(context, "step:second", lambda: asks("Second?")),
            return_exceptions=True,
        ),
        timeout=2,
    )

    assert [type(result) for result in results] == [WaitingForUserInputException] * 2


@pytest.mark.asyncio
async def test_concurrent_pauses_still_wait_for_a_running_step():
    transport = WorkflowActivationTransport()
    context, _entity, _events = activation_context(transport)
    release = asyncio.Event()
    running = asyncio.create_task(_run_step(context, "step:slow", release))
    await asyncio.sleep(0)

    async def asks(question):
        await context.wait_for_user(question)

    pauses = asyncio.gather(
        _run_body(context, "step:first", lambda: asks("First?")),
        _run_body(context, "step:second", lambda: asks("Second?")),
        return_exceptions=True,
    )
    await asyncio.sleep(0.3)
    assert not pauses.done(), "the running step would lose its lease"

    release.set()
    await running
    results = await asyncio.wait_for(pauses, timeout=2)
    assert [type(result) for result in results] == [WaitingForUserInputException] * 2


@pytest.mark.asyncio
async def test_pause_checkpoint_holds_state_changed_while_it_drained():
    transport = WorkflowActivationTransport()
    context, _entity, _events = activation_context(transport)
    release = asyncio.Event()

    async def changes_state():
        await release.wait()
        context.state.set("from_step", "kept")
        return "done"

    step = asyncio.create_task(_run_body(context, "step:slow", changes_state))
    await asyncio.sleep(0)
    asyncio.get_running_loop().call_later(0.01, release.set)

    with pytest.raises(WaitingForUserInputException) as caught:
        await context.wait_for_user("Continue?")

    await step
    assert json.loads(caught.value.checkpoint_metadata["workflow_state"]) == {"from_step": "kept"}


@pytest.mark.asyncio
async def test_durable_sleep_inside_a_step_suspends_with_nothing_else_running():
    transport = WorkflowActivationTransport()
    context, _entity, _events = durable_sleep_context(transport)

    async def sleeps():
        await context.sleep(600, name="backoff")

    with pytest.raises(DurableSleepSuspension) as caught:
        await asyncio.wait_for(_run_body(context, "step:outer", sleeps), timeout=2)

    assert caught.value.delay_ms == 600_000


@pytest.mark.asyncio
async def test_a_pause_while_handling_a_model_stream_does_not_wait_for_it():
    transport = WorkflowActivationTransport()
    context, _entity, _events = activation_context(transport)
    client = LMClient(provider="openai")

    async def stream(_request):
        yield LMContentBlockDelta(
            name="m", correlation_id="c", parent_correlation_id="p",
            content="hi", block_type="text", index=0,
        )
        yield LMCompleted(
            name="m", correlation_id="c", parent_correlation_id="p", model="m",
            provider="openai", input_tokens=1, output_tokens=1, total_tokens=2,
            output_data={"text": "hi"},
        )

    client.stream = stream
    events = client._stream_durable(GenerateRequest(model="openai/gpt-4o-mini"), context)
    activations = context._activation_client

    delta = await anext(events)
    assert isinstance(delta, LMContentBlockDelta)
    assert activations.in_flight("run-1") == 1
    await asyncio.wait_for(activations.drain("run-1"), timeout=2)

    terminal = await anext(events)
    assert isinstance(terminal, LMCompleted)
    assert activations.in_flight("run-1") == 0, "its outcome is recorded before the last yield"
    await events.aclose()


class GatedCheckpointWorker:
    def __init__(self, *, pending=None, error=None):
        self.pending = pending
        self.error = error
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.events = []
        self.acks = []

    def emit_event_sync(self, **event):
        raise AssertionError("workflow checkpoint must not block the event-loop thread")

    def queue_event(self, **event):
        raise AssertionError("required function checkpoints must await persistence")

    async def emit_event_async(self, **event):
        self.events.append(event)
        payload = json.loads(event["event_data"])
        if payload["name"] == "blocked":
            if event["event_type"] == self.pending:
                self.entered.set()
                await self.release.wait()
            if event["event_type"] == self.error:
                raise RuntimeError("checkpoint unavailable: " + self.error)
        self.acks.append(event)

    def acknowledged(self, name, event_type):
        return any(
            event["event_type"] == event_type and json.loads(event["event_data"])["name"] == name
            for event in self.acks
        )


@pytest.fixture(params=["ordinary", "pull", "fire_and_forget"])
def checkpoint_mode(request, monkeypatch):
    import agnt5.events as events_module

    monkeypatch.setattr(
        events_module, "_FIRE_AND_FORGET_NONTERMINAL", request.param == "fire_and_forget"
    )
    if request.param == "pull":
        return {"dispatch_mode": "pull", "pull_completion_lifecycle_v1": "true"}
    return {}


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["started", "completed", "failed"])
@pytest.mark.parametrize("separate_run", [False, True], ids=["sibling-step", "other-run"])
async def test_function_checkpoint_wait_allows_independent_work(
    checkpoint_mode, boundary, separate_run,
):
    worker = GatedCheckpointWorker(pending="function." + boundary)
    transport = WorkflowActivationTransport()
    context, entity, _ = activation_context(
        transport, worker=worker, trace_metadata=checkpoint_mode,
    )
    sibling_context = context
    if separate_run:
        sibling_context, _, _ = activation_context(
            WorkflowActivationTransport(), worker=worker, run_id="run-2",
            trace_metadata=checkpoint_mode,
        )
    executed = []

    @function
    async def blocked(ctx: FunctionContext):
        assert worker.acknowledged("blocked", "function.started")
        executed.append(True)
        if boundary == "failed":
            raise ValueError("handler failed")
        return {"value": 42}

    @function
    async def sibling(ctx: FunctionContext):
        assert worker.acknowledged("sibling", "function.started")
        return "independent"

    task = asyncio.create_task(context.step(blocked, key="blocked"))
    try:
        await asyncio.wait_for(worker.entered.wait(), timeout=1)
        result = await asyncio.wait_for(sibling_context.step(sibling, key="sibling"), timeout=1)
        assert result == "independent"
        assert not task.done()
        assert not entity.has_completed_step("step:blocked:blocked")
        assert bool(executed) == (boundary != "started")
        # Only the independent step may have a completion receipt at this point.
        assert len(transport.complete_requests) == (0 if separate_run else 1)
        worker.release.set()
        if boundary == "failed":
            with pytest.raises(ValueError, match="handler failed"):
                await task
            assert not entity.has_completed_step("step:blocked:blocked")
            assert len(transport.fail_requests) == 1
        else:
            assert await task == {"value": 42}
            assert entity.get_completed_step("step:blocked:blocked") == {"value": 42}
        assert worker.acknowledged("blocked", "function." + boundary)
        by_correlation = {}
        by_run = {}
        for event in worker.events:
            payload = json.loads(event["event_data"])
            by_correlation.setdefault(payload["correlation_id"], []).append(event)
            by_run.setdefault(event["run_id"], []).append(event["sequence_number"])
            assert event["metadata"]["correlation_id"] == payload["correlation_id"]
            assert event["metadata"]["parent_correlation_id"] == payload["parent_correlation_id"]
        assert len(by_correlation) == 2
        for pair in by_correlation.values():
            assert pair[0]["event_type"] == "function.started"
            assert pair[1]["event_type"] in ("function.completed", "function.failed")
            assert pair[0]["metadata"]["parent_correlation_id"] == pair[1]["metadata"]["parent_correlation_id"]
        for sequences in by_run.values():
            assert sequences == list(range(1, len(sequences) + 1))
    finally:
        worker.release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["started", "completed", "failed"])
async def test_function_checkpoint_errors_fail_activation(checkpoint_mode, boundary):
    worker = GatedCheckpointWorker(error="function." + boundary)
    transport = WorkflowActivationTransport()
    context, entity, _ = activation_context(
        transport, worker=worker, trace_metadata=checkpoint_mode,
    )
    executed = []

    @function
    async def blocked(ctx: FunctionContext):
        executed.append(True)
        if boundary == "failed":
            raise ValueError("handler failed")
        return {"value": 42}

    with pytest.raises(RuntimeError, match="checkpoint unavailable: function." + boundary):
        await context.step(blocked, key="blocked")

    assert bool(executed) == (boundary != "started")
    assert transport.complete_requests == []
    assert len(transport.fail_requests) == 1
    assert not entity.has_completed_step("step:blocked:blocked")
    assert context._activation_client.in_flight(context.run_id) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["started", "completed", "failed"])
async def test_cancelled_function_checkpoint_does_not_complete(checkpoint_mode, boundary):
    worker = GatedCheckpointWorker(pending="function." + boundary)
    transport = WorkflowActivationTransport()
    context, entity, _ = activation_context(
        transport, worker=worker, trace_metadata=checkpoint_mode,
    )
    executed = []

    @function
    async def blocked(ctx: FunctionContext):
        executed.append(True)
        if boundary == "failed":
            raise ValueError("handler failed")
        return {"value": 42}

    task = asyncio.create_task(context.step(blocked, key="blocked"))
    try:
        await asyncio.wait_for(worker.entered.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert bool(executed) == (boundary != "started")
        assert transport.complete_requests == []
        assert not entity.has_completed_step("step:blocked:blocked")
        assert context._activation_client.in_flight(context.run_id) == 0
        assert context._step_event_stack == []
        assert context.activation is None
        assert not worker.acknowledged("blocked", "function." + boundary)
    finally:
        worker.release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_function_replay_does_not_repeat_lifecycle_checkpoints(checkpoint_mode):
    worker = GatedCheckpointWorker()
    transport = WorkflowActivationTransport()
    executed = []

    @function
    async def blocked(ctx: FunctionContext):
        executed.append(True)
        return {"value": 42}

    context, _, _ = activation_context(transport, worker=worker, trace_metadata=checkpoint_mode)
    assert await context.step(blocked, key="blocked") == {"value": 42}
    assert worker.acknowledged("blocked", "function.completed")
    assert len(worker.events) == 2

    transport.replay_output = b'{"value":42}'
    replay_context, entity, _ = activation_context(
        transport, worker=worker, trace_metadata=checkpoint_mode,
    )
    assert await replay_context.step(blocked, key="blocked") == {"value": 42}
    assert executed == [True]
    assert len(worker.events) == 2
    assert entity.get_completed_step("step:blocked:blocked") == {"value": 42}


@pytest.mark.asyncio
async def test_pause_checkpoint_leaves_out_step_inputs_resume_never_reads():
    # Resume replays a step from its name and result alone. Step inputs often
    # repeat earlier results (a report step takes the research results), and
    # the runtime counts pause metadata several times against its record
    # limit, so sending inputs made long workflows fail at the pause.
    transport = WorkflowActivationTransport()
    context, entity, _events = activation_context(transport)
    research = {"notes": "x" * 4096}
    entity.record_step_completion("step:research", "research", {"topic": "t"}, research)
    entity.record_step_completion("step:report", "write_report", research, "the report")

    with pytest.raises(WaitingForUserInputException) as caught:
        await context.wait_for_user("Publish?")

    step_events = json.loads(caught.value.checkpoint_metadata["step_events"])
    assert step_events.pop()["step_name"] == "__agnt5__/question@0"
    assert step_events == [
        {"step_name": "step:research", "handler_name": "research", "result": research},
        {"step_name": "step:report", "handler_name": "write_report", "result": "the report"},
    ]


@pytest.mark.asyncio
async def test_pause_checkpoint_sends_workflow_state_once():
    transport = WorkflowActivationTransport()
    context, _entity, _events = activation_context(transport)
    context.state.set("stage", "deploy")

    with pytest.raises(WaitingForUserInputException) as caught:
        await context.wait_for_user("Continue?")

    metadata = caught.value.checkpoint_metadata
    assert json.loads(metadata["workflow_state"]) == {"stage": "deploy"}
    assert "checkpoint_state" not in metadata


@pytest.mark.asyncio
async def test_pause_checkpoint_keeps_state_restored_on_resume():
    # A resumed run starts from the saved state with no new changes. Its next
    # pause must still carry that state, or the run after it starts empty.
    transport = WorkflowActivationTransport()
    context, entity, _events = activation_context(transport)
    entity._state = WorkflowState({"stage": "deploy"}, entity)

    with pytest.raises(WaitingForUserInputException) as caught:
        await context.wait_for_user("Continue?")

    assert json.loads(caught.value.checkpoint_metadata["workflow_state"]) == {"stage": "deploy"}


@pytest.mark.asyncio
async def test_pause_after_resume_saves_each_replayed_step_once():
    # A resumed run starts with the steps its last pause saved, then replays
    # them. Recording a replayed step again used to add a second copy to every
    # later pause, so a run with two approvals passed the record limit at its
    # second pause even though the first one fit.
    transport = WorkflowActivationTransport()
    transport.replay_output = b'{"notes":"cached"}'
    context, entity, _events = activation_context(transport)
    entity._step_events = [
        {"step_name": "step:load:0", "handler_name": "load", "result": {"notes": "cached"}},
    ]

    @function
    async def load(_ctx: FunctionContext):
        raise AssertionError("registered function ran on REPLAY")

    await context.step(load)

    with pytest.raises(WaitingForUserInputException) as caught:
        await context.wait_for_user("Continue?")

    step_events = json.loads(caught.value.checkpoint_metadata["step_events"])
    assert step_events.pop()["step_name"] == "__agnt5__/question@0"
    assert step_events == [
        {"step_name": "step:load:0", "handler_name": "load", "result": {"notes": "cached"}},
    ]


def test_a_redelivered_answer_is_saved_once():
    # The same resume can reach the worker twice. Its answer must still go
    # into the next pause once.
    entity = WorkflowEntity(run_id="run-1", component_name="workflow")
    entity.inject_user_response("yes")
    entity.inject_user_response("yes")

    assert [event["step_name"] for event in entity.resume_step_events()] == [
        "user_response:run-1:0"
    ]


class RememberingTransport(WorkflowActivationTransport):
    """A runtime that answers a step that failed for good with that failure."""

    def __init__(self):
        super().__init__()
        self.failed = {}

    async def begin(self, request):
        from dataclasses import replace

        decision = await super().begin(request)
        recorded = self.failed.get(decision.activation_id)
        if recorded is None:
            return decision
        return replace(
            decision,
            kind=ActivationDecisionKind.UNKNOWN_OUTCOME,
            fence_token=b"",
            message=recorded["error_code"],
            error_code=recorded["error_code"],
            error_data=recorded["error_data"],
        )

    async def fail(self, **request):
        assert not request["retryable"]
        self.failed[request["activation_id"]] = request
        return await super().fail(**request)


class PaymentRefusedError(Exception):
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize("form", ["callable", "function"])
async def test_a_steps_error_is_caught_again_when_the_workflow_is_replayed(form):
    transport = RememberingTransport()
    runs = []

    async def charge(*_args):
        runs.append(1)
        raise PaymentRefusedError("card declined")

    registered = function(name="charge")(charge) if form == "function" else None

    async def workflow():
        context, _, _ = activation_context(transport)
        try:
            if registered is not None:
                await context.step(registered)
            else:
                await context.step("charge", charge)
        except PaymentRefusedError as error:
            return f"refused: {error}"

    assert await workflow() == "refused: card declined"
    assert await workflow() == "refused: card declined"
    assert runs == [1]


@pytest.mark.asyncio
async def test_a_step_lost_with_its_worker_is_still_an_unknown_outcome():
    transport = RememberingTransport()
    context, _, _ = activation_context(transport)

    async def charge():
        raise PaymentRefusedError("card declined")

    with pytest.raises(PaymentRefusedError):
        await context.step("charge", charge)
    for recorded in transport.failed.values():
        recorded.update(error_code="WORKER_LOST", error_data=b"")

    context, _, _ = activation_context(transport)
    with pytest.raises(ActivationError) as caught:
        await context.step("charge", charge)
    assert caught.value.code is ActivationErrorCode.UNKNOWN_OUTCOME
