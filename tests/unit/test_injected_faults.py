"""Steps and tools the runtime fails in place of running their code.

In a test environment the runtime can answer a begin with INJECTED_FAULT. The
attempt is then admitted like any other, and the handler's place is taken by an
error. What follows must be what follows a real error, so most tests here run a
call twice, once with a handler that raises and once with an injected fault, and
compare what the runtime is sent and what the caller gets.
"""

import asyncio
import base64
import json
import time
import warnings
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from agnt5 import Agent, Context, step, tool
from agnt5.activation import (
    ActivationClient,
    ActivationCompletionReceipt,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationFailureReceipt,
    ActivationKind,
    ActivationRecoveryPolicy,
    ActivationWrite,
    ActivationWriteOutcome,
    ActivationWriteResult,
    BeginActivationRequest,
    NativeActivationTransport,
    activation_id,
)
from agnt5.agent import AgentContext, AgentRegistry
from agnt5.context import set_current_context
from agnt5.exceptions import ActivationError, ExecutionError
from agnt5.function import FunctionRegistry, function
from agnt5.lm import GenerateRequest, GenerateResponse, LanguageModel, Message, TokenUsage
from agnt5.lm.client import LMClient
from agnt5.tool import ToolRegistry
from agnt5.workflow import WorkflowContext, WorkflowEntity

MESSAGE = "429: rate limited"
NO_DELAY = {"max_attempts": 3, "initial_interval_ms": 0}


@pytest.fixture(autouse=True)
def clear_registries():
    for registry in (ToolRegistry, AgentRegistry, FunctionRegistry):
        registry.clear()
    yield
    for registry in (ToolRegistry, AgentRegistry, FunctionRegistry):
        registry.clear()


def identity_of(request):
    return activation_id(
        request.project_id,
        request.run_id,
        request.parent_activation_id,
        request.kind,
        request.stable_key,
    )


def fault(message=MESSAGE, retryable=True):
    return {"message": message, "fault_retryable": retryable}


class FaultTransport:
    """A runtime that fails the first begins of the calls named in ``faults``.

    A failure reported as final is replayed to a later begin, as the runtime
    does.
    """

    def __init__(self, faults=None, *, kinds=(ActivationKind.STEP, ActivationKind.TOOL)):
        self.faults = {name: list(each) for name, each in (faults or {}).items()}
        self.kinds = kinds
        self.begins = []
        self.completes = []
        self.fails = []
        self.attempts = {}
        self.final = {}

    def begins_of(self, name):
        return [request for request in self.begins if request.display_name == name]

    async def begin(self, request):
        self.begins.append(request)
        identity = identity_of(request)
        if identity in self.final:
            failed = self.final[identity]
            return ActivationDecision(
                kind=ActivationDecisionKind.UNKNOWN_OUTCOME,
                activation_id=identity,
                attempt=0,
                accepted_journal_offset=1,
                error_code=failed["error_code"],
                error_data=failed["error_data"],
            )
        self.attempts[identity] = attempt = self.attempts.get(identity, 0) + 1
        waiting = self.faults.get(request.display_name)
        injected = waiting.pop(0) if waiting and request.kind in self.kinds else None
        return ActivationDecision(
            kind=(
                ActivationDecisionKind.EXECUTE
                if injected is None
                else ActivationDecisionKind.INJECTED_FAULT
            ),
            activation_id=identity,
            attempt=attempt,
            accepted_journal_offset=len(self.begins),
            fence_token=b"fence",
            **(injected or {}),
        )

    async def complete(self, **request):
        self.completes.append(request)
        return ActivationCompletionReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=99,
        )

    async def fail(self, **request):
        self.fails.append(request)
        if not request["retryable"]:
            self.final[request["activation_id"]] = request
        return ActivationFailureReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=99,
            status="RETRY_READY" if request["retryable"] else "FAILED",
        )


def metadata(component_name):
    return {
        "durable_activation_v1": "true",
        "project_id": "project-1",
        "component_name": component_name,
        "worker_session_id": "session-1",
        "run_authority": "run-authority",
        "lease_authority": "lease-authority",
        "activation_definition_version": "v1",
        "activation_artifact_sha256": base64.b64encode(b"a" * 32).decode(),
        "activation_definition_config": '["object",[]]',
    }


def workflow_context(transport, **extra):
    context = WorkflowContext(
        workflow_entity=WorkflowEntity(run_id="run-1", component_name="workflow"),
        run_id="run-1",
        activation_client=ActivationClient(transport),
        trace_metadata={**metadata("workflow"), **extra},
    )
    context.emit = lambda _event: None
    context._emit_checkpoint_async = AsyncMock()
    return context


def handler_context(transport):
    context = Context(
        run_id="run-1",
        correlation_id="corr-1",
        parent_correlation_id="parent-1",
        trace_metadata=metadata("handler"),
    )
    context._activation_client = ActivationClient(transport)
    return context


def comparable(failure):
    """A reported failure without what differs from one run to the next."""
    return {name: value for name, value in failure.items() if name != "latency_ms"}


class Work:
    """A step or tool body that counts its runs, and raises on the first
    ``failing`` of them."""

    def __init__(self, failing=0):
        self.runs = 0
        self.failing = failing

    def __call__(self):
        self.runs += 1
        if self.runs <= self.failing:
            raise ExecutionError(MESSAGE)
        return "done"


def declared_step(work, retries):
    @step(name="lookup", retries=retries, timeout_ms=5_000)
    async def lookup():
        return work()

    return lookup


def plain_declared_step(work, retries):
    @step(name="lookup", retries=retries)
    def lookup():
        return work()

    return lookup


def function_step(work, retries):
    @function(name="lookup", retries=retries)
    async def lookup(ctx):
        return work()

    return lookup


STEPS = pytest.mark.parametrize("make", [declared_step, plain_declared_step, function_step])


def step_name(make):
    return "lookup_0" if make is function_step else "lookup"


async def run_step(make, *, failing=0, faults=(), retries=NO_DELAY):
    FunctionRegistry.clear()
    work = Work(failing)
    transport = FaultTransport({step_name(make): faults})
    context = workflow_context(transport)
    try:
        outcome = await context.step(make(work, retries))
    except Exception as error:
        outcome = error
    assert context.activation is None
    assert context._step_event_stack == []
    return outcome, work, transport, context


# Steps


@STEPS
async def test_a_step_with_attempts_left_is_tried_again_after_its_own_delay(make, monkeypatch):
    delays = []

    def backoff(attempt, *_policy):
        delays.append(attempt)
        return 0

    monkeypatch.setattr("agnt5._retry_utils.calculate_backoff_delay", backoff)

    outcome, work, transport, _ = await run_step(make, faults=[fault()])

    assert outcome == "done"
    assert work.runs == 1, "only the second attempt ran the handler"
    assert len(transport.begins) == 2
    assert delays == [0]
    [failed] = transport.fails
    assert failed["attempt"] == 1
    assert failed["fence_token"] == b"fence"
    assert failed["error_code"] == "STEP_FAILED"
    assert failed["retryable"] is True
    assert json.loads(failed["error_data"])["message"] == MESSAGE
    assert transport.completes[0]["attempt"] == 2


@STEPS
async def test_a_step_on_its_last_attempt_raises_the_error_in_the_handler(make):
    outcome, work, transport, _ = await run_step(make, faults=[fault()] * 3)

    assert type(outcome) is ExecutionError
    assert str(outcome) == MESSAGE
    assert work.runs == 0
    assert len(transport.begins) == 3
    assert [failed["retryable"] for failed in transport.fails] == [True, True, False]


@STEPS
async def test_a_fault_that_is_not_retryable_ends_a_step_after_one_attempt(make):
    outcome, work, transport, context = await run_step(make, faults=[fault(retryable=False)])

    assert type(outcome) is ExecutionError
    assert str(outcome) == MESSAGE
    assert work.runs == 0
    assert len(transport.begins) == 1
    [failed] = transport.fails
    assert failed["error_code"] == "STEP_FAILED"
    assert failed["retryable"] is False


@STEPS
@pytest.mark.parametrize("times", [1, 3])
async def test_a_step_reports_and_raises_what_a_real_error_does(make, times):
    real, _, real_transport, real_context = await run_step(make, failing=times)
    injected, _, transport, context = await run_step(make, faults=[fault()] * times)

    assert type(injected) is type(real)
    assert str(injected) == str(real)
    assert len(transport.begins) == len(real_transport.begins)
    assert [comparable(each) for each in transport.fails] == [
        comparable(each) for each in real_transport.fails
    ]

    def events(of):
        return [
            (type(call.args[0]), getattr(call.args[0], "error_message", None))
            for call in of._emit_checkpoint_async.await_args_list
        ]

    assert events(context) == events(real_context)


async def test_a_checkpoint_step_fails_without_its_callable_or_coroutine_running():
    ran = []

    async def charge():
        ran.append("charge")

    for work in (charge, charge()):
        transport = FaultTransport({"charge": [fault()]})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ExecutionError) as raised:
                await workflow_context(transport).step("charge", work)
        assert type(raised.value) is ExecutionError
        assert str(raised.value) == MESSAGE
        assert len(transport.begins) == 1
        assert transport.fails[0]["retryable"] is False
    assert ran == []


async def test_a_fault_without_a_message_says_only_that_the_call_failed():
    outcome, _, transport, _ = await run_step(
        declared_step, faults=[fault(message="", retryable=False)]
    )

    assert str(outcome) == "The call failed."
    recorded = json.loads(transport.fails[0]["error_data"])
    assert recorded["message"] == "The call failed."
    assert "inject" not in json.dumps(recorded).lower()


async def test_a_replay_raises_the_error_again_without_running_the_step():
    work = Work()
    transport = FaultTransport({"lookup": [fault(retryable=False)]})
    lookup = declared_step(work, NO_DELAY)
    for _ in range(2):
        with pytest.raises(ExecutionError) as raised:
            await workflow_context(transport).step(lookup)
        assert type(raised.value) is ExecutionError
        assert str(raised.value) == MESSAGE
    assert work.runs == 0
    assert len(transport.fails) == 1


async def test_a_step_that_reads_the_runs_time_never_reads_it_when_failed():
    transport = FaultTransport({"now": [fault(retryable=False)]})
    context = workflow_context(transport)
    context._run_clock = SimpleNamespace(read=lambda: pytest.fail("the clock was read"))
    context._run_clock.next_ordinal = lambda: 0

    with pytest.raises(ExecutionError, match=MESSAGE):
        await context._recorded_now(context._activation_client)
    assert len(transport.fails) == 1


# Tools


async def call_tool(policy, *, failing=0, faults=()):
    work = Work(failing)
    transport = FaultTransport({"lookup": faults})

    @tool(name="lookup", recovery_policy=policy)
    async def lookup(ctx: Context, order: int) -> str:
        """Look up an order."""
        return work()

    with pytest.raises(ExecutionError) as raised:
        await lookup(handler_context(transport), order=7)
    return raised.value, work, transport


@pytest.mark.parametrize(
    ("policy", "retryable"), [("unknown_outcome", False), ("idempotent_retry", True)]
)
async def test_a_tool_called_by_a_handler_raises_the_error_there(policy, retryable):
    real, _, real_transport = await call_tool(policy, failing=1)
    injected, work, transport = await call_tool(policy, faults=[fault()])

    assert work.runs == 0
    assert type(injected) is type(real) is ExecutionError
    assert str(injected) == str(real) == MESSAGE
    assert len(transport.begins) == len(real_transport.begins) == 1
    [failed] = transport.fails
    assert failed["error_code"] == "TOOL_FAILED"
    assert failed["retryable"] is retryable
    assert comparable(failed) == comparable(real_transport.fails[0])


async def test_a_fault_that_is_not_retryable_is_final_for_a_tool_that_is_safe_to_retry():
    _, work, transport = await call_tool("idempotent_retry", faults=[fault(retryable=False)])

    assert work.runs == 0
    assert len(transport.begins) == 1
    assert transport.fails[0]["retryable"] is False


class ToolCallingModel(LanguageModel):
    """Calls ``lookup`` once, then answers."""

    def __init__(self):
        self.requests = []

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        self.requests.append(request)
        usage = TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2)
        if len(self.requests) == 1:
            call = {"id": "call-1", "name": "lookup", "arguments": '{"order": 7}'}
            return GenerateResponse(text="", tool_calls=[call], usage=usage)
        return GenerateResponse(text="done", tool_calls=None, usage=usage)

    async def stream(self, request: GenerateRequest):
        raise NotImplementedError
        yield  # pragma: no cover


async def run_agent(*, failing=0, faults=(), **callbacks):
    work = Work(failing)
    transport = FaultTransport({"lookup": faults})

    @tool(name="lookup")
    async def lookup(ctx: Context, order: int) -> str:
        """Look up an order."""
        return work()

    model = ToolCallingModel()
    agent = Agent(
        name="support", model=model, instructions="Help.", tools=[lookup], **callbacks
    )
    context = AgentContext(run_id="run-1", agent_name="support", trace_metadata=metadata("support"))
    context._activation_client = ActivationClient(transport)
    context._emit_checkpoint_async = AsyncMock()
    result = await agent.run("Where is order 7?", context=context)
    return result, model, work, transport


async def test_an_agents_model_is_given_the_error_and_the_run_goes_on():
    _, real_model, _, real_transport = await run_agent(failing=1)
    result, model, work, transport = await run_agent(faults=[fault()])

    assert result.output == "done"
    assert work.runs == 0
    shown, real = (
        [(m.role, m.content) for m in each.requests[1].messages] for each in (model, real_model)
    )
    assert shown == real
    assert MESSAGE in repr(shown)
    assert "inject" not in repr(shown).lower()
    assert len(transport.begins_of("lookup")) == 1
    [failed] = transport.fails
    assert failed["error_code"] == "TOOL_FAILED"
    assert failed["retryable"] is False
    assert comparable(failed) == comparable(real_transport.fails[0])


async def test_after_tool_is_not_called_for_a_failed_call():
    seen = []
    _, _, work, _ = await run_agent(
        faults=[fault()], after_tool_callback=lambda ctx, result: seen.append(result)
    )
    assert work.runs == 0
    assert seen == []


async def test_a_call_before_tool_answered_keeps_its_answer():
    _, model, work, transport = await run_agent(
        faults=[fault()], before_tool_callback=lambda ctx: "from the cache"
    )
    assert work.runs == 0
    assert "from the cache" in repr(model.requests[1].messages)
    assert transport.fails == []


# Every other place that reads a begin's answer


def request_of(kind, **fields):
    return BeginActivationRequest(
        project_id="project-1",
        run_id="run-1",
        parent_activation_id="",
        kind=kind,
        stable_key="call:0",
        input_digest=b"i" * 32,
        definition_digest=b"d" * 32,
        recovery_policy=ActivationRecoveryPolicy.IDEMPOTENT_RETRY,
        worker_session_id="session-1",
        run_authority=b"run-1",
        lease_authority=b"lease-1",
        display_name="call",
        **fields,
    )


@pytest.mark.parametrize(
    "kind",
    [kind for kind in ActivationKind if kind not in (ActivationKind.STEP, ActivationKind.TOOL)],
)
async def test_a_call_that_cannot_take_a_fault_stops_without_running(kind):
    transport = FaultTransport({"call": [fault()]}, kinds=tuple(ActivationKind))

    async def execute():
        raise AssertionError("the call must not run")

    with pytest.raises(ActivationError, match="can't take one") as raised:
        await ActivationClient(transport).run(
            request_of(kind),
            execute,
            encode_output=lambda value: value,
            decode_output=lambda value: value,
            latency_ms=lambda: 0,
        )
    assert MESSAGE not in str(raised.value)
    assert transport.completes == transport.fails == []


async def test_a_streamed_model_call_answered_with_a_fault_never_reaches_the_provider():
    transport = FaultTransport({"openai/gpt-5": [fault()]}, kinds=(ActivationKind.MODEL,))
    token = set_current_context(handler_context(transport))
    try:
        with patch("agnt5.lm.client.RustLanguageModel") as rust_class:
            client = LMClient(provider="openai")
            request = GenerateRequest(model="openai/gpt-5", messages=[Message.user("hi")])
            with pytest.raises(ActivationError, match="can't take one"):
                [event async for event in client.stream(request)]
            rust_class.return_value.stream_iter.assert_not_called()
    finally:
        token.var.reset(token)
    assert len(transport.begins) == 1


async def test_a_timer_answered_with_a_fault_does_not_pause_the_run():
    transport = FaultTransport({"sleep:backoff": [fault()]}, kinds=(ActivationKind.TIMER,))
    context = workflow_context(transport, durable_suspension_v1="true")

    with pytest.raises(ActivationError, match="can't take one"):
        await context.sleep(2.5, name="backoff")


@pytest.mark.parametrize("missing", ["fence_token", "attempt"])
async def test_a_fault_without_the_attempts_authority_is_refused(missing):
    class Broken(FaultTransport):
        async def begin(self, request):
            decision = await super().begin(request)
            fields = {**decision.__dict__, missing: type(getattr(decision, missing))()}
            return ActivationDecision(**fields)

    transport = Broken({"call": [fault()]})
    with pytest.raises(ActivationError, match="missing fenced authority"):
        await ActivationClient(transport).begin(request_of(ActivationKind.STEP))


async def test_a_step_write_answered_with_a_fault_is_not_a_success():
    class Writes(FaultTransport):
        writes = 0

        async def write(self, write: ActivationWrite):
            self.writes += 1
            return ActivationWriteResult(
                outcome=ActivationWriteOutcome.DECIDED,
                activation_id=identity_of(write.request),
                attempt=write.attempt,
                decision=ActivationDecision(
                    kind=ActivationDecisionKind.INJECTED_FAULT,
                    activation_id=identity_of(write.request),
                    attempt=write.attempt,
                    accepted_journal_offset=1,
                ),
            )

    work = Work()
    transport = Writes({"lookup": [fault(retryable=False)]})
    context = workflow_context(transport, activation_writes_v1="true", activations_recorded="none")

    with pytest.raises(ExecutionError) as raised:
        await context.step(declared_step(work, NO_DELAY))

    assert str(raised.value) == MESSAGE
    assert transport.writes == 1
    assert transport.completes == []
    assert len(transport.fails) == 1
    assert context.activation is None
    assert context._step_event_stack == []


# Timeouts


def timing_out():
    return {**fault(message="The runtime's words."), "fault_kind": "timeout"}


@pytest.mark.parametrize("times", [1, 3])
async def test_a_step_times_out_as_its_own_timeout_does(times):
    """FLT-33: each attempt takes the step's timeout, and what follows is what
    follows a handler that takes too long."""

    async def run(faults, hanging):
        runs = 0

        @step(name="lookup", retries=NO_DELAY, timeout_ms=150)
        async def lookup():
            nonlocal runs
            runs += 1
            if runs <= hanging:
                await asyncio.sleep(30)
            return "done"

        transport = FaultTransport({"lookup": faults})
        started = time.monotonic()
        try:
            outcome = await workflow_context(transport).step(lookup)
        except Exception as error:
            outcome = error
        return outcome, runs, transport, time.monotonic() - started

    real, _, real_transport, _ = await run([], times)
    outcome, runs, transport, took = await run([timing_out()] * times, 0)

    assert type(outcome) is type(real)
    assert str(outcome) == str(real)
    assert runs == (1 if times == 1 else 0)
    assert times * 0.15 <= took < times * 0.15 + 2
    assert [comparable(each) for each in transport.fails] == [
        comparable(each) for each in real_transport.fails
    ]


@pytest.mark.parametrize("make", [plain_declared_step, function_step])
async def test_a_step_without_a_timeout_times_out_at_once(make):
    started = time.monotonic()
    outcome, work, transport, _ = await run_step(make, faults=[timing_out()] * 3)

    assert type(outcome) is TimeoutError
    assert str(outcome) == "The call timed out."
    assert time.monotonic() - started < 2
    assert work.runs == 0
    assert [failed["retryable"] for failed in transport.fails] == [True, True, False]


async def test_a_timeout_that_is_not_retryable_ends_a_step_after_one_attempt():
    @step(name="lookup", retries=NO_DELAY, timeout_ms=20)
    async def lookup():
        raise AssertionError("the step ran")

    transport = FaultTransport({"lookup": [{**timing_out(), "fault_retryable": False}]})
    with pytest.raises(TimeoutError):
        await workflow_context(transport).step(lookup)
    assert [failed["retryable"] for failed in transport.fails] == [False]


async def test_a_step_cancelled_while_it_times_out_stops_at_once():
    @step(name="lookup", timeout_ms=30_000)
    async def lookup():
        raise AssertionError("the step ran")

    transport = FaultTransport({"lookup": [timing_out()]})
    running = asyncio.create_task(workflow_context(transport).step(lookup))
    await asyncio.sleep(0.05)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(running, 2)


@pytest.mark.parametrize("policy, retryable", [("idempotent_retry", True), ("unknown_outcome", False)])
async def test_a_tool_times_out_at_once_in_the_handler_that_called_it(policy, retryable):
    @tool(name="post_slack", recovery_policy=policy)
    async def post_slack(ctx):
        """Post a message."""
        raise AssertionError("the tool ran")

    transport = FaultTransport({"post_slack": [timing_out()]})
    context = handler_context(transport)
    with pytest.raises(TimeoutError) as raised:
        await post_slack.invoke(context)
    assert str(raised.value) == "The call timed out."
    [failed] = transport.fails
    assert failed["error_code"] == "TOOL_FAILED"
    assert failed["retryable"] is retryable


# The native binding


async def test_the_native_answer_keeps_the_faults_fields():
    request = request_of(ActivationKind.STEP)
    answer = SimpleNamespace(
        kind="INJECTED_FAULT",
        activation_id=identity_of(request),
        attempt=2,
        accepted_journal_offset=7,
        fence_token=list(b"fence"),
        replay_output=None,
        message=MESSAGE,
        fault_retryable=True,
        fault_kind="timeout",
    )

    class Native:
        async def begin_activation(self, *_args):
            return answer

    decision = await ActivationClient(NativeActivationTransport(Native())).begin(request)

    assert decision.kind is ActivationDecisionKind.INJECTED_FAULT
    assert decision.attempt == 2
    assert decision.fence_token == b"fence"
    assert decision.message == MESSAGE
    assert decision.fault_retryable is True
    assert decision.fault_kind == "timeout"


def test_the_compiled_binding_carries_how_the_call_fails():
    from agnt5 import _core

    assert hasattr(_core.PyActivationDecision, "fault_retryable")
    assert hasattr(_core.PyActivationDecision, "fault_kind")
