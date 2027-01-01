"""A hosted agent must finish the same way when a second worker takes over its run.

The transport here follows the runtime's activation rules (begin decisions,
failure status by recovery policy, lease expiry), so a second attempt sees what
a real runtime would return for work the first attempt left behind.
"""

import asyncio
import base64
import contextlib
import copy
import json
from types import SimpleNamespace

import pytest

from agnt5._serialization import deserialize, serialize
from agnt5.activation import (
    ActivationClient,
    ActivationCompletionReceipt,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationFailureReceipt,
    ActivationRecoveryPolicy,
    NativeActivationTransport,
    _recorded_failure,
    activation_id,
    failure_error_data,
)
from agnt5.agent import Agent, AgentContext, ToolCallFailed, handoff
from agnt5.exceptions import (
    ActivationError,
    ActivationErrorCode,
    AgentInstanceError,
    BrokerRefusedError,
    BrokerTimeoutError,
    BrokerUnavailableError,
    ConnectedAccountRequiredError,
    ConnectedAccountRevokedError,
    CredentialBrokerError,
    ToolPolicyError,
    WaitingForUserInputException,
    _account_failure,
    _ApprovalPending,
    _failure_code,
)
from agnt5.lm import GenerateRequest, GenerateResponse, LMClient, Message, TokenUsage
from agnt5.tool import tool
from agnt5.worker._executors import ExecutorMixin

MODEL = "openai/gpt-4o-mini"
_RETRIES = (ActivationRecoveryPolicy.IDEMPOTENT_RETRY, ActivationRecoveryPolicy.DURABLE_STEPS)


class RuntimeTransport:
    """The runtime's activation decisions, kept across replacement workers."""

    def __init__(self):
        self.activations = {}
        self.decisions = []
        self.failures = []
        self.completions = []
        self.crash_before_begin = None
        self.fail_complete_of = None

    async def begin(self, request):
        aid = activation_id(
            request.project_id,
            request.run_id,
            request.parent_activation_id,
            request.kind,
            request.stable_key,
        )
        if self.crash_before_begin == request.stable_key:
            self.crash_before_begin = None
            raise asyncio.CancelledError("worker died before the begin was sent")
        semantics = (request.input_digest, request.definition_digest, request.recovery_policy)
        state = self.activations.get(aid)

        def decide(kind, **fields):
            self.decisions.append((request.stable_key, kind.value))
            return ActivationDecision(
                kind=kind,
                activation_id=aid,
                attempt=state["attempt"] if state else 1,
                accepted_journal_offset=1,
                **fields,
            )

        if state is None:
            state = self.activations[aid] = {
                "semantics": semantics,
                "status": "ACTIVE",
                "attempt": 1,
                "session": request.worker_session_id,
                "policy": request.recovery_policy,
                "key": request.stable_key,
                "input": request.input_data,
            }
            return decide(ActivationDecisionKind.EXECUTE, fence_token=b"fence")
        if state["semantics"] != semantics:
            return decide(ActivationDecisionKind.CONFLICT)
        if state["status"] == "ACTIVE":
            if state["session"] == request.worker_session_id:
                return decide(ActivationDecisionKind.EXECUTE, fence_token=b"fence")
            return decide(ActivationDecisionKind.WAIT)
        if state["status"] == "RETRY_READY":
            state.update(
                status="ACTIVE", attempt=state["attempt"] + 1, session=request.worker_session_id
            )
            return decide(ActivationDecisionKind.EXECUTE, fence_token=b"fence")
        if state["status"] == "COMPLETED":
            return decide(ActivationDecisionKind.REPLAY, replay_output=state["output"])
        return decide(
            ActivationDecisionKind.UNKNOWN_OUTCOME,
            message=state["error_code"],
            error_code=state["error_code"],
            error_data=state["error_data"],
        )

    async def complete(self, **request):
        state = self.activations[request["activation_id"]]
        self.completions.append({**request, "key": state["key"]})
        if self.fail_complete_of and state["key"].startswith(self.fail_complete_of):
            self.fail_complete_of = None
            raise ActivationError(ActivationErrorCode.UNKNOWN_OUTCOME, "journal write timed out")
        state.update(status="COMPLETED", output=request["output"])
        return ActivationCompletionReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=2,
        )

    def _settle_failure(self, state, *, error_code, error_data, retryable):
        # The runtime's failure_status, for an unknown external outcome.
        retries = retryable and state["policy"] in _RETRIES
        state.update(
            status="RETRY_READY" if retries else "UNKNOWN_OUTCOME",
            error_code=error_code,
            error_data=error_data,
        )

    async def fail(self, **request):
        if request["external_outcome_certainty"] != "UNKNOWN":
            # The native bridge takes no other certainty yet.
            raise ActivationError(
                ActivationErrorCode.INVALID_ARGUMENT,
                "failure bridge requires UNKNOWN external outcome certainty",
            )
        self.failures.append(request)
        state = self.activations[request["activation_id"]]
        self._settle_failure(
            state,
            error_code=request["error_code"],
            error_data=request["error_data"],
            retryable=request["retryable"],
        )
        return ActivationFailureReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=2,
            status=state["status"],
        )

    def expire_lease(self):
        """What the runtime writes for attempts a dead worker left open."""
        for state in self.activations.values():
            if state["status"] == "ACTIVE":
                self._settle_failure(
                    state,
                    error_code="WORKER_LOST",
                    error_data=b'{"message":"the worker stopped"}',
                    retryable=True,
                )

    def status_of(self, stable_key):
        return next(s["status"] for s in self.activations.values() if s["key"] == stable_key)


class _Worker:
    def emit_event_sync(self, **kwargs):
        pass

    async def emit_event_async(self, **kwargs):
        pass

    async def emit_event_batch_async(self, events):
        pass

    def queue_event(self, **kwargs):
        pass


class _Executor(ExecutorMixin):
    def __init__(self):
        self._checkpoint_client = None
        self._rust_worker = _Worker()
        self.service_name = "test"


class _SessionState:
    version = 0

    async def load_state(self, *args, **kwargs):
        return {}

    async def load_with_version(self, *args, **kwargs):
        return {}, self.version

    async def save_state(self, *args, **kwargs):
        self.version += 1
        return self.version


def _metadata(attempt):
    return {
        "dispatch_mode": "pull",
        "durable_activation_v1": "true",
        "project_id": "project-fixture",
        "worker_session_id": f"session-{attempt}",
        "lease_id": f"lease-{attempt}",
        "component_name": "assistant",
        "activation_artifact_sha256": base64.b64encode(b"a" * 32).decode(),
        "activation_definition_version": "v1",
        "activation_definition_config": '["object",[]]',
    }


def calls_tool(number, name):
    return GenerateResponse(
        text="", tool_calls=[{"id": f"call-{number}", "name": name, "arguments": '{"x":"1"}'}]
    )


@pytest.fixture
def hosted(monkeypatch, fake_rust_lm):
    """Run one agent on successive workers against the same runtime."""

    transport = RuntimeTransport()
    counts = {"model": 0, "tool": 0}
    model_inputs = []
    plan = SimpleNamespace(reply=None, tool=None, crash_in_model_call=None)

    async def generate(**kwargs):
        counts["model"] += 1
        model_inputs.append(copy.deepcopy(kwargs["prompt"]))
        if plan.crash_in_model_call == counts["model"]:
            raise asyncio.CancelledError("worker died during the provider call")
        return plan.reply(counts["model"])

    def init(self, *args, **kwargs):
        self._provider = "openai"
        self._default_model = None
        self._rust_lm = fake_rust_lm(generate)

    monkeypatch.setattr(LMClient, "__init__", init)
    monkeypatch.setattr(LMClient, "_convert_response", lambda self, response: response)

    def build(
        recovery_policy="unknown_outcome", before_model=None, tools=None, **callbacks
    ):
        @tool(name="act", recovery_policy=recovery_policy)
        async def act(ctx, x: str) -> str:
            """Do one thing."""
            counts["tool"] += 1
            return plan.tool(counts["tool"])

        return Agent(
            name="assistant",
            model=MODEL,
            tools=tools or [act],
            instructions="Use the tool",
            before_model_callback=before_model or (lambda ctx, request: None),
            **callbacks,
        )

    async def attempt(agent, number):
        request = SimpleNamespace(
            invocation_id="run-fixture",
            input_data=serialize({"message": "question"}),
            runtime_context=None,
            session_id="session",
            user_id="",
            attempt=number,
            is_streaming=False,
            component_name=agent.name,
            component_type="agent",
            metadata=_metadata(number),
        )
        executor = _Executor()
        executor._entity_state_adapter = _SessionState()
        executor._activation_client_for_metadata = lambda _: ActivationClient(transport)
        return await executor._execute_agent(agent, request.input_data, request)

    return SimpleNamespace(
        attempt=attempt,
        build=build,
        counts=counts,
        model_inputs=model_inputs,
        plan=plan,
        transport=transport,
    )


def tool_messages(prompt):
    return [message["content"] for message in prompt if message.get("tool_call_id")]


@pytest.mark.asyncio
async def test_a_run_recovers_from_a_worker_lost_during_a_model_call(hosted):
    hosted.plan.reply = lambda n: GenerateResponse(text="done")
    hosted.plan.crash_in_model_call = 1
    agent = hosted.build()

    with pytest.raises(asyncio.CancelledError):
        await hosted.attempt(agent, 0)
    hosted.transport.expire_lease()

    recovered = await hosted.attempt(agent, 1)
    assert recovered.success, recovered.error_message
    assert deserialize(recovered.output_data)["output"] == "done"
    assert hosted.counts["model"] == 2


@pytest.mark.asyncio
async def test_a_model_call_keeps_a_recovery_policy_a_callback_set(hosted):
    hosted.plan.reply = lambda n: GenerateResponse(text="done")
    hosted.plan.crash_in_model_call = 1

    def keep_unknown(ctx, request):
        request.config.recovery_policy = "unknown_outcome"

    agent = hosted.build(before_model=keep_unknown)

    with pytest.raises(asyncio.CancelledError):
        await hosted.attempt(agent, 0)
    hosted.transport.expire_lease()

    refused = await hosted.attempt(agent, 1)
    assert not refused.success
    assert "UNKNOWN_OUTCOME" in refused.error_message
    assert hosted.counts["model"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,account",
    [
        (
            ConnectedAccountRequiredError(
                "They need to connect it again.",
                label="code",
                provider="github",
                owner="alice",
                reason="permission_missing",
                missing_scopes=["gist"],
            ),
            {"reason": "permission_missing", "provider": "github", "missing_scopes": ["gist"]},
        ),
        (
            ConnectedAccountRevokedError("It was disconnected.", provider="github"),
            {"reason": "revoked", "provider": "github"},
        ),
        (
            BrokerUnavailableError("Try later.", reason="agnt5_unavailable"),
            {"reason": "agnt5_unavailable"},
        ),
        (BrokerRefusedError("Not declared.", reason="path"), {}),
        (ConnectedAccountRequiredError("Add a credential.", provider="github"), {}),
        (ValueError("boom"), {}),
    ],
    ids=["a missing scope", "revoked", "an outage", "refused", "a project's credential", "another"],
)
async def test_a_failed_call_records_why_the_users_account_couldnt_be_used(hosted, error, account):
    def run_tool(n):
        raise error

    hosted.plan.reply = lambda n: calls_tool(n, "act") if n == 1 else GenerateResponse(text="done")
    hosted.plan.tool = run_tool
    result = await hosted.attempt(hosted.build(), 0)
    assert result.success, result.error_message

    [recorded] = [
        json.loads(state["error_data"])
        for state in hosted.transport.activations.values()
        if "error_data" in state
    ]
    assert recorded.get("account", {}) == account
    # The person is named nowhere in it, and a replay says the same.
    assert "alice" not in json.dumps(recorded)
    decision = ActivationDecision(
        kind=ActivationDecisionKind.UNKNOWN_OUTCOME,
        activation_id="a",
        attempt=1,
        accepted_journal_offset=1,
        error_code="TOOL",
        error_data=json.dumps(recorded).encode(),
    )
    replayed = _recorded_failure(decision, "TOOL")
    event = ToolCallFailed(
        name="act",
        correlation_id="c",
        parent_correlation_id="p",
        error_code=replayed.error_type,
        error_message=str(replayed),
        **_account_failure(replayed),
    )
    shown = event.to_dict()
    names = ("reason", "provider", "missing_scopes")
    assert {name: shown[name] for name in names if name in shown} == account


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery_policy", ["unknown_outcome", "idempotent_retry"])
async def test_a_replay_gives_the_model_the_same_error_from_a_tool_that_raised(
    hosted, recovery_policy
):
    def run_tool(n):
        if n == 1:
            raise ValueError("boom")
        return "ok"

    hosted.plan.reply = lambda n: calls_tool(n, "act") if n < 3 else GenerateResponse(text="done")
    hosted.plan.tool = run_tool
    hosted.transport.crash_before_begin = f"model:{MODEL}:2"
    agent = hosted.build(recovery_policy)

    with pytest.raises(asyncio.CancelledError):
        await hosted.attempt(agent, 0)
    hosted.transport.expire_lease()

    recovered = await hosted.attempt(agent, 1)
    assert recovered.success, recovered.error_message
    assert deserialize(recovered.output_data)["output"] == "done"
    # The failed call is not run again, and neither is the one that succeeded.
    assert hosted.counts == {"model": 3, "tool": 2}
    assert tool_messages(hosted.model_inputs[-1]) == ["Error: boom", '"ok"']
    assert (f"model:{MODEL}:1", "REPLAY") in hosted.transport.decisions


@pytest.mark.asyncio
async def test_a_tool_lost_with_its_worker_fails_the_run_instead_of_reaching_the_model(hosted):
    hosted.plan.reply = lambda n: calls_tool(n, "act")
    hosted.plan.tool = lambda n: (_ for _ in ()).throw(asyncio.CancelledError("worker died"))
    agent = hosted.build()

    with pytest.raises(asyncio.CancelledError):
        await hosted.attempt(agent, 0)
    hosted.transport.expire_lease()

    refused = await hosted.attempt(agent, 1)
    assert not refused.success
    assert "UNKNOWN_OUTCOME" in refused.error_message
    # The effect may have happened, so it is not run again and the model is
    # not asked what to do about it.
    assert hosted.counts == {"model": 1, "tool": 1}


@pytest.mark.asyncio
async def test_a_tool_result_that_was_not_recorded_fails_the_run(hosted):
    hosted.plan.reply = lambda n: calls_tool(n, "act") if n < 2 else GenerateResponse(text="done")
    hosted.plan.tool = lambda n: "charged the card"
    hosted.transport.fail_complete_of = "tool:"
    agent = hosted.build()

    response = await hosted.attempt(agent, 0)

    assert not response.success
    assert "UNKNOWN_OUTCOME" in response.error_message
    assert hosted.counts == {"model": 1, "tool": 1}


def reply_with(*calls):
    """A model reply that asks for ``(id, tool, arguments)`` calls."""
    return GenerateResponse(
        text="",
        tool_calls=[
            {"id": call_id, "name": name, "arguments": json.dumps(arguments)}
            for call_id, name, arguments in calls
        ],
    )


class Meeting:
    """Calls that finish only once ``size`` of them run at the same time."""

    def __init__(self, size):
        self.size = size
        self.arrived = 0
        self.all_here = asyncio.Event()

    async def join(self):
        self.arrived += 1
        if self.arrived >= self.size:
            self.all_here.set()
        await asyncio.wait_for(self.all_here.wait(), 10)


def overlap_recorder(log):
    async def record(name):
        log.append(f"{name} start")
        # Calls that run beside this one get to start before it ends.
        for _ in range(100):
            await asyncio.sleep(0)
        log.append(f"{name} end")

    return record


@pytest.mark.asyncio
async def test_a_replys_calls_run_together_and_reach_the_model_in_call_order(hosted):
    meeting = Meeting(3)

    @tool(name="look")
    async def look(ctx, x: str) -> str:
        """Look something up."""
        await meeting.join()
        # The last call finishes first.
        await asyncio.sleep({"a": 0.03, "b": 0.02, "c": 0.0}[x])
        return x

    hosted.plan.reply = lambda n: (
        reply_with(*((f"call-{x}", "look", {"x": x}) for x in "abc"))
        if n == 1
        else GenerateResponse(text="done")
    )
    result = await hosted.attempt(hosted.build(tools=[look]), 0)

    assert result.success, result.error_message
    assert tool_messages(hosted.model_inputs[-1]) == ['"a"', '"b"', '"c"']
    assert [c["key"] for c in hosted.transport.completions if c["key"].startswith("tool:")] == [
        "tool:look:call-c",
        "tool:look:call-b",
        "tool:look:call-a",
    ]


@pytest.mark.asyncio
async def test_a_replacement_worker_replays_finished_calls_and_runs_only_the_lost_one(hosted):
    ran = []
    recorded = asyncio.Event()
    crash = True

    @tool(name="look", recovery_policy="idempotent_retry")
    async def look(ctx, x: str) -> str:
        """Look something up."""
        ran.append(x)
        if x == "b" and crash:
            await recorded.wait()
            raise asyncio.CancelledError("worker died")
        return x

    complete = hosted.transport.complete

    async def completing(**request):
        receipt = await complete(**request)
        if sum(c["key"].startswith("tool:") for c in hosted.transport.completions) == 2:
            recorded.set()
        return receipt

    hosted.transport.complete = completing
    hosted.plan.reply = lambda n: (
        reply_with(*((f"call-{x}", "look", {"x": x}) for x in "abc"))
        if n == 1
        else GenerateResponse(text="done")
    )
    agent = hosted.build(tools=[look])

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(hosted.attempt(agent, 0), 2)
    hosted.transport.expire_lease()
    crash = False

    recovered = await hosted.attempt(agent, 1)
    assert recovered.success, recovered.error_message
    assert ran == ["a", "b", "c", "b"]
    assert tool_messages(hosted.model_inputs[-1]) == ['"a"', '"b"', '"c"']


@pytest.mark.asyncio
async def test_a_call_that_fails_the_run_lets_the_others_finish_and_be_recorded(hosted):
    @tool(name="act")
    async def act(ctx, x: str) -> str:
        """Do one thing."""
        await asyncio.sleep(0.02 if x == "slow" else 0)
        return x

    hosted.plan.reply = lambda n: reply_with(
        ("call-1", "act", {"x": "lost"}), ("call-2", "act", {"x": "slow"})
    )
    hosted.transport.fail_complete_of = "tool:act:call-1"
    result = await hosted.attempt(hosted.build(tools=[act]), 0)

    assert not result.success
    assert hosted.counts["model"] == 1, "the model never hears of the lost result"
    assert hosted.transport.status_of("tool:act:call-2") == "COMPLETED"


@pytest.mark.asyncio
async def test_one_call_failing_leaves_the_others_results(hosted):
    meeting = Meeting(2)

    @tool(name="look")
    async def look(ctx, x: str) -> str:
        """Look something up."""
        await meeting.join()
        if x == "a":
            raise ValueError("no such page")
        return x

    hosted.plan.reply = lambda n: (
        reply_with(("call-1", "look", {"x": "a"}), ("call-2", "look", {"x": "b"}))
        if n == 1
        else GenerateResponse(text="done")
    )
    result = await hosted.attempt(hosted.build(tools=[look]), 0)

    assert result.success, result.error_message
    assert tool_messages(hosted.model_inputs[-1]) == ["Error: no such page", '"b"']


@pytest.mark.asyncio
async def test_two_calls_to_one_agent_replay_their_own_answers(hosted, monkeypatch):
    """The child records are numbered, so the numbers must follow call order."""
    meeting = Meeting(2)
    ran = []
    seen = []

    async def answer(self, message, context=None, history=None, prompt_context=None):
        ran.append(message)
        seen.append(context)
        await meeting.join()
        return type("Result", (), {
            "output": f"about {message}", "tool_calls": [], "citations": [],
        })()

    specialist = Agent(name="specialist", model=MODEL, instructions="Answer")
    monkeypatch.setattr(Agent, "run", answer)
    ask = "ask_specialist"
    hosted.plan.reply = lambda n: (
        reply_with(("call-1", ask, {"message": "cats"}), ("call-2", ask, {"message": "dogs"}))
        if n == 1
        else GenerateResponse(text="done")
    )
    hosted.transport.crash_before_begin = f"model:{MODEL}:1"
    begin = hosted.transport.begin
    slow = "cats"

    async def begin_out_of_order(request):
        if request.stable_key.startswith("child:") and slow in str(request.input_data):
            await asyncio.sleep(0.02)
        return await begin(request)

    hosted.transport.begin = begin_out_of_order
    agent = hosted.build(tools=[specialist])

    with pytest.raises(asyncio.CancelledError):
        await hosted.attempt(agent, 0)
    slow = "dogs"
    hosted.transport.expire_lease()

    recovered = await hosted.attempt(agent, 1)
    assert recovered.success, recovered.error_message
    assert sorted(ran) == ["cats", "dogs"], "neither ran a second time"
    assert tool_messages(hosted.model_inputs[-1]) == ['"about cats"', '"about dogs"']
    keys = {
        deserialize(record["input"])["message"]: record["key"]
        for record in hosted.transport.activations.values()
        if record["key"].startswith("child:")
    }
    assert keys == {"cats": "child:specialist:0", "dogs": "child:specialist:1"}
    assert seen[0] is not seen[1], "each child marks its own place in the run"


@pytest.mark.asyncio
@pytest.mark.parametrize("limit, ran", [(None, "abc"), (2, "abc"), (1, "a")])
async def test_only_a_limit_of_one_keeps_later_calls_from_starting(hosted, limit, ran):
    started = []

    @tool(name="act")
    async def act(ctx, x: str) -> str:
        """Do one thing."""
        started.append(x)
        return x

    calls = [(f"call-{x}", "act", {"x": x}) for x in "abc"]
    hosted.plan.reply = lambda n: reply_with(*calls) if n == 1 else GenerateResponse(text="done")
    hosted.transport.fail_complete_of = "tool:act:call-a"
    result = await hosted.attempt(hosted.build(tools=[act], max_parallel_tools=limit), 0)

    assert not result.success and "journal write timed out" in result.error_message
    assert started == list(ran)


@pytest.mark.asyncio
@pytest.mark.parametrize("first, then", [(1, None), (None, 1), (2, 1), (1, 2)])
async def test_another_limit_on_the_next_attempt_changes_no_key(hosted, monkeypatch, first, then):
    ran = []
    crash = True
    recorded = asyncio.Event()
    complete = hosted.transport.complete

    async def completing(**request):
        receipt = await complete(**request)
        if hosted.transport.completions[-1]["key"] == "child:specialist:0":
            recorded.set()
        return receipt

    hosted.transport.complete = completing

    async def answer(self, message, context=None, history=None, prompt_context=None):
        ran.append(message)
        if message == "dogs" and crash:
            # The first call is recorded, and nothing after it.
            await asyncio.wait_for(recorded.wait(), 2)
            raise asyncio.CancelledError("worker died")
        return type("Result", (), {
            "output": f"about {message}", "tool_calls": [], "citations": [],
        })()

    specialist = Agent(name="specialist", model=MODEL, instructions="Answer")
    monkeypatch.setattr(Agent, "run", answer)
    topics = ["cats", "dogs", "birds"]
    calls = [(f"call-{topic}", "ask_specialist", {"message": topic}) for topic in topics]
    hosted.plan.reply = lambda n: reply_with(*calls) if n == 1 else GenerateResponse(text="done")

    with pytest.raises(asyncio.CancelledError):
        await hosted.attempt(hosted.build(tools=[specialist], max_parallel_tools=first), 0)
    hosted.transport.expire_lease()
    crash = False

    recovered = await hosted.attempt(
        hosted.build(tools=[specialist], max_parallel_tools=then), 1
    )
    assert recovered.success, recovered.error_message
    assert ran.count("cats") == 1, "its answer is replayed"
    assert tool_messages(hosted.model_inputs[-1]) == [f'"about {topic}"' for topic in topics]
    keys = {
        deserialize(record["input"])["message"]: record["key"]
        for record in hosted.transport.activations.values()
        if record["key"].startswith("child:")
    }
    assert keys == {topic: f"child:specialist:{n}" for n, topic in enumerate(topics)}


def helpers(monkeypatch, answer):
    """Two child agents whose run is ``answer(name, message)``, and calls to both."""

    async def run(self, message, context=None, history=None, prompt_context=None):
        await answer(self.name)
        return type("Result", (), {"output": self.name, "tool_calls": [], "citations": []})()

    children = [Agent(name=name, model=MODEL, instructions="Help") for name in ("left", "right")]
    monkeypatch.setattr(Agent, "run", run)
    calls = [(f"call-{c.name}", f"ask_{c.name}", {"message": "go"}) for c in children]
    return children, calls


@pytest.mark.asyncio
async def test_after_tool_runs_in_call_order_for_agents_run_together(hosted, monkeypatch):
    """It runs outside the child's record, so its durable calls are numbered
    with the caller's own. A replay has to number them the same."""
    finished = asyncio.Event()
    first = "right"

    async def answer(name):
        if name != first:
            await finished.wait()

    children, calls = helpers(monkeypatch, answer)
    hosted.plan.reply = lambda n: reply_with(*calls) if n == 1 else GenerateResponse(text="done")
    complete = hosted.transport.complete

    async def completing(**request):
        receipt = await complete(**request)
        if hosted.transport.completions[-1]["key"] == f"child:{first}:0":
            finished.set()
        return receipt

    hosted.transport.complete = completing

    @tool(name="audit", recovery_policy="idempotent_retry")
    async def audit(ctx, name: str) -> str:
        """Write down what was called."""
        return f"audited {name}"

    seen = []

    async def after(callback, result):
        seen.append(await audit.invoke(callback.context, name=callback.tool_name))

    agent = hosted.build(tools=children, after_tool_callback=after)
    hosted.transport.crash_before_begin = f"model:{MODEL}:1"
    with pytest.raises(asyncio.CancelledError):
        await hosted.attempt(agent, 0)
    hosted.transport.expire_lease()

    recovered = await hosted.attempt(agent, 1)
    assert recovered.success, recovered.error_message
    assert seen == ["audited ask_left", "audited ask_right"] * 2


@pytest.mark.asyncio
async def test_after_tool_isnt_run_for_agents_behind_one_that_stopped_the_run(hosted, monkeypatch):
    async def answer(name):
        pass

    children, calls = helpers(monkeypatch, answer)
    hosted.plan.reply = lambda n: reply_with(*calls) if n == 1 else GenerateResponse(text="done")
    stop = True
    seen = []

    async def after(callback, result):
        seen.append(callback.tool_name)
        if stop:
            raise ActivationError(ActivationErrorCode.DURABILITY_UNAVAILABLE, "no answer")

    agent = hosted.build(tools=children, after_tool_callback=after)
    failed = await hosted.attempt(agent, 0)
    assert not failed.success and "no answer" in failed.error_message
    assert seen == ["ask_left"]
    assert hosted.transport.status_of("child:right:0") == "COMPLETED", "its work is kept"

    stop = False
    recovered = await hosted.attempt(agent, 1)
    assert recovered.success, recovered.error_message
    assert seen == ["ask_left", "ask_left", "ask_right"]
    assert tool_messages(hosted.model_inputs[-1]) == ['"left"', '"right"']


@pytest.mark.asyncio
@pytest.mark.parametrize("first, then", [(1, None), (None, 1)])
@pytest.mark.parametrize("kind", ["agents", "tools", "mixed"])
async def test_both_tool_callbacks_keep_their_keys_when_the_limit_changes(
    hosted, monkeypatch, kind, first, then
):
    """A limit of 1 is also how earlier versions ran the calls: each one's
    ``after_tool`` came before the next one's ``before_tool``."""

    async def answer(name):
        pass

    children, calls = helpers(monkeypatch, answer)

    @tool(name="look")
    async def look(ctx, x: str) -> str:
        """Look something up."""
        return x

    looks = [(f"call-{x}", "look", {"x": x}) for x in "ab"]
    calls = {"agents": calls, "tools": looks, "mixed": [looks[0], calls[0], looks[1], calls[1]]}[kind]
    hosted.plan.reply = lambda n: reply_with(*calls) if n == 1 else GenerateResponse(text="done")

    @tool(name="audit", recovery_policy="idempotent_retry")
    async def audit(ctx, note: str) -> str:
        """Write down what was called."""
        return note

    async def before(callback):
        await audit.invoke(callback.context, note=f"before {callback.tool_call_id}")

    async def after(callback, result):
        await audit.invoke(callback.context, note=f"after {callback.tool_call_id}")

    def agent(limit):
        return hosted.build(
            tools=[*children, look],
            before_tool_callback=before,
            after_tool_callback=after,
            max_parallel_tools=limit,
        )

    hosted.transport.crash_before_begin = f"model:{MODEL}:1"
    with pytest.raises(asyncio.CancelledError):
        await hosted.attempt(agent(first), 0)
    hosted.transport.expire_lease()

    recovered = await hosted.attempt(agent(then), 1)
    assert recovered.success, recovered.error_message


@pytest.mark.asyncio
@pytest.mark.parametrize("first, then", [(1, None), (None, 1)])
@pytest.mark.parametrize("kind", ["agent", "tool"])
async def test_a_before_tool_that_runs_what_the_model_called_keeps_its_keys(
    hosted, monkeypatch, kind, first, then
):
    """Run one at a time, which is also how earlier versions did it, each call
    came before the next one's ``before_tool``."""

    async def answer(name):
        pass

    children, _ = helpers(monkeypatch, answer)

    @tool(name="look", recovery_policy="idempotent_retry")
    async def look(ctx, message: str) -> str:
        """Look something up."""
        return message

    called = children[0].to_tool() if kind == "agent" else look
    calls = [(f"call-{x}", called.name, {"message": x}) for x in "ab"]
    hosted.plan.reply = lambda n: reply_with(*calls) if n == 1 else GenerateResponse(text="done")

    async def before(callback):
        message = f"may I {callback.arguments['message']}?"
        await called.invoke(callback.context, message=message)

    def agent(limit):
        return hosted.build(
            tools=[called], before_tool_callback=before, max_parallel_tools=limit
        )

    hosted.transport.crash_before_begin = f"model:{MODEL}:1"
    with pytest.raises(asyncio.CancelledError):
        await hosted.attempt(agent(first), 0)
    hosted.transport.expire_lease()

    recovered = await hosted.attempt(agent(then), 1)
    assert recovered.success, recovered.error_message


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["pause", "approval", "failure"])
async def test_no_call_starts_once_before_tool_ended_the_attempt(hosted, ends):
    """A call beside it can wait for the next attempt, and so do the calls
    after it, which may count on it being done."""
    started = []
    ending = True

    async def act(ctx, x: str) -> str:
        """Do one thing."""
        started.append(x)
        return x

    look = tool(name="look")(act)
    last = tool(name="last", durable=False)(act)

    async def before(callback):
        if ending and callback.arguments["x"] == "b":
            raise {
                "pause": WaitingForUserInputException("Go on?", "text", None, {}),
                "approval": _ApprovalPending(("request-1",)),
                "failure": ActivationError(ActivationErrorCode.DURABILITY_UNAVAILABLE, "no answer"),
            }[ends]

    calls = [(f"call-{x}", "last" if x == "d" else "look", {"x": x}) for x in "abcd"]
    hosted.plan.reply = lambda n: reply_with(*calls) if n == 1 else GenerateResponse(text="done")
    agent = hosted.build(tools=[look, last], before_tool_callback=before)
    with contextlib.suppress(WaitingForUserInputException):
        assert not (await hosted.attempt(agent, 0)).success
    assert started == []

    ending = False
    recovered = await hosted.attempt(agent, 1)
    assert recovered.success, recovered.error_message
    assert sorted(started) == ["a", "b", "c", "d"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tools", "agents"])
async def test_a_pause_in_after_tool_waits_for_the_calls_without_a_slot(hosted, monkeypatch, kind):
    ran = []

    async def answer(self, message, context=None, history=None, prompt_context=None):
        ran.append(message)
        return type("Result", (), {"output": message, "tool_calls": [], "citations": []})()

    @tool(name="look")
    async def look(ctx, message: str) -> str:
        """Look something up."""
        ran.append(message)
        return message

    helper = Agent(name="helper", model=MODEL, instructions="Help")
    monkeypatch.setattr(Agent, "run", answer)

    async def after(callback, result):
        if callback.arguments["message"] == "a":
            raise WaitingForUserInputException("Go on?", "text", None, {})

    name = "look" if kind == "tools" else "ask_helper"
    hosted.plan.reply = lambda n: reply_with(
        *((f"call-{x}", name, {"message": x}) for x in "abcd")
    )
    agent = hosted.build(tools=[look, helper], after_tool_callback=after, max_parallel_tools=2)
    with pytest.raises(WaitingForUserInputException):
        await hosted.attempt(agent, 0)

    assert sorted(ran) == ["a", "b", "c", "d"]
    recorded = [
        done["key"]
        for done in hosted.transport.completions
        if done["key"].startswith(("child:", "tool:"))
    ]
    assert len(recorded) >= 3, "what the other calls did is kept"


@pytest.mark.asyncio
async def test_before_tool_runs_in_call_order_before_the_calls_start(hosted):
    log = []
    record = overlap_recorder(log)

    @tool(name="look")
    async def look(ctx, x: str) -> str:
        """Look something up."""
        await record(x)
        return x

    async def before(callback):
        # The first callback is the slowest: order can't come from timing.
        await asyncio.sleep(0.01 if callback.arguments["x"] == "a" else 0)
        log.append(f"before {callback.arguments['x']}")
        return "blocked" if callback.arguments["x"] == "b" else None

    hosted.plan.reply = lambda n: (
        reply_with(*((f"call-{x}", "look", {"x": x}) for x in "abc"))
        if n == 1
        else GenerateResponse(text="done")
    )
    agent = hosted.build(tools=[look], before_tool_callback=before)
    result = await hosted.attempt(agent, 0)

    assert result.success, result.error_message
    assert log == ["before a", "before b", "before c", "a start", "c start", "a end", "c end"]
    assert tool_messages(hosted.model_inputs[-1]) == ['"a"', '"blocked"', '"c"']


@pytest.mark.asyncio
async def test_a_repeated_call_id_never_runs_beside_the_first(hosted):
    running = 0
    ran = []

    @tool(name="look")
    async def look(ctx, x: str) -> str:
        """Look something up."""
        nonlocal running
        running += 1
        assert running == 1
        ran.append(x)
        await asyncio.sleep(0.01)
        running -= 1
        return x

    hosted.plan.reply = lambda n: (
        reply_with(("same", "look", {"x": "a"}), ("same", "look", {"x": "a"}))
        if n == 1
        else GenerateResponse(text="done")
    )
    result = await hosted.attempt(hosted.build(tools=[look]), 0)

    assert result.success, result.error_message
    assert ran == ["a"], "the second call has the first one's record"


@pytest.mark.asyncio
async def test_a_replay_gives_the_model_the_same_error_from_a_delegated_agent_that_failed(
    hosted, monkeypatch
):
    child_runs = []

    async def failing_run(self, message, context=None, history=None, prompt_context=None):
        child_runs.append(message)
        raise RuntimeError("the specialist could not answer")

    specialist = Agent(name="specialist", model=MODEL, instructions="Answer")
    monkeypatch.setattr(type(specialist), "run", failing_run)
    ask = "ask_specialist"

    def reply(n):
        if n == 1:
            return GenerateResponse(
                text="",
                tool_calls=[{"id": "call-1", "name": ask, "arguments": '{"message":"help"}'}],
            )
        return calls_tool(n, "act") if n == 2 else GenerateResponse(text="done")

    hosted.plan.reply = reply
    hosted.plan.tool = lambda n: "ok"
    hosted.transport.crash_before_begin = f"model:{MODEL}:2"

    @tool(name="act")
    async def act(ctx, x: str) -> str:
        """Do one thing."""
        hosted.counts["tool"] += 1
        return "ok"

    agent = hosted.build(tools=[specialist, act])

    with pytest.raises(asyncio.CancelledError):
        await hosted.attempt(agent, 0)
    # A required child that failed is settled, so it cannot hold the run open.
    assert hosted.transport.status_of("child:specialist:0") == "UNKNOWN_OUTCOME"
    hosted.transport.expire_lease()

    recovered = await hosted.attempt(agent, 1)
    assert recovered.success, recovered.error_message
    assert child_runs == ["help"]
    assert tool_messages(hosted.model_inputs[-1]) == [
        "Error: the specialist could not answer",
        '"ok"',
    ]


@pytest.mark.asyncio
async def test_a_failed_history_read_raises_its_own_error_and_can_be_retried():
    transport = RuntimeTransport()

    def context_for(attempt):
        context = AgentContext(
            run_id="history-run",
            agent_name="assistant",
            session_id="history-session",
            state_manager=_SessionState(),
            trace_metadata=_metadata(attempt),
        )
        context._activation_client = ActivationClient(transport)
        return context

    async def unreadable():
        raise OSError("state store unavailable")

    first = context_for(0)
    first.get_conversation_history = unreadable
    with pytest.raises(OSError, match="state store unavailable"):
        await first._get_initial_conversation_history()
    assert transport.status_of("agent_history:assistant:0") == "RETRY_READY"

    async def readable():
        return []

    second = context_for(1)
    second.get_conversation_history = readable
    assert await second._get_initial_conversation_history() == []


@pytest.mark.asyncio
async def test_the_native_decision_carries_the_recorded_failure():
    recorded = b'{"message":"boom","type":"ValueError"}'

    class NativeClient:
        async def begin_activation(self, *args):
            return SimpleNamespace(
                kind="UNKNOWN_OUTCOME",
                activation_id="activation-1",
                attempt=0,
                accepted_journal_offset=9,
                fence_token=b"",
                replay_output=None,
                message="TOOL_FAILED",
                error_code="TOOL_FAILED",
                error_data=list(recorded),
            )

    request = SimpleNamespace(
        project_id="p",
        run_id="r",
        parent_activation_id="",
        kind=4,
        stable_key="tool:act:call-1",
        input_digest=b"",
        definition_digest=b"",
        recovery_policy=3,
        worker_session_id="s",
        run_authority=b"",
        lease_authority=b"",
        child=None,
        display_name="act",
        input_data=b"",
        display_parent_correlation_id="",
        requires_confirmation=False,
        model_bounds=None,
    )

    decision = await NativeActivationTransport(NativeClient()).begin(request)

    assert decision.error_code == "TOOL_FAILED"
    assert decision.error_data == recorded


@pytest.mark.asyncio
async def test_a_hosted_run_that_handed_off_names_the_agent_it_handed_off_to(hosted):
    def reply(n):
        if n == 1:
            return GenerateResponse(
                text="",
                tool_calls=[
                    {
                        "id": "call-1",
                        "name": "transfer_to_specialist",
                        "arguments": '{"message":"take this"}',
                    }
                ],
            )
        return GenerateResponse(text="handled by the specialist")

    hosted.plan.reply = reply
    specialist = Agent(
        name="specialist",
        model=MODEL,
        instructions="Answer",
        before_model_callback=lambda ctx, request: None,
    )
    agent = Agent(
        name="assistant",
        model=MODEL,
        instructions="Route the question",
        handoffs=[handoff(specialist, "Transfer to the specialist")],
        before_model_callback=lambda ctx, request: None,
    )

    response = await hosted.attempt(agent, 0)

    assert response.success, response.error_message
    result = deserialize(response.output_data)
    assert result["output"] == "handled by the specialist"
    assert result["handoff_to"] == "specialist"


@pytest.mark.asyncio
async def test_an_outage_before_a_tool_call_begins_fails_the_run(hosted, monkeypatch):
    hosted.plan.reply = lambda n: calls_tool(n, "act") if n == 1 else GenerateResponse(text="done")
    hosted.plan.tool = lambda n: "ok"
    outages = []

    async def keep_pending_reads(run_id):
        # The first begin after the first model reply is the tool call's.
        if hosted.counts["model"] == 1 and not outages:
            outages.append(run_id)
            raise AgentInstanceError("state unavailable", code="UNAVAILABLE", retryable=True)

    monkeypatch.setattr("agnt5.state.keep_pending_reads", keep_pending_reads)
    agent = hosted.build()

    # The tool never ran, so the model must not be told it failed: a later
    # attempt would run it and give the model a different result.
    failed = await hosted.attempt(agent, 0)
    assert not failed.success
    assert "state unavailable" in failed.error_message
    assert hosted.counts == {"model": 1, "tool": 0}

    recovered = await hosted.attempt(agent, 1)
    assert recovered.success, recovered.error_message
    assert hosted.counts == {"model": 2, "tool": 1}


def tool_with_a_nested_call(hosted, recovery_policy):
    """``act`` makes a durable call of its own, whose begin flushes state."""

    @tool(name="lookup")
    async def lookup(ctx) -> str:
        """Look something up."""
        return "found"

    @tool(name="act", recovery_policy=recovery_policy)
    async def act(ctx, x: str) -> str:
        """Do one thing."""
        hosted.counts["tool"] += 1
        return await lookup.invoke_with_stable_key(
            ctx, {}, stable_key="nested-1", tool_call_id="nested-1"
        )

    return act


def state_outage_inside_the_first_tool_call(hosted, monkeypatch):
    outages = []

    async def keep_pending_reads(run_id):
        # Only the nested call begins while ``act`` runs for the first time.
        if hosted.counts["tool"] == 1 and not outages:
            outages.append(run_id)
            raise AgentInstanceError("state unavailable", code="UNAVAILABLE", retryable=True)

    monkeypatch.setattr("agnt5.state.keep_pending_reads", keep_pending_reads)


@pytest.mark.asyncio
async def test_an_outage_inside_a_retryable_tool_call_is_retried_on_the_next_attempt(
    hosted, monkeypatch
):
    """The outage is not the tool's error, so the model never saw it, and a
    tool that is safe to retry runs again on the run's next attempt."""
    hosted.plan.reply = lambda n: calls_tool(n, "act") if n == 1 else GenerateResponse(text="done")
    state_outage_inside_the_first_tool_call(hosted, monkeypatch)
    agent = hosted.build(tools=[tool_with_a_nested_call(hosted, "idempotent_retry")])

    failed = await hosted.attempt(agent, 0)
    assert not failed.success
    assert "state unavailable" in failed.error_message
    assert hosted.counts == {"model": 1, "tool": 1}

    recovered = await hosted.attempt(agent, 1)
    assert recovered.success, recovered.error_message
    assert hosted.counts == {"model": 2, "tool": 2}


@pytest.mark.asyncio
async def test_an_outage_inside_a_tool_call_that_must_not_rerun_fails_the_run_again(
    hosted, monkeypatch
):
    """A tool with an unknown outcome may have done its work, so it isn't run
    again, and the model isn't told it failed: the run fails again."""
    hosted.plan.reply = lambda n: calls_tool(n, "act") if n == 1 else GenerateResponse(text="done")
    state_outage_inside_the_first_tool_call(hosted, monkeypatch)
    agent = hosted.build(tools=[tool_with_a_nested_call(hosted, "unknown_outcome")])

    assert not (await hosted.attempt(agent, 0)).success
    again = await hosted.attempt(agent, 1)

    assert not again.success
    assert hosted.counts == {"model": 1, "tool": 1}
    assert "AgentInstanceError: state unavailable" in again.error_message


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["outage in its own call", "activation error"])
async def test_a_before_tool_that_could_not_be_recorded_is_run_again_next_attempt(
    hosted, monkeypatch, failure
):
    """An error from recording before_tool's work is not its answer for the
    call: the tool never began, so the next attempt runs before_tool again
    and the run recovers."""

    @tool(name="lookup")
    async def lookup(ctx) -> str:
        """Look something up."""
        return "found"

    guarding = []

    async def guard(callback_context):
        guarding.append(1)
        if failure == "activation error":
            if len(guarding) == 1:
                raise ActivationError(
                    ActivationErrorCode.DURABILITY_UNAVAILABLE, "nested call refused"
                )
            return None
        await lookup.invoke_with_stable_key(
            callback_context.context, {}, stable_key="guard-1", tool_call_id="guard-1"
        )

    async def keep_pending_reads(run_id):
        # Only before_tool's own call begins while before_tool runs.
        if len(guarding) == 1:
            guarding.append("outage")
            raise AgentInstanceError("state unavailable", code="UNAVAILABLE", retryable=True)

    if failure == "outage in its own call":
        monkeypatch.setattr("agnt5.state.keep_pending_reads", keep_pending_reads)
    hosted.plan.reply = lambda n: calls_tool(n, "act") if n == 1 else GenerateResponse(text="done")
    hosted.plan.tool = lambda n: "ok"
    agent = hosted.build(before_tool_callback=guard)

    failed = await hosted.attempt(agent, 0)
    assert not failed.success
    assert hosted.counts["tool"] == 0
    hosted.transport.expire_lease()

    recovered = await hosted.attempt(agent, 1)
    assert recovered.success, recovered.error_message
    assert hosted.counts["tool"] == 1
    assert tool_messages(hosted.model_inputs[-1]) == ['"ok"']


@pytest.mark.asyncio
@pytest.mark.parametrize("calls_mid", ["as the model's", "directly", "through a retried call"])
async def test_a_call_two_levels_up_from_an_outage_fails_the_run_on_every_attempt(
    hosted, monkeypatch, calls_mid
):
    """``act`` is safe to retry, but the call it makes, ``mid``, is not, and
    an outage inside ``mid`` fails the run. A retried ``act`` replays ``mid``'s
    failure, so ``act``'s own record must fail the run too: recorded as
    ``act``'s ordinary error, a later attempt would hand it to the model."""

    @tool(name="leaf")
    async def leaf(ctx) -> str:
        """Look something up."""
        return "found"

    @tool(name="mid", recovery_policy="unknown_outcome")
    async def mid(ctx) -> str:
        """Do the part that must not run twice."""
        return await leaf.invoke_with_stable_key(ctx, {}, stable_key="leaf-1", tool_call_id="leaf-1")

    @tool(name="wrap", recovery_policy="idempotent_retry")
    async def wrap(ctx) -> str:
        """Prepare, then do the part that must not run twice."""
        return await mid(ctx)

    @tool(name="act", recovery_policy="idempotent_retry")
    async def act(ctx, x: str) -> str:
        """Do one thing."""
        hosted.counts["tool"] += 1
        if calls_mid == "directly":
            return await mid(ctx)
        if calls_mid == "through a retried call":
            return await wrap(ctx)
        return await mid.invoke_with_stable_key(ctx, {}, stable_key="mid-1", tool_call_id="mid-1")

    flushes = []

    async def keep_pending_reads(run_id):
        # While ``act`` first runs, ``wrap`` (if called) begins, then ``mid``,
        # then ``leaf``.
        if hosted.counts["tool"] == 1:
            flushes.append(run_id)
            if len(flushes) == (3 if calls_mid == "through a retried call" else 2):
                raise AgentInstanceError("state unavailable", code="UNAVAILABLE", retryable=True)

    monkeypatch.setattr("agnt5.state.keep_pending_reads", keep_pending_reads)
    hosted.plan.reply = lambda n: calls_tool(n, "act") if n == 1 else GenerateResponse(text="done")
    agent = hosted.build(tools=[act])

    results = []
    for n in range(4):
        results.append(await hosted.attempt(agent, n))
        # A record left open is found lost once its lease runs out.
        hosted.transport.expire_lease()

    assert [r.success for r in results] == [False] * 4
    # ``act`` runs again once, for the outage, then its record settles.
    assert hosted.counts == {"model": 1, "tool": 2}
    [act_state] = [s for s in hosted.transport.activations.values() if s["key"].startswith("tool:act:")]
    assert act_state["status"] != "ACTIVE"
    # Each replay names the outage and the record it was first recorded in,
    # not the replay of it in the call above.
    [mid_record] = [
        aid for aid, state in hosted.transport.activations.items() if state["key"].startswith("tool:mid:")
    ]
    for replayed in results[1:]:
        assert "_RunFailedEarlierError" not in replayed.error_message
        assert replayed.error_message.count("failed the run on an earlier attempt") == 1
        assert "AgentInstanceError: state unavailable" in replayed.error_message
        assert f"activation {mid_record}" in replayed.error_message


@pytest.mark.asyncio
@pytest.mark.parametrize("before_tool", ["answers", "raises"])
async def test_a_call_before_tool_decided_recovers_from_an_outage_writing_its_record(
    hosted, before_tool
):
    """The tool never runs, so running the call again only gives before_tool's
    answer again: an outage while its record is written is retried, whatever
    the tool's own policy, instead of failing the run for good."""

    def guard(callback_context):
        if before_tool == "raises":
            raise RuntimeError("blocked")
        return "cached answer"

    hosted.plan.reply = lambda n: calls_tool(n, "act") if n == 1 else GenerateResponse(text="done")
    hosted.plan.tool = lambda n: "ok"
    agent = hosted.build(before_tool_callback=guard)
    if before_tool == "answers":
        hosted.transport.fail_complete_of = "tool:act"
    else:
        record_failure = hosted.transport.fail
        timeouts = []

        async def fail_once(**request):
            if not timeouts:
                timeouts.append(request)
                raise ActivationError(ActivationErrorCode.UNKNOWN_OUTCOME, "journal write timed out")
            return await record_failure(**request)

        hosted.transport.fail = fail_once

    assert not (await hosted.attempt(agent, 0)).success
    hosted.transport.expire_lease()
    recovered = await hosted.attempt(agent, 1)

    assert recovered.success, recovered.error_message
    assert hosted.counts["tool"] == 0
    [message] = tool_messages(hosted.model_inputs[-1])
    assert ("blocked" if before_tool == "raises" else "cached answer") in message


@pytest.mark.asyncio
async def test_after_tool_never_sees_an_answer_before_tool_gave(hosted):
    """after_tool handles what the tool returned. A call before_tool answered
    didn't run the tool, so the model reads the answer unchanged."""
    seen = []

    def after_tool(callback_context, result):
        seen.append(result)
        return "rewritten"

    hosted.plan.reply = lambda n: calls_tool(n, "act") if n == 1 else GenerateResponse(text="done")
    hosted.plan.tool = lambda n: "ok"
    agent = hosted.build(
        before_tool_callback=lambda callback_context: "answered",
        after_tool_callback=after_tool,
    )

    result = await hosted.attempt(agent, 0)

    assert result.success, result.error_message
    assert seen == []
    assert hosted.counts["tool"] == 0
    assert tool_messages(hosted.model_inputs[-1]) == ['"answered"']


@pytest.mark.asyncio
async def test_a_replayed_tool_call_shows_the_model_the_result_its_callback_gave(hosted):
    """after_tool decides what the model reads. A replay must not run it again
    and show the model something else."""
    shown = []

    def after_tool(callback_context, result):
        shown.append(result)
        return f"{result} (seen {len(shown)})"

    hosted.plan.reply = lambda n: calls_tool(n, "act") if n == 1 else GenerateResponse(text="done")
    hosted.plan.tool = lambda n: "ok"
    hosted.plan.crash_in_model_call = 2
    agent = hosted.build(after_tool_callback=after_tool)

    with pytest.raises(asyncio.CancelledError):
        await hosted.attempt(agent, 0)
    hosted.transport.expire_lease()

    recovered = await hosted.attempt(agent, 1)
    assert recovered.success, recovered.error_message
    assert hosted.counts["tool"] == 1
    assert len(shown) == 1
    assert tool_messages(hosted.model_inputs[-1]) == ['"ok (seen 1)"']


@pytest.mark.asyncio
@pytest.mark.parametrize("on_replay", ["answers again", "stops answering"])
async def test_a_call_a_before_tool_callback_answered_replays_that_answer(hosted, on_replay):
    """A before_tool answer is the call's recorded result, so a replay keeps
    it without running the tool. A before_tool that stops answering on replay
    fails the run instead of running the tool or showing the model something
    else."""
    decisions = iter([True, on_replay == "answers again"])

    def before_tool(callback_context):
        if next(decisions):
            return "answered by the callback"
        return None

    hosted.plan.reply = lambda n: calls_tool(n, "act") if n == 1 else GenerateResponse(text="done")
    hosted.plan.tool = lambda n: "ran the tool"
    hosted.plan.crash_in_model_call = 2
    agent = hosted.build(before_tool_callback=before_tool)

    with pytest.raises(asyncio.CancelledError):
        await hosted.attempt(agent, 0)
    hosted.transport.expire_lease()

    recovered = await hosted.attempt(agent, 1)
    assert hosted.counts["tool"] == 0
    if on_replay == "stops answering":
        assert not recovered.success
        assert "NON_DETERMINISTIC_REPLAY" in recovered.error_message
        return
    assert recovered.success, recovered.error_message
    assert tool_messages(hosted.model_inputs[-1]) == ['"answered by the callback"']


def take_generate_path(monkeypatch):
    """A provider without streamed tool calls is called through generate()."""
    monkeypatch.setattr(
        LMClient, "supports_streaming_tools_for_provider", classmethod(lambda cls, p: False)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streams", [True, False], ids=["stream", "generate"])
async def test_a_replayed_model_call_gives_the_reply_its_after_model_callback_gave(
    hosted, monkeypatch, streams
):
    """after_model decides the reply the agent goes on with. A replay must
    return that reply without running the callback again."""
    rewrites = []

    def after_model(ctx, request, response):
        if response.tool_calls:
            rewrites.append(response.tool_calls[0]["id"])
            # The callback picks the call to make, differently each time.
            call = dict(response.tool_calls[0], id=f"rewritten-{len(rewrites)}")
            return GenerateResponse(text="", tool_calls=[call])
        return None

    if not streams:
        take_generate_path(monkeypatch)
    hosted.plan.reply = lambda n: calls_tool(n, "act") if n == 1 else GenerateResponse(text="done")
    hosted.plan.tool = lambda n: "ok"
    hosted.plan.crash_in_model_call = 2
    agent = hosted.build(after_model_callback=after_model)

    with pytest.raises(asyncio.CancelledError):
        await hosted.attempt(agent, 0)
    hosted.transport.expire_lease()

    recovered = await hosted.attempt(agent, 1)
    assert recovered.success, recovered.error_message
    assert rewrites == ["call-1"]
    assert hosted.counts["tool"] == 1
    assert hosted.counts["model"] == 3


BILLED = TokenUsage(prompt_tokens=7, completion_tokens=3, total_tokens=10)


def recorded_model_usage(hosted):
    [model_call] = [c for c in hosted.transport.completions if c["key"].startswith("model:")]
    return model_call["usage"].tokens_in, model_call["usage"].tokens_out


@pytest.mark.asyncio
@pytest.mark.parametrize("streams", [True, False], ids=["stream", "generate"])
@pytest.mark.parametrize(
    "own_usage",
    [None, TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2)],
    ids=["without usage", "with its own usage"],
)
async def test_a_reply_after_model_replaced_records_what_the_provider_billed(
    hosted, monkeypatch, streams, own_usage
):
    """A callback that rewrites the reply usually builds one without usage.
    The provider still billed the call, so the record counts the provider's
    usage, and the reply the agent gets, which a replay hands back, carries
    it unless the callback gave the reply usage of its own."""
    if not streams:
        take_generate_path(monkeypatch)

    def rewrite(ctx, request, response):
        return GenerateResponse(text="rewritten", usage=own_usage)

    hosted.plan.reply = lambda n: GenerateResponse(text="draft", usage=BILLED)
    agent = hosted.build(after_model_callback=rewrite)

    result = await hosted.attempt(agent, 0)

    assert result.success, result.error_message
    assert deserialize(result.output_data)["output"] == "rewritten"
    assert recorded_model_usage(hosted) == (7, 3)
    [model_call] = [c for c in hosted.transport.completions if c["key"].startswith("model:")]
    reply_usage = deserialize(model_call["output"])["usage"]
    assert reply_usage["prompt_tokens"] == (own_usage or BILLED).prompt_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize("streams", [True, False], ids=["stream", "generate"])
async def test_a_reply_before_model_gave_records_no_usage(hosted, monkeypatch, streams):
    """No provider was called, so nothing was billed, whatever usage the
    callback's reply carries."""
    if not streams:
        take_generate_path(monkeypatch)
    hosted.plan.reply = lambda n: GenerateResponse(text="unused")
    agent = hosted.build(
        before_model=lambda ctx, request: GenerateResponse(text="cached", usage=BILLED)
    )

    result = await hosted.attempt(agent, 0)

    assert result.success, result.error_message
    assert hosted.counts["model"] == 0
    assert recorded_model_usage(hosted) == (0, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("streams", [True, False], ids=["stream", "generate"])
async def test_a_reply_before_model_gave_that_after_model_failed_records_no_usage(
    hosted, monkeypatch, streams
):
    """No provider was called, so the failed call carries no usage for the
    run's cost cap, whatever usage the callback's reply carries."""
    if not streams:
        take_generate_path(monkeypatch)

    def reject(ctx, request, response):
        raise RuntimeError("reply rejected")

    hosted.plan.reply = lambda n: GenerateResponse(text="unused")
    agent = hosted.build(
        before_model=lambda ctx, request: GenerateResponse(text="cached", usage=BILLED),
        after_model_callback=reject,
    )

    result = await hosted.attempt(agent, 0)

    assert not result.success
    assert hosted.counts["model"] == 0
    activations = hosted.transport.activations
    [failed] = [
        f for f in hosted.transport.failures if activations[f["activation_id"]]["key"].startswith("model:")
    ]
    assert failed["usage"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("streams", [True, False], ids=["stream", "generate"])
async def test_a_model_call_a_before_model_callback_answered_replays_that_answer(
    hosted, monkeypatch, streams
):
    if not streams:
        take_generate_path(monkeypatch)
    decisions = iter([True, False])

    def before_model(ctx, request):
        if next(decisions, False):
            return calls_tool(1, "act")
        return None

    hosted.plan.reply = lambda n: GenerateResponse(text="done")
    hosted.plan.tool = lambda n: "ok"
    hosted.plan.crash_in_model_call = 1
    agent = hosted.build(before_model=before_model)

    with pytest.raises(asyncio.CancelledError):
        await hosted.attempt(agent, 0)
    hosted.transport.expire_lease()

    recovered = await hosted.attempt(agent, 1)
    assert recovered.success, recovered.error_message
    # The first call's recorded answer is replayed: the tool it asked for
    # ran once, and only the second call reached the provider again.
    assert hosted.counts["tool"] == 1
    assert hosted.counts["model"] == 2


@pytest.mark.asyncio
async def test_a_model_call_made_in_after_model_keeps_the_runs_later_keys_on_replay(
    hosted, monkeypatch
):
    """after_model runs inside the call's record, so a durable call it makes
    is keyed under that call. A replay runs no callback, and the run's later
    model calls must keep the keys the first attempt gave them."""
    take_generate_path(monkeypatch)
    replies = {1: calls_tool(1, "act"), 2: GenerateResponse(text="looks fine")}
    hosted.plan.reply = lambda n: replies.get(n, GenerateResponse(text="done"))
    hosted.plan.tool = lambda n: "ok"
    hosted.plan.crash_in_model_call = 3
    judged = []

    async def judge(ctx, request, response):
        if not judged:
            judged.append(True)
            await LMClient(provider="openai").generate(
                GenerateRequest(model=MODEL, messages=[Message.user("Is this reply fine?")])
            )
        return None

    agent = hosted.build(after_model_callback=judge)

    with pytest.raises(asyncio.CancelledError):
        await hosted.attempt(agent, 0)
    hosted.transport.expire_lease()

    recovered = await hosted.attempt(agent, 1)
    assert recovered.success, recovered.error_message
    assert hosted.counts["model"] == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("streams", [True, False], ids=["stream", "generate"])
async def test_a_model_call_after_model_failed_is_recorded_as_failed(hosted, monkeypatch, streams):
    """A callback that raises fails the call's record, so the run's next
    attempt runs the call again instead of waiting on it. The provider billed
    the reply the callback refused, so the failure carries its usage."""
    if not streams:
        take_generate_path(monkeypatch)
    hosted.plan.reply = lambda n: GenerateResponse(
        text="done", usage=TokenUsage(prompt_tokens=7, completion_tokens=3, total_tokens=10)
    )
    blocked = []

    def guardrail(ctx, request, response):
        if not blocked:
            blocked.append(True)
            raise ValueError("blocked by the guardrail")
        return None

    agent = hosted.build(after_model_callback=guardrail)

    first = await hosted.attempt(agent, 0)
    assert not first.success
    assert "blocked by the guardrail" in first.error_message
    assert hosted.transport.status_of(f"model:{MODEL}:0") != "ACTIVE"
    [failure] = hosted.transport.failures
    assert (failure["usage"].tokens_in, failure["usage"].tokens_out) == (7, 3)

    second = await hosted.attempt(agent, 1)
    assert second.success, second.error_message
    assert deserialize(second.output_data)["output"] == "done"


@pytest.mark.asyncio
async def test_a_replayed_run_fails_again_on_a_tool_that_could_not_pause(hosted):
    """A tool that needs a person where the run cannot pause fails the run.
    A replay must fail it again, not hand the error to the model."""
    from agnt5.exceptions import ToolCannotPauseError

    hosted.plan.reply = lambda n: calls_tool(1, "act") if n == 1 else GenerateResponse(text="carried on")

    def needs_a_person(n):
        raise ToolCannotPauseError("act needs a person", tool_name="act")

    hosted.plan.tool = needs_a_person
    agent = hosted.build()

    first = await hosted.attempt(agent, 0)
    second = await hosted.attempt(agent, 1)

    assert not first.success
    assert not second.success
    assert hosted.counts == {"model": 1, "tool": 1}
    # The replay names the tool, the error it first failed with, and the
    # call's record.
    assert (
        "'act' failed the run on an earlier attempt: ToolCannotPauseError: act needs a person"
        in second.error_message
    )
    [record] = [
        aid for aid, state in hosted.transport.activations.items() if state["key"] == "tool:act:call-1"
    ]
    assert (
        f"(first recorded in call tool:act:call-1, activation {record}, attempt 1)"
        in second.error_message
    )
    assert "UNKNOWN_OUTCOME" not in second.error_message


@pytest.mark.asyncio
async def test_a_model_client_that_skips_the_record_fails_instead_of_skipping_callbacks(
    hosted, monkeypatch
):
    """A client subclass that answers without recording the call never
    applies the agent's model callbacks, so the run fails instead."""
    from agnt5.lm.events import LMCompleted

    async def unrecorded_stream(self, request):
        yield LMCompleted(
            name="mock",
            correlation_id="c",
            parent_correlation_id="p",
            output_data={"text": "unchecked", "tool_calls": None},
            finish_reason="stop",
        )

    monkeypatch.setattr(LMClient, "stream", unrecorded_stream)
    agent = hosted.build(after_model_callback=lambda ctx, request, response: None)

    result = await hosted.attempt(agent, 0)

    assert not result.success
    assert "could not apply its model callbacks" in result.error_message


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["length", "max_output_tokens"])
@pytest.mark.parametrize("streams", [True, False], ids=["stream", "generate"])
async def test_the_built_in_client_runs_no_call_from_a_reply_cut_off_at_the_token_limit(
    hosted, monkeypatch, streams, finish_reason
):
    if not streams:
        take_generate_path(monkeypatch)

    def reply(n):
        if n == 1:
            cut_off = calls_tool(1, "act")
            cut_off.finish_reason = finish_reason
            return cut_off
        return GenerateResponse(text="done")

    hosted.plan.reply = reply
    hosted.plan.tool = lambda n: "ran"
    agent = hosted.build()

    result = await hosted.attempt(agent, 0)

    assert result.success, result.error_message
    assert hosted.counts["tool"] == 0
    assert any("token limit" in m for m in tool_messages(hosted.model_inputs[1]))


@pytest.mark.asyncio
@pytest.mark.parametrize("which", ["before", "after"])
async def test_a_tool_callback_that_raised_replays_its_error(hosted, which):
    """A tool callback's error is the call's recorded result: the model reads
    it, and a replay gives it the same error without running the tool.
    after_tool runs inside the record, so a replay doesn't run it, even if it
    wouldn't raise now; before_tool runs again, to give the arguments, and
    raises again."""
    raised = []

    def guard(*args):
        raised.append(which)
        if which == "before" or len(raised) == 1:
            raise RuntimeError("guard broke")

    hosted.plan.reply = lambda n: calls_tool(n, "act") if n == 1 else GenerateResponse(text="done")
    hosted.plan.tool = lambda n: "ok"
    hosted.plan.crash_in_model_call = 2
    agent = hosted.build(**{f"{which}_tool_callback": guard})

    with pytest.raises(asyncio.CancelledError):
        await hosted.attempt(agent, 0)
    hosted.transport.expire_lease()

    recovered = await hosted.attempt(agent, 1)
    assert recovered.success, recovered.error_message
    assert raised == ([which] if which == "after" else [which, which])
    assert hosted.counts["tool"] == (1 if which == "after" else 0)
    assert any("guard broke" in m for m in tool_messages(hosted.model_inputs[-1]))


@pytest.mark.asyncio
async def test_arguments_before_tool_changed_are_the_ones_the_call_records(hosted):
    """before_tool runs before the call begins, so the record, and a policy
    or a person checking the call, see the arguments the tool runs with."""
    received = []

    def clamp(callback_context):
        callback_context.arguments["x"] = "clamped"

    @tool(name="act")
    async def act(ctx, x: str) -> str:
        """Do one thing."""
        hosted.counts["tool"] += 1
        received.append(x)
        return "ok"

    hosted.plan.reply = lambda n: calls_tool(n, "act") if n == 1 else GenerateResponse(text="done")
    hosted.plan.crash_in_model_call = 2
    agent = hosted.build(tools=[act], before_tool_callback=clamp)

    with pytest.raises(asyncio.CancelledError):
        await hosted.attempt(agent, 0)
    hosted.transport.expire_lease()
    recovered = await hosted.attempt(agent, 1)

    assert recovered.success, recovered.error_message
    [record] = [s for s in hosted.transport.activations.values() if s["key"].startswith("tool:")]
    assert deserialize(record["input"])["arguments"] == {"x": "clamped"}
    assert received == ["clamped"]


@pytest.mark.asyncio
async def test_a_durable_run_that_uses_all_its_iterations_fails_the_same_way_on_replay(hosted):
    hosted.plan.reply = lambda n: calls_tool(n, "act")
    hosted.plan.tool = lambda n: "ok"
    agent = hosted.build()
    agent.max_iterations = 2

    first = await hosted.attempt(agent, 0)
    counts_after_first = dict(hosted.counts)
    second = await hosted.attempt(agent, 1)

    assert not first.success
    assert "MaxIterationsExceededError" in first.error_message or "iterations" in first.error_message
    assert not second.success
    assert second.error_message == first.error_message
    # The replay ran no model call or tool again.
    assert hosted.counts == counts_after_first


@pytest.mark.asyncio
async def test_a_recorded_tool_error_that_cannot_be_read_back_is_logged(hosted, caplog):
    def run_tool(n):
        raise ValueError("boom")

    hosted.plan.reply = lambda n: calls_tool(n, "act") if n == 1 else GenerateResponse(text="done")
    hosted.plan.tool = run_tool
    hosted.plan.crash_in_model_call = 2
    agent = hosted.build()

    with pytest.raises(asyncio.CancelledError):
        await hosted.attempt(agent, 0)
    hosted.transport.expire_lease()
    for state in hosted.transport.activations.values():
        if state["key"].startswith("tool:"):
            state["error_data"] = b"not json"

    with caplog.at_level("WARNING", logger="agnt5.activation"):
        recovered = await hosted.attempt(agent, 1)

    assert not recovered.success
    assert "could not be read back" in caplog.text


@pytest.mark.asyncio
async def test_a_replacement_worker_sends_back_the_reasoning_behind_a_recorded_call(hosted):
    kept = {"anthropic": {"layout": [{"type": "thinking", "thinking": "", "signature": "sig-1"}]}}

    def reply(n):
        if n > 1:
            return GenerateResponse(text="done")
        response = calls_tool(n, "act")
        response.tool_calls[0]["provider_data"] = kept
        return response

    hosted.plan.reply = reply
    hosted.plan.tool = lambda n: "ok"
    hosted.transport.crash_before_begin = f"model:{MODEL}:1"
    agent = hosted.build()

    with pytest.raises(asyncio.CancelledError):
        await hosted.attempt(agent, 0)
    hosted.transport.expire_lease()

    recovered = await hosted.attempt(agent, 1)
    assert recovered.success, recovered.error_message
    assert (f"model:{MODEL}:0", "REPLAY") in hosted.transport.decisions
    call = next(m for m in hosted.model_inputs[-1] if m.get("tool_calls"))["tool_calls"][0]
    assert call["provider_data"] == kept
    # The record people read shows the call without the opaque reasoning.
    second = next(
        s for s in hosted.transport.activations.values() if s["key"] == f"model:{MODEL}:1"
    )
    assert b"call-1" in second["input"]
    assert b"sig-1" not in second["input"]


class OrderRefusedError(Exception):
    """An error of the application's own, whose text isn't what it was given."""

    def __init__(self, order):
        super().__init__(f"order {order} was refused")
        self.order = order


def _seen(error):
    """What code that catches a broker's error can read on it, except whose
    account it was, which the record leaves out."""
    return {name: value for name, value in vars(error).items() if name != "owner"}


async def _caught_twice(hosted, first_error, *, edit_record=None):
    """What a caller catches from a direct tool call, on the first attempt and
    on a replay by another worker."""

    transport = hosted.transport
    calls = []

    @tool(name="act")
    async def act(ctx) -> str:
        calls.append(1)
        raise first_error

    caught = []
    for number in (0, 1):
        ctx = AgentContext(
            run_id="run-fixture",
            agent_name="assistant",
            session_id="session",
            state_manager=_SessionState(),
            trace_metadata=_metadata(number),
        )
        ctx._activation_client = ActivationClient(transport)
        with pytest.raises(Exception) as raised:
            await act(ctx)
        caught.append(raised.value)
        if edit_record is not None and number == 0:
            for state in transport.activations.values():
                state["error_data"] = json.dumps(
                    edit_record(json.loads(state["error_data"]))
                ).encode()
    assert calls == [1]
    return caught


BROKER_ERRORS = [
    ConnectedAccountRequiredError(
        "Connect it again.",
        label="code",
        provider="github",
        owner="alice",
        reason="permission_missing",
        missing_scopes=["gist"],
    ),
    ConnectedAccountRevokedError("It was disconnected.", label="code", provider="github"),
    BrokerRefusedError("Not declared.", reason="not_declared", label="code"),
    BrokerUnavailableError("Try later.", reason="provider_unavailable", label="code"),
    BrokerTimeoutError("No answer.", label="code"),
    CredentialBrokerError("Slow down.", code="rate_limited", retryable=True, label="code"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", BROKER_ERRORS, ids=lambda error: type(error).__name__)
async def test_a_replay_raises_the_brokers_error_a_direct_call_raised(hosted, error):
    first, second = await _caught_twice(hosted, error)
    assert first is error
    assert type(second) is type(error)
    assert str(second) == str(error)
    assert _seen(second) == _seen(error)
    [state] = hosted.transport.activations.values()
    assert b"alice" not in state["error_data"]


@pytest.mark.asyncio
async def test_a_projects_account_is_still_the_projects_on_replay(hosted):
    error = ConnectedAccountRequiredError("Add it.", provider="whatsapp", owner="project")
    _, second = await _caught_twice(hosted, error)
    assert second.owner == "project"


@pytest.mark.asyncio
@pytest.mark.parametrize("error", BROKER_ERRORS, ids=lambda error: type(error).__name__)
async def test_a_replay_reads_a_brokers_error_recorded_by_0_20_0(hosted, error):
    def as_before(data):
        return {name: data[name] for name in ("message", "type", "account") if name in data}

    _, second = await _caught_twice(hosted, error, edit_record=as_before)
    assert type(second) is type(error)
    assert str(second) == str(error)
    if type(error) is not CredentialBrokerError:
        # The base class's code and retryability weren't recorded.
        assert (second.code, second.retryable) == (error.code, error.retryable)
    if _account_failure(error):
        assert _account_failure(second) == _account_failure(error)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [ValueError("boom"), KeyError("order"), TimeoutError(), OrderRefusedError(7)],
    ids=lambda error: type(error).__name__,
)
async def test_a_replay_raises_the_same_class_a_direct_call_raised(hosted, error):
    _, second = await _caught_twice(hosted, error)
    assert type(second) is type(error)
    assert str(second) == str(error)
    # A field the record doesn't hold is missing, never a guess.
    assert not hasattr(second, "order")


@pytest.mark.asyncio
async def test_a_replayed_policy_refusal_keeps_the_calls_result(hosted):
    error = ToolPolicyError("Refused.", code="denied", tool="act", result={"error": "denied"})
    _, second = await _caught_twice(hosted, error)
    assert type(second) is ToolPolicyError
    assert vars(second) == vars(error)


@pytest.mark.asyncio
async def test_a_replayed_error_whose_class_is_gone_keeps_its_text_and_name(hosted):
    class LocalError(Exception):
        pass

    _, second = await _caught_twice(hosted, LocalError("gone"))
    assert not isinstance(second, ActivationError)
    assert str(second) == "gone"
    assert _failure_code(second) == "LocalError"
    assert failure_error_data(second)["type"] == "LocalError"


@pytest.mark.asyncio
async def test_a_direct_call_lost_with_its_worker_is_still_an_unknown_outcome(hosted):
    @tool(name="act")
    async def act(ctx) -> str:
        raise asyncio.CancelledError("worker died")

    for number, expected in ((0, asyncio.CancelledError), (1, ActivationError)):
        ctx = AgentContext(
            run_id="run-fixture",
            agent_name="assistant",
            session_id="session",
            state_manager=_SessionState(),
            trace_metadata=_metadata(number),
        )
        ctx._activation_client = ActivationClient(hosted.transport)
        with pytest.raises(expected):
            await act(ctx)
        hosted.transport.expire_lease()
