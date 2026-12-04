"""A keyed agent's confirmation tool under the platform's tool policy.

On a keyed agent's run started with the tool policy on, the runtime decides a
``confirmation=True`` tool's call before the tool runs: it holds the call for a
person's approval, runs it once approved, and refuses it once rejected. The
worker learns the decision from the call's begin, so these tests drive the real
activation client over a scripted transport that answers as the runtime does.
"""

import json
from unittest.mock import AsyncMock

import pytest

from agnt5 import Agent, ApprovalRejectedError, Context, ToolPolicyError, tool
from agnt5.activation import (
    ActivationClient,
    ActivationCompletionReceipt,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationFailureReceipt,
    ActivationKind,
    ApprovalWaitReceipt,
    activation_id,
)
from agnt5.agent import AgentContext, AgentRegistry
from agnt5.lm import GenerateRequest, GenerateResponse, LanguageModel, TokenUsage
from agnt5.tool import ToolRegistry

REJECTED = b'{"error":"rejected"}'


@pytest.fixture(autouse=True)
def clear_registries():
    ToolRegistry.clear()
    AgentRegistry.clear()
    yield
    ToolRegistry.clear()
    AgentRegistry.clear()


class ToolCallingModel(LanguageModel):
    """Proposes the scripted tool calls once, then answers "done"."""

    def __init__(self, tool_calls):
        self.tool_calls = tool_calls
        self.requests: list[GenerateRequest] = []

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        self.requests.append(request)
        usage = TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2)
        if len(self.requests) == 1:
            return GenerateResponse(text="", tool_calls=self.tool_calls, usage=usage)
        return GenerateResponse(text="done", tool_calls=None, usage=usage)

    async def stream(self, request: GenerateRequest):
        raise NotImplementedError
        yield  # pragma: no cover

    def shown_after_tools(self) -> str:
        return repr([request.messages for request in self.requests[1:]])


class PolicyTransport:
    """Answers begins as the runtime does for a stamped run.

    ``decide`` maps a tool's name to the outcome its begin gets; every other
    begin, and every tool it doesn't name, executes.
    """

    def __init__(self, decide=None):
        self.decide = decide or {}
        self.begins = []
        self.commits = []

    async def begin(self, request):
        self.begins.append(request)
        identity = activation_id(
            request.project_id,
            request.run_id,
            request.parent_activation_id,
            request.kind,
            request.stable_key,
        )
        outcome = self.decide.get(request.display_name) if request.kind is ActivationKind.TOOL else None
        if outcome == "approval_required":
            return ActivationDecision(
                kind=ActivationDecisionKind.APPROVAL_REQUIRED,
                activation_id=identity,
                attempt=0,
                accepted_journal_offset=0,
                request_id=f"request-{request.stable_key}",
            )
        if outcome == "rejected":
            return ActivationDecision(
                kind=ActivationDecisionKind.DENIED,
                activation_id=identity,
                attempt=0,
                accepted_journal_offset=0,
                policy_result=REJECTED,
                policy_reason="rejected",
            )
        return ActivationDecision(
            kind=ActivationDecisionKind.EXECUTE,
            activation_id=identity,
            attempt=1,
            accepted_journal_offset=len(self.begins),
            fence_token=b"fence",
        )

    async def complete(self, *, activation_id, attempt, **_kwargs):
        return ActivationCompletionReceipt(
            activation_id=activation_id, attempt=attempt, accepted_journal_offset=99
        )

    async def fail(self, *, activation_id, attempt, **_kwargs):
        return ActivationFailureReceipt(
            activation_id=activation_id,
            attempt=attempt,
            accepted_journal_offset=99,
            status="FAILED",
        )

    async def commit_approval_wait(self, **kwargs):
        self.commits.append(kwargs)
        return ApprovalWaitReceipt(wait_id="wait-1", accepted_journal_offset=50)


def trace_metadata(component_name: str, **extra) -> dict:
    metadata = {
        "durable_activation_v1": "true",
        "project_id": "project-1",
        "component_name": component_name,
        "worker_session_id": "worker-session-1",
        "run_authority": "run-authority",
        "lease_authority": "lease-authority",
        "activation_definition_version": "v1",
        "activation_artifact_sha256": "00" * 32,
        "activation_definition_config": '["object",[]]',
    }
    metadata.update(extra)
    return metadata


def agent_context(transport, **metadata) -> AgentContext:
    ctx = AgentContext(
        run_id="run-1",
        agent_name="pr-followup",
        trace_metadata=trace_metadata("pr-followup", **metadata),
    )
    ctx._activation_client = ActivationClient(transport)
    ctx._emit_checkpoint_async = AsyncMock()
    return ctx


def review_tools():
    ran = []

    @tool(confirmation=True)
    async def request_review(ctx: Context, pr: int) -> str:
        """Ask for a review."""
        ran.append(("request_review", pr))
        return f"review requested on {pr}"

    @tool
    async def read_pr(ctx: Context, pr: int) -> str:
        """Read a pull request."""
        ran.append(("read_pr", pr))
        return f"pr {pr} is open"

    return request_review, read_pr, ran


def call(call_id: str, name: str, **arguments) -> dict:
    return {"id": call_id, "name": name, "arguments": json.dumps(arguments)}


# PERM-65: a rejected call's result


@pytest.mark.asyncio
async def test_a_rejected_call_returns_the_platforms_result_to_the_model():
    _request_review, read_pr, ran = review_tools()

    @tool(recovery_policy="idempotent_retry")
    async def comment(ctx: Context, pr: int) -> str:
        """Comment on a pull request."""
        ran.append(("comment", pr))
        return "commented"

    model = ToolCallingModel([call("call-1", "comment", pr=42)])
    agent = Agent(name="pr-followup", model=model, instructions="Follow up.", tools=[comment, read_pr])
    ctx = agent_context(PolicyTransport({"comment": "rejected"}))

    result = await agent.run("Follow up on 42", context=ctx)

    assert result.output == "done"
    assert ran == [], "the rejected call never ran"
    shown = model.shown_after_tools()
    assert '"error"' in shown and '"rejected"' in shown
    assert "Error:" not in shown, "a refusal is the call's result, not a tool error"


@pytest.mark.asyncio
async def test_a_rejected_call_raises_from_your_own_code():
    @tool(recovery_policy="idempotent_retry")
    async def comment(ctx: Context, pr: int) -> str:
        """Comment on a pull request."""
        raise AssertionError("a rejected call must not run")

    ctx = Context(
        run_id="run-1",
        correlation_id="corr-1",
        parent_correlation_id="parent-1",
        trace_metadata=trace_metadata("pr-followup"),
    )
    ctx._activation_client = ActivationClient(PolicyTransport({"comment": "rejected"}))

    with pytest.raises(ApprovalRejectedError) as raised:
        await comment(ctx, pr=42)

    error = raised.value
    assert isinstance(error, ToolPolicyError)
    assert error.code == "rejected"
    assert error.retryable is False
    assert error.tool == "comment"
    assert error.step_id
    assert error.decided_by is None
    assert error.result == {"error": "rejected"}


# The stamped instance turn


class RecordingWorker:
    def __init__(self):
        self.event_types = []

    def emit_event_sync(self, *, event_type, **kwargs):
        self.event_types.append(event_type)

    async def emit_event_async(self, *, event_type, **kwargs):
        self.event_types.append(event_type)

    async def emit_event_batch_async(self, events):
        self.event_types.extend(event[1] for event in events)

    def queue_event(self, *, event_type, **kwargs):
        self.event_types.append(event_type)


class HistoryState:
    def __init__(self):
        self.data = {}
        self.version = 0

    async def load_state(self, *args, **kwargs):
        return dict(self.data)

    async def load_with_version(self, *args, **kwargs):
        return dict(self.data), self.version

    async def save_state(self, entity_type, key, value, expected_version, **kwargs):
        self.data = dict(value)
        self.version += 1
        return self.version


STAMPED = {
    "dispatch_mode": "pull",
    "tool_policy": "confirmation_only",
    "tool_policy_v1": "true",
}


async def run_turn(agent, transport, *, metadata=STAMPED, monkeypatch=None):
    """Run one keyed agent turn through the hosted executor, as a worker does."""
    from types import SimpleNamespace

    from agnt5._serialization import serialize
    from agnt5.worker._executors import ExecutorMixin

    if monkeypatch is not None:

        async def no_runs_history(self):
            return []

        monkeypatch.setattr(AgentContext, "_load_from_runs_api", no_runs_history)

    class Executor(ExecutorMixin):
        def __init__(self, worker):
            self._entity_state_adapter = HistoryState()
            self._checkpoint_client = None
            self._rust_worker = worker
            self.service_name = "test"

    request = SimpleNamespace(
        invocation_id="run-1",
        input_data=serialize(
            {
                "conversation_id": "pr-42",
                "inbox_items": [
                    {
                        "item_id": "item-1",
                        "conversation_id": "pr-42",
                        "channel": "webhook",
                        "content": "PR 42 needs a reviewer",
                    }
                ],
            }
        ),
        runtime_context=None,
        session_id="",
        user_id="u_alex",
        attempt=1,
        is_streaming=False,
        component_name=agent.name,
        component_type="agent",
        metadata=trace_metadata(agent.name, **metadata),
    )
    worker = RecordingWorker()
    executor = Executor(worker)
    executor._activation_client_for_metadata = lambda _metadata: ActivationClient(transport)
    response = await executor._execute_agent(agent, request.input_data, request)
    return response, worker


# PERM-114: on a stamped turn the platform holds the call; nothing refuses it.


@pytest.mark.asyncio
async def test_a_stamped_turn_holds_a_confirmation_tool_for_approval(monkeypatch):
    request_review, read_pr, ran = review_tools()
    model = ToolCallingModel([call("call-1", "request_review", pr=42)])
    agent = Agent(
        name="pr-followup", model=model, instructions="Follow up.", tools=[request_review, read_pr]
    )
    transport = PolicyTransport({"request_review": "approval_required"})

    response, worker = await run_turn(agent, transport, monkeypatch=monkeypatch)

    assert ran == [], "the held call never ran"
    assert response.event_type == "workflow.paused"
    assert response.metadata["approval_wait_id"] == "wait-1"
    [commit] = transport.commits
    assert commit["request_ids"] == ("request-tool:request_review:call-1",)
    assert commit["run_id"] == "run-1"
    assert commit["lease_authority"] == b"lease-authority"
    # The commit paused the run: the attempt writes no terminal of its own.
    assert not {"run.completed", "run.failed", "agent.failed", "agent.completed"} & set(
        worker.event_types
    )
    # Only the first model turn ran; the run resumes once the request is answered.
    assert len(model.requests) == 1


@pytest.mark.asyncio
async def test_one_wait_names_every_held_call_and_the_others_still_run(monkeypatch):
    request_review, read_pr, ran = review_tools()
    model = ToolCallingModel(
        [
            call("call-1", "request_review", pr=42),
            call("call-2", "read_pr", pr=42),
            call("call-3", "request_review", pr=43),
        ]
    )
    agent = Agent(
        name="pr-followup", model=model, instructions="Follow up.", tools=[request_review, read_pr]
    )
    transport = PolicyTransport({"request_review": "approval_required"})

    response, _worker = await run_turn(agent, transport, monkeypatch=monkeypatch)

    assert ran == [("read_pr", 42)]
    assert response.metadata["approval_wait_id"] == "wait-1"
    [commit] = transport.commits
    assert commit["request_ids"] == (
        "request-tool:request_review:call-1",
        "request-tool:request_review:call-3",
    )


# PERM-110: without the capability, the stamp or a pulled job, nothing changes.


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "missing",
    ["tool_policy", "tool_policy_v1", "dispatch_mode"],
)
async def test_without_the_policy_a_confirmation_tool_still_cannot_pause_here(
    monkeypatch, missing
):
    request_review, read_pr, ran = review_tools()
    model = ToolCallingModel([call("call-1", "request_review", pr=42)])
    agent = Agent(
        name="pr-followup", model=model, instructions="Follow up.", tools=[request_review, read_pr]
    )
    transport = PolicyTransport({"request_review": "approval_required"})
    metadata = {key: value for key, value in STAMPED.items() if key != missing}

    response, worker = await run_turn(agent, transport, metadata=metadata, monkeypatch=monkeypatch)

    assert ran == []
    assert transport.commits == []
    assert model.requests == [], "refused before the model was asked anything"
    if response is not None:
        assert response.success is False
        assert "ToolCannotPauseError" in (response.error_message or "")
    else:
        assert "run.failed" in worker.event_types


# PERM-58: the wait is committed only once the calls still running have results.


@pytest.mark.asyncio
async def test_commit_waits_for_running_calls():
    import asyncio
    from types import SimpleNamespace

    from agnt5.exceptions import _ApprovalPending
    from agnt5.worker._executors import _end_attempt_on_approval_wait

    order = []

    class Transport(PolicyTransport):
        async def commit_approval_wait(self, **kwargs):
            order.append("commit")
            return await super().commit_approval_wait(**kwargs)

    transport = Transport()
    client = ActivationClient(transport)
    ctx = SimpleNamespace(
        run_id="run-1",
        _trace_metadata=trace_metadata("pr-followup"),
        _activation_client=client,
    )

    async def allowed_call_still_running():
        with client.track("run-1"):
            await asyncio.sleep(0.05)
            order.append("allowed call finished")

    running = asyncio.create_task(allowed_call_still_running())
    await asyncio.sleep(0)
    response = await _end_attempt_on_approval_wait(
        ctx,
        "pr-followup",
        _ApprovalPending(("request-1", "request-1")),
        SimpleNamespace(invocation_id="run-1", attempt=1),
    )
    await running

    assert order == ["allowed call finished", "commit"]
    assert transport.commits[0]["request_ids"] == ("request-1",)
    assert response.metadata["approval_wait_id"] == "wait-1"


# The stamp, not the mode, decides a run.


@pytest.mark.asyncio
async def test_stamped_run_resumes_with_the_mode_off(monkeypatch):
    monkeypatch.setenv("AGNT5_TOOL_POLICY_MODE", "off")
    request_review, read_pr, ran = review_tools()
    model = ToolCallingModel([call("call-1", "request_review", pr=42)])
    agent = Agent(
        name="pr-followup", model=model, instructions="Follow up.", tools=[request_review, read_pr]
    )
    # Resumed after approval: the call's begin now executes it.
    transport = PolicyTransport()

    response, worker = await run_turn(agent, transport, monkeypatch=monkeypatch)

    assert ran == [("request_review", 42)], "the approved call ran once"
    assert transport.commits == []
    assert response.success is True
    assert response.event_type != "workflow.paused"
    assert model.requests[-1] is not model.requests[0]


# PERM-1, PERM-114: the worker skips its own confirmation only when the call's
# begin declares it, so the runtime holds the call whatever the agent
# registered.


@pytest.mark.asyncio
async def test_a_held_call_declares_its_confirmation_on_its_begin(monkeypatch):
    request_review, read_pr, _ran = review_tools()
    model = ToolCallingModel(
        [call("call-1", "request_review", pr=42), call("call-2", "read_pr", pr=42)]
    )
    agent = Agent(
        name="pr-followup", model=model, instructions="Follow up.", tools=[request_review, read_pr]
    )
    transport = PolicyTransport({"request_review": "approval_required"})

    await run_turn(agent, transport, monkeypatch=monkeypatch)

    declared = {
        begin.display_name: begin.requires_confirmation
        for begin in transport.begins
        if begin.kind is ActivationKind.TOOL
    }
    assert declared == {"request_review": True, "read_pr": False}


@pytest.mark.asyncio
async def test_a_confirmation_call_without_a_begin_is_refused():
    from agnt5.exceptions import ToolCannotPauseError

    request_review, _read_pr, ran = review_tools()
    ctx = Context(
        run_id="run-1",
        correlation_id="corr-1",
        parent_correlation_id="parent-1",
        trace_metadata=trace_metadata("pr-followup"),
    )

    with pytest.raises(ToolCannotPauseError):
        await request_review._invoke(
            ctx, {"pr": 42}, stable_key=None, allow_activation=False, requires_confirmation=True
        )
    assert ran == []


def reviewer_agent():
    request_review, _read_pr, ran = review_tools()
    reviewer_model = ToolCallingModel([call("call-r", "request_review", pr=42)])
    reviewer = Agent(
        name="reviewer", model=reviewer_model, instructions="Review.", tools=[request_review]
    )
    return reviewer, ran


def held_begins(transport):
    return [
        begin
        for begin in transport.begins
        if begin.kind is ActivationKind.TOOL and begin.display_name == "request_review"
    ]


@pytest.mark.asyncio
async def test_a_handoff_targets_confirmation_tool_is_held_in_the_keyed_agents_run(monkeypatch):
    reviewer, ran = reviewer_agent()
    model = ToolCallingModel([call("call-1", "transfer_to_reviewer", message="review 42")])
    agent = Agent(name="pr-followup", model=model, instructions="Follow up.", handoffs=[reviewer])
    transport = PolicyTransport({"request_review": "approval_required"})

    response, _worker = await run_turn(agent, transport, monkeypatch=monkeypatch)

    assert ran == [], "the handoff target's held call never ran"
    [begin] = held_begins(transport)
    assert begin.requires_confirmation is True
    assert response.event_type == "workflow.paused"
    [commit] = transport.commits
    assert commit["request_ids"] == (f"request-{begin.stable_key}",)


@pytest.mark.asyncio
async def test_an_agent_used_as_a_tool_holds_its_confirmation_tool(monkeypatch):
    reviewer, ran = reviewer_agent()
    model = ToolCallingModel([call("call-1", "ask_reviewer", message="review 42")])
    agent = Agent(
        name="pr-followup", model=model, instructions="Follow up.", tools=[reviewer.to_tool()]
    )
    transport = PolicyTransport({"request_review": "approval_required"})

    response, _worker = await run_turn(agent, transport, monkeypatch=monkeypatch)

    assert ran == []
    [begin] = held_begins(transport)
    assert begin.requires_confirmation is True
    assert response.event_type == "workflow.paused"
    [commit] = transport.commits
    assert commit["request_ids"] == (f"request-{begin.stable_key}",)


@pytest.mark.asyncio
async def test_a_held_call_before_a_handoff_commits_its_wait(monkeypatch):
    request_review, read_pr, ran = review_tools()
    # The target has a tool so that it answers through generate, as the
    # scripted model only supports that.
    target = Agent(
        name="closer", model=ToolCallingModel(None), instructions="Close.", tools=[read_pr]
    )
    model = ToolCallingModel(
        [
            call("call-1", "request_review", pr=42),
            call("call-2", "transfer_to_closer", message="close it"),
        ]
    )
    agent = Agent(
        name="pr-followup",
        model=model,
        instructions="Follow up.",
        tools=[request_review],
        handoffs=[target],
    )
    transport = PolicyTransport({"request_review": "approval_required"})

    response, _worker = await run_turn(agent, transport, monkeypatch=monkeypatch)

    assert ran == []
    assert response.event_type == "workflow.paused", "the handoff waits for the approval"
    [commit] = transport.commits
    assert commit["request_ids"] == ("request-tool:request_review:call-1",)
