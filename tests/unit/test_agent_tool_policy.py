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
