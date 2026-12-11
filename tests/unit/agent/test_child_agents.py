"""Child agents in an instance run: a handoff or an agent used as a tool runs
in the parent's run, shares its ``ctx.state``, and is refused when it is
another keyed agent or nested too deep."""


import asyncio
import base64
import json

import pytest

from agnt5 import Agent, Context, tool
from agnt5.activation import (
    ActivationClient,
    ActivationCompletionReceipt,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationKind,
    ChildJoinPolicy,
    activation_id,
    enclosing_frame,
)
from agnt5.agent import AgentRegistry
from agnt5.exceptions import AgentInstanceError, AGNT5Error, ChildAgentDepthError
from agnt5.lm import GenerateRequest, GenerateResponse, LanguageModel, TokenUsage
from agnt5.tool import ToolRegistry


@pytest.fixture(autouse=True)
def _clear_registries():
    ToolRegistry.clear()
    AgentRegistry.clear()
    yield
    ToolRegistry.clear()
    AgentRegistry.clear()


class ScriptedModel(LanguageModel):
    """Answers each call from a script of tool calls, then with text."""

    def __init__(self, tool_calls=None, *, stop_on: str | None = None, always=None):
        self.tool_calls = list(tool_calls or [])
        self.stop_on = stop_on
        self.always = always
        self.requests: list[GenerateRequest] = []
        # What each request held when the model saw it; the agent loop keeps
        # adding to the same message list afterwards.
        self.seen: list[str] = []

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        self.requests.append(request)
        self.seen.append(" ".join(str(message.content) for message in request.messages))
        answered = any(getattr(message, "tool_call_id", None) for message in request.messages)
        if self.stop_on == "tool_result" and answered:
            calls = None
        elif self.always is not None:
            calls = [dict(self.always, id=f"call_{len(self.requests)}")]
        else:
            calls = self.tool_calls.pop(0) if self.tool_calls else None
        return GenerateResponse(
            text="done" if calls is None else "",
            tool_calls=calls,
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )

    async def stream(self, request: GenerateRequest):  # pragma: no cover
        raise NotImplementedError
        yield


def call(call_id: str, name: str, **arguments) -> dict:
    return {"id": call_id, "name": name, "arguments": json.dumps(arguments)}


class ExecutingTransport:
    """Runs every activation it is asked to begin, and keeps the requests."""

    def __init__(self):
        self.begins = []

    async def begin(self, request):
        self.begins.append(request)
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
            accepted_journal_offset=1,
            fence_token=b"fence",
        )

    async def complete(self, **request):
        return ActivationCompletionReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=2,
        )


DURABLE = {
    "durable_activation_v1": "true",
    "activation_artifact_sha256": base64.b64encode(b"a" * 32).decode(),
    "activation_definition_version": "v1",
}


def durable_context(instance_context, transport, **kwargs):
    ctx = instance_context(**DURABLE, **kwargs)
    ctx._activation_client = ActivationClient(transport)
    return ctx


def child_agents():
    """A ``support`` agent that asks a ``researcher`` child, whose tool reads
    and writes the run's state."""

    @tool
    async def remember(ctx: Context, finding: str) -> str:
        """Keep a finding."""
        seen = await ctx.state.get("notes")
        await ctx.state.set("finding", {"finding": finding, "saw": seen})
        return "kept"

    researcher = Agent(
        name="researcher",
        model=ScriptedModel([[call("r_1", "remember", finding="cheaper plan")]]),
        instructions="Research.",
        tools=[remember],
    )
    return researcher


# -- A child agent shares the run's state --------------------------------------


async def test_a_child_agent_reads_and_writes_the_runs_state(instance_context, state_engine):
    researcher = child_agents()
    ctx = instance_context()
    await ctx.state.set("notes", "the customer is on the pro plan")

    await researcher._run_delegated_child(
        ctx, "look into plans", history=None, join_policy=ChildJoinPolicy.REQUIRED
    )

    assert state_engine.value("finding") == {
        "finding": "cheaper plan",
        "saw": "the customer is on the pro plan",
    }


async def test_its_changes_name_the_childs_step(instance_context, state_engine):
    researcher = child_agents()
    support = Agent(
        name="support",
        model=ScriptedModel([[call("s_1", "ask_researcher", message="look into plans")]]),
        instructions="Help.",
        tools=[researcher.to_tool()],
    )
    transport = ExecutingTransport()

    await support.run("which plan?", context=durable_context(instance_context, transport))

    child = next(r for r in transport.begins if r.kind == ActivationKind.CHILD)
    child_id = activation_id(
        child.project_id, child.run_id, child.parent_activation_id, child.kind, child.stable_key
    )
    tool_call = next(
        r for r in transport.begins if r.kind == ActivationKind.TOOL and "remember" in r.stable_key
    )
    assert tool_call.parent_activation_id == child_id
    change = state_engine.changes[-1]
    tool_id = activation_id(
        tool_call.project_id,
        tool_call.run_id,
        tool_call.parent_activation_id,
        tool_call.kind,
        tool_call.stable_key,
    )
    assert change["step_key"].startswith(f"{tool_id}/state:set:finding:")
    assert change["tool_step"].endswith("tool:remember:r_1")
    # The child ran inside the parent's tool call the model proposed.
    assert change["model_proposed"] is True


async def test_a_retried_child_makes_each_change_once(instance_context, state_engine):
    for _ in range(2):
        researcher = child_agents()
        ctx = durable_context(instance_context, ExecutingTransport())
        await researcher._run_delegated_child(
            ctx, "look into plans", history=None, join_policy=ChildJoinPolicy.REQUIRED
        )
        ToolRegistry.clear()
        AgentRegistry.clear()

    assert state_engine.state_version == 1
    first, second = state_engine.changes
    assert first["step_key"] == second["step_key"]


async def test_two_children_of_one_name_gathered_replay_their_own_steps(instance_context):
    async def attempt(order: list[str]) -> dict[str, str]:
        ToolRegistry.clear()
        AgentRegistry.clear()
        transport = ExecutingTransport()
        ctx = durable_context(instance_context, transport)
        gates = {message: asyncio.Event() for message in order}

        @tool
        async def noop(ctx: Context) -> str:
            """Nothing."""
            return "ok"

        child = Agent(name="researcher", model=ScriptedModel(), instructions="R.", tools=[noop])

        async def run(message: str, after: str | None) -> None:
            await gates[message].wait()
            task = asyncio.ensure_future(
                child._run_delegated_child(
                    ctx, message, history=None, join_policy=ChildJoinPolicy.REQUIRED
                )
            )
            await asyncio.sleep(0)
            if after is not None:
                gates[after].set()
            await task

        gates[order[0]].set()
        await asyncio.gather(
            run(order[0], order[1]),
            run(order[1], None),
        )
        return {
            json.loads(request.input_data)["message"]: request.stable_key
            for request in transport.begins
            if request.kind == ActivationKind.CHILD
        }

    first = await attempt(["plans", "prices"])
    second = await attempt(["prices", "plans"])

    assert first == second
    assert all(key.startswith("child:researcher:") for key in first.values())
    assert first["plans"].endswith(":0") and first["prices"].endswith(":0")


async def test_an_unstamped_run_keeps_todays_child_key(instance_context):
    researcher = child_agents()
    transport = ExecutingTransport()
    ctx = durable_context(instance_context, transport, stamped=False)

    await researcher._run_delegated_child(
        ctx, "look into plans", history=None, join_policy=ChildJoinPolicy.REQUIRED
    )

    child = next(r for r in transport.begins if r.kind == ActivationKind.CHILD)
    assert child.stable_key == "child:researcher:0"


# -- A keyed child agent -------------------------------------------------------


def keyed(name: str, model: LanguageModel) -> Agent:
    return Agent(name=name, model=model, instructions="Keyed.", per="user")


async def test_a_keyed_child_of_another_agent_is_refused_before_it_runs(instance_context):
    model = ScriptedModel()
    billing = keyed("billing", model)

    with pytest.raises(AgentInstanceError) as raised:
        await billing._run_delegated_child(
            instance_context(agent_name="support"),
            "refund",
            history=None,
            join_policy=ChildJoinPolicy.REQUIRED,
        )

    assert raised.value.code == "PER_USER_AGENT_CHILD_UNSUPPORTED"
    assert raised.value.retryable is False
    assert "event" in str(raised.value)
    assert model.requests == []


async def test_a_keyed_child_in_a_plain_run_is_refused(instance_context):
    model = ScriptedModel()
    support = keyed("support", model)

    with pytest.raises(AgentInstanceError) as raised:
        await support._run_delegated_child(
            instance_context(stamped=False, agent_name="support"),
            "hello",
            history=None,
            join_policy=ChildJoinPolicy.REQUIRED,
        )

    assert raised.value.code == "PER_USER_AGENT_CHILD_UNSUPPORTED"
    assert model.requests == []


async def test_the_agent_as_its_own_child_shares_state(instance_context, state_engine):
    @tool
    async def note(ctx: Context, text: str) -> str:
        """Keep a note."""
        await ctx.state.set("notes", text)
        return "noted"

    support = Agent(
        name="support",
        model=ScriptedModel([[call("c_1", "note", text="from the child")]]),
        instructions="Help.",
        tools=[note],
        per="user",
    )

    await support._run_delegated_child(
        instance_context(agent_name="support"),
        "note it",
        history=None,
        join_policy=ChildJoinPolicy.REQUIRED,
    )

    assert state_engine.value("notes") == "from the child"


# -- The child agent depth -----------------------------------------------------


@tool
async def noop(ctx: Context) -> str:
    """Nothing."""
    return "ok"


async def test_the_ninth_nested_child_is_refused_naming_the_limit(instance_context):
    model = ScriptedModel()
    child = Agent(name="researcher", model=model, instructions="R.", tools=[noop])
    ctx = instance_context()

    async def nested(depth: int) -> None:
        if depth == 0:
            await child._run_delegated_child(
                ctx, "go", history=None, join_policy=ChildJoinPolicy.REQUIRED
            )
            return
        with enclosing_frame(kind=ActivationKind.CHILD, step=f"child:outer:{depth}"):
            await nested(depth - 1)

    await nested(7)  # the eighth child runs
    assert len(model.requests) == 1

    with pytest.raises(ChildAgentDepthError) as raised:
        await nested(8)
    assert raised.value.reason == "child_agent_depth"
    assert "reason" in vars(raised.value)
    assert raised.value.limit == 8
    assert (raised.value.code, raised.value.retryable) == ("CHILD_AGENT_DEPTH_EXCEEDED", False)
    assert "8" in str(raised.value)
    assert isinstance(raised.value, AGNT5Error)
    assert len(model.requests) == 1


async def test_a_handoff_cycle_stops_at_the_depth(instance_context):
    # Every level asks itself once, then answers with what it got back.
    model = ScriptedModel(
        always={"name": "ask_echo", "arguments": json.dumps({"message": "again"})},
        stop_on="tool_result",
    )
    echo = Agent(name="echo", model=model, instructions="Ask yourself.", tools=[noop])
    ask_echo = echo.to_tool()
    echo.tools[ask_echo.name] = ask_echo

    result = await echo.run("go", context=instance_context(agent_name="echo"))

    # The run's own agent and eight nested children each ask once; the ninth
    # child is refused naming the limit, and every level returns.
    assert len(model.requests) == 18
    refused = [seen for seen in model.seen if "child agent depth of 8" in seen]
    assert len(refused) >= 1
    assert result.output == "done"
