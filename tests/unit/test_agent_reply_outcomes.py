"""How the agent loop ends a model reply: what runs, and what the model sees next."""

import pytest

from agnt5 import Context
from agnt5.agent import Agent
from agnt5.exceptions import ExecutionError
from agnt5.lm import GenerateRequest, GenerateResponse, LanguageModel, TokenUsage
from agnt5.lm.events import LMCompleted, LMContentBlockDelta
from agnt5.tool import tool

USAGE = TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2)


class Scripted(LanguageModel):
    """Answers each request with the next scripted response, through generate()."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        self.requests.append(request)
        return self.responses.pop(0)

    async def stream(self, request):  # pragma: no cover - tools use generate
        raise NotImplementedError
        yield


def charge_tool(charged):
    @tool
    async def charge(ctx: Context, amount: int) -> str:
        """Charge the card."""
        charged.append(amount)
        return "charged"

    return charge


@pytest.mark.parametrize("finish_reason", ["length", "max_tokens", "MAX_TOKENS"])
async def test_a_reply_cut_off_at_the_token_limit_runs_none_of_its_calls(finish_reason):
    charged = []
    call = {"id": "call-1", "name": "charge", "arguments": '{"amount": 10}'}
    model = Scripted(
        [
            GenerateResponse(
                text="", tool_calls=[call], usage=USAGE, finish_reason=finish_reason
            ),
            GenerateResponse(text="I could not finish that call.", usage=USAGE),
        ]
    )
    agent = Agent(name="biller", model=model, instructions="Bill.", tools=[charge_tool(charged)])

    result = await agent.run("Charge 10")

    assert charged == []
    assert result.output == "I could not finish that call."
    # The model is told why its call did not run, paired with the call.
    sent = model.requests[1].messages
    assert sent[1].tool_calls == [call]
    assert sent[2].tool_call_id == "call-1"
    assert "token limit" in sent[2].content


async def test_a_complete_reply_runs_its_calls():
    charged = []
    call = {"id": "call-1", "name": "charge", "arguments": '{"amount": 10}'}
    model = Scripted(
        [
            GenerateResponse(text="", tool_calls=[call], usage=USAGE, finish_reason="tool_calls"),
            GenerateResponse(text="Done.", usage=USAGE, finish_reason="stop"),
        ]
    )
    agent = Agent(name="biller", model=model, instructions="Bill.", tools=[charge_tool(charged)])

    assert (await agent.run("Charge 10")).output == "Done."
    assert charged == [10]


class StreamingTools(LanguageModel):
    """Answers through stream(), tool calls included, as a provider that
    streams tool calls does."""

    supports_streaming_tools = True

    def __init__(self, completions):
        self.completions = list(completions)
        self.requests = []

    async def generate(self, request):  # pragma: no cover - stream is used
        raise NotImplementedError

    async def stream(self, request: GenerateRequest):
        self.requests.append(request)
        text, tool_calls, finish_reason = self.completions.pop(0)
        ids = {"name": "mock", "correlation_id": "c", "parent_correlation_id": "p"}
        if text:
            yield LMContentBlockDelta(**ids, content=text, block_type="text", index=0)
        yield LMCompleted(
            **ids,
            model="mock",
            provider="mock",
            output_data={"text": text, "tool_calls": tool_calls},
            finish_reason=finish_reason,
        )


async def test_a_streamed_reply_cut_off_at_the_token_limit_runs_none_of_its_calls():
    charged = []
    call = {"id": "call-1", "name": "charge", "arguments": '{"amount": 10}'}
    model = StreamingTools([("", [call], "length"), ("Stopped.", None, "stop")])
    agent = Agent(name="biller", model=model, instructions="Bill.", tools=[charge_tool(charged)])

    assert (await agent.run("Charge 10")).output == "Stopped."
    assert charged == []


class EndsEarly(LanguageModel):
    """Streams part of an answer, then closes without a completion event."""

    async def generate(self, request):  # pragma: no cover - stream is used
        raise NotImplementedError

    async def stream(self, request: GenerateRequest):
        ids = {"name": "mock", "correlation_id": "c", "parent_correlation_id": "p"}
        yield LMContentBlockDelta(**ids, content="The answer is", block_type="text", index=0)


async def test_a_stream_that_ends_without_completing_fails_the_run():
    agent = Agent(name="answerer", model=EndsEarly(), instructions="Answer.")

    with pytest.raises(ExecutionError, match="ended without a completion"):
        await agent.run("What is the answer?")


async def test_a_streamed_run_that_ends_early_fails_too():
    agent = Agent(name="answerer", model=EndsEarly(), instructions="Answer.")

    with pytest.raises(ExecutionError, match="ended without a completion"):
        [event async for event in agent.stream("What is the answer?")]


async def test_a_streamed_run_that_uses_all_its_iterations_fails_without_an_answer():
    from agnt5.exceptions import MaxIterationsExceededError

    charged = []
    calls = [
        ("", [{"id": f"call-{n}", "name": "charge", "arguments": '{"amount": 1}'}], "tool_calls")
        for n in range(2)
    ]
    agent = Agent(
        name="biller",
        model=StreamingTools(calls),
        instructions="Bill.",
        tools=[charge_tool(charged)],
        max_iterations=2,
    )

    events = []
    with pytest.raises(MaxIterationsExceededError):
        async for event in agent.stream("Charge until told to stop"):
            events.append(event)

    assert charged == [1, 1]
    # The run did not answer with the last tool result.
    assert not [e for e in events if e.event_type == "agent.completed"]


async def test_agent_failed_reports_the_iterations_the_run_started():
    from unittest.mock import AsyncMock

    from agnt5.agent import AgentContext
    from agnt5.agent.events import AgentFailed
    from agnt5.exceptions import MaxIterationsExceededError

    call = {"id": "call-1", "name": "charge", "arguments": '{"amount": 1}'}
    model = Scripted(
        [GenerateResponse(text="", tool_calls=[dict(call, id=f"call-{n}")], usage=USAGE) for n in range(3)]
    )
    agent = Agent(
        name="biller", model=model, instructions="Bill.", tools=[charge_tool([])], max_iterations=3
    )
    ctx = AgentContext(run_id="run-iterations", agent_name="biller")
    ctx.emit = lambda event: None
    ctx._emit_checkpoint_async = AsyncMock()

    with pytest.raises(MaxIterationsExceededError):
        await agent.run("Charge until told to stop", context=ctx)

    failed = [
        c.args[0] for c in ctx._emit_checkpoint_async.await_args_list if isinstance(c.args[0], AgentFailed)
    ]
    assert [event.iterations for event in failed] == [3]
