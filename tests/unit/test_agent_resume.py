"""A run resumed after a pause for user input continues in the agent's one loop."""

import pytest

from agnt5 import Context
from agnt5.agent import Agent
from agnt5.lm import GenerateRequest, GenerateResponse, LanguageModel, TokenUsage


class Recording(LanguageModel):
    def __init__(self):
        self.requests = []

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        self.requests.append(request)
        return GenerateResponse(
            text="Booked.",
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )

    async def stream(self, request):  # pragma: no cover - tools use generate
        raise NotImplementedError
        yield


async def test_the_users_answer_goes_back_as_the_paused_calls_result():
    from agnt5.tool import tool

    @tool
    async def ask(ctx: Context, question: str) -> str:
        """Ask the user."""
        return "unused"

    model = Recording()
    agent = Agent(name="booker", model=model, instructions="Book it.", tools=[ask])
    call = {"id": "call-1", "name": "ask", "arguments": '{"question": "Which day?"}'}

    with pytest.warns(DeprecationWarning, match="resume_from_hitl"):
        result = await agent.resume_from_hitl(
            context=None,
            agent_context={
                "messages": [
                    {"role": "user", "content": "Book a table"},
                    {"role": "assistant", "content": "", "tool_calls": [call]},
                ],
                "iteration": 0,
                "all_tool_calls": [call],
                "tool_results": [],
                "pending_tool_call": {
                    "id": "call-1",
                    "name": "ask",
                    "arguments": call["arguments"],
                    "tool_call_index": 0,
                },
            },
            user_response="Friday",
        )

    assert result.output == "Booked."
    sent = model.requests[0].messages
    # The saved reply keeps its call, and the answer is that call's result.
    assert sent[1].tool_calls == [call]
    assert sent[2].tool_call_id == "call-1"
    assert "Friday" in sent[2].content


async def test_calls_after_the_paused_one_get_a_result_saying_they_did_not_run():
    """A provider refuses a reply whose calls lack results, so every call the
    saved reply made gets one: the answer for the paused call, and a note for
    the calls the pause kept from running."""
    from agnt5.tool import tool

    @tool
    async def ask(ctx: Context, question: str) -> str:
        """Ask the user."""
        return "unused"

    @tool
    async def lookup(ctx: Context, day: str) -> str:
        """Look up a table."""
        return "unused"

    model = Recording()
    agent = Agent(name="booker", model=model, instructions="Book it.", tools=[ask, lookup])
    first = {"id": "call-1", "name": "ask", "arguments": '{"question": "Which day?"}'}
    second = {"id": "call-2", "name": "lookup", "arguments": '{"day": "?"}'}

    with pytest.warns(DeprecationWarning, match="resume_from_hitl"):
        await agent.resume_from_hitl(
            context=None,
            agent_context={
                "messages": [
                    {"role": "user", "content": "Book a table"},
                    {"role": "assistant", "content": "", "tool_calls": [first, second]},
                ],
                "iteration": 0,
                "all_tool_calls": [first, second],
                "tool_results": [],
                "pending_tool_call": {
                    "id": "call-1",
                    "name": "ask",
                    "arguments": first["arguments"],
                    "tool_call_index": 0,
                },
            },
            user_response="Friday",
        )

    sent = model.requests[0].messages
    results = {m.tool_call_id: m.content for m in sent if m.tool_call_id}
    assert set(results) == {"call-1", "call-2"}
    assert "Friday" in results["call-1"]
    assert "did not run" in results["call-2"]


class Scripted(LanguageModel):
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        # A copy: the agent adds to the same list after the call.
        self.requests.append(list(request.messages))
        return self.responses.pop(0)

    async def stream(self, request):  # pragma: no cover - tools use generate
        raise NotImplementedError
        yield


async def test_a_real_pause_resumes_with_its_calls_and_their_results():
    """The snapshot a pause saves holds the reply's calls and the paused
    call's id, so the resumed request pairs each call with a result."""
    from agnt5.exceptions import WaitingForUserInputException
    from agnt5.tool import tool

    @tool
    async def ask(ctx: Context, question: str) -> str:
        """Ask the user."""
        raise WaitingForUserInputException(
            question=question, input_type="text", options=None, checkpoint_state={}
        )

    first = {"id": "call-1", "name": "ask", "arguments": '{"question": "Which day?"}'}
    model = Scripted(
        GenerateResponse(text="", tool_calls=[first]),
        GenerateResponse(text="Booked for Friday."),
    )
    agent = Agent(name="booker", model=model, instructions="Book it.", tools=[ask])

    with pytest.raises(WaitingForUserInputException) as paused:
        await agent.run("Book a table")
    with pytest.warns(DeprecationWarning, match="resume_from_hitl"):
        result = await agent.resume_from_hitl(
            context=None, agent_context=paused.value.agent_context, user_response="Friday"
        )

    assert result.output == "Booked for Friday."
    resumed = model.requests[1]
    reply = next(m for m in resumed if m.tool_calls)
    assert reply.tool_calls == [first]
    answer = next(m for m in resumed if m.tool_call_id)
    assert answer.tool_call_id == "call-1"
    assert "Friday" in answer.content


async def test_a_pause_keeps_the_results_of_the_calls_beside_it():
    """Calls after the paused one ran too, so the model must not hear they didn't."""
    from agnt5.exceptions import WaitingForUserInputException
    from agnt5.tool import tool

    @tool
    async def ask(ctx: Context) -> str:
        """Ask the user."""
        raise WaitingForUserInputException(
            question="Which day?", input_type="text", options=None, checkpoint_state={}
        )

    @tool
    async def hold(ctx: Context, table: str) -> str:
        """Hold a table."""
        return f"held {table}"

    calls = [
        {"id": "call-1", "name": "hold", "arguments": '{"table": "one"}'},
        {"id": "call-2", "name": "ask", "arguments": "{}"},
        {"id": "call-3", "name": "hold", "arguments": '{"table": "two"}'},
    ]
    model = Scripted(GenerateResponse(text="", tool_calls=calls), GenerateResponse(text="Done."))
    agent = Agent(name="booker", model=model, instructions="Book it.", tools=[ask, hold])

    with pytest.raises(WaitingForUserInputException) as paused:
        await agent.run("Book a table")
    with pytest.warns(DeprecationWarning, match="resume_from_hitl"):
        await agent.resume_from_hitl(
            context=None, agent_context=paused.value.agent_context, user_response="Friday"
        )

    results = [(m.tool_call_id, m.content) for m in model.requests[1] if m.tool_call_id]
    assert [call_id for call_id, _ in results] == ["call-1", "call-2", "call-3"]
    for (_, content), expected in zip(results, ["held one", "Friday", "held two"]):
        assert expected in content


async def test_a_snapshot_from_an_earlier_sdk_gives_the_answer_as_text():
    """A run paused by an SDK that saved no call ids resumes with its
    results, the user's answer among them, in one message."""
    from agnt5.tool import tool

    @tool
    async def lookup(ctx: Context) -> str:
        """Look up free tables."""
        return "unused"

    model = Recording()
    # With a tool, the generate-only test model is called through generate().
    agent = Agent(name="booker", model=model, instructions="Book it.", tools=[lookup])

    with pytest.warns(DeprecationWarning, match="resume_from_hitl"):
        await agent.resume_from_hitl(
            context=None,
            agent_context={
                "messages": [
                    {"role": "user", "content": "Book a table"},
                    {"role": "assistant", "content": "I'll ask."},
                ],
                "iteration": 0,
                "all_tool_calls": [],
                "tool_results": [{"tool": "lookup", "result": "two tables free", "error": None}],
                "pending_tool_call": {"name": "ask", "arguments": "{}", "tool_call_index": 1},
            },
            user_response="Friday",
        )

    sent = model.requests[0].messages
    results = next(m for m in sent if "Tool results:" in str(m.content))
    assert "Friday" in results.content
    assert "two tables free" in results.content
