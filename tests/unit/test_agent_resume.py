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
