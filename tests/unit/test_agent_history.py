"""A run's explicit history, as the model gets it."""

from agnt5.agent import Agent
from agnt5.lm import GenerateRequest, GenerateResponse, LanguageModel, MessageRole
from agnt5.lm.events import LMCompleted


class Records(LanguageModel):
    def __init__(self):
        self.requests = []

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        self.requests.append(request)
        return GenerateResponse(text="ok")

    async def stream(self, request: GenerateRequest):
        # A copy: the agent adds its reply to the same list after the call.
        self.requests.append(list(request.messages))
        yield LMCompleted(
            name="mock",
            correlation_id="c",
            parent_correlation_id="p",
            output_data={"text": "ok", "tool_calls": None},
            finish_reason="stop",
        )


async def sent_history(history):
    model = Records()
    agent = Agent(name="clerk", model=model, instructions="Help.")
    await agent.run("And now?", history=history)
    # The last message is this run's own input.
    return model.requests[0][:-1]


async def test_history_keeps_a_tool_call_and_its_result():
    call = {"id": "call-1", "name": "lookup", "arguments": '{"q":"x"}'}
    sent = await sent_history(
        [
            {"role": "user", "content": "Look it up"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call-1", "content": "found"},
            {"role": "assistant", "content": "It was found."},
        ]
    )

    assert [m.role for m in sent] == [
        MessageRole.USER,
        MessageRole.ASSISTANT,
        MessageRole.USER,
        MessageRole.ASSISTANT,
    ]
    assert sent[1].tool_calls == [call]
    assert sent[1].content == ""
    assert sent[2].tool_call_id == "call-1"
    assert sent[2].content == "found"


async def test_history_takes_tool_calls_in_the_openai_shape():
    call = {"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    sent = await sent_history(
        [
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call-1", "content": {"hits": 1}},
        ]
    )

    assert sent[0].tool_calls == [{"id": "call-1", "name": "lookup", "arguments": "{}"}]
    assert sent[1].content == '{"hits": 1}'


async def test_history_drops_tool_calls_saved_without_their_results():
    """Session history keeps a reply's calls as metadata, without results.
    A provider refuses a call with no result, so the reply keeps its text."""
    call = {"id": "call-1", "name": "lookup", "arguments": "{}"}
    sent = await sent_history(
        [
            {"role": "user", "content": "Look it up"},
            {"role": "assistant", "content": "It was found.", "tool_calls": [call]},
        ]
    )

    assert sent[1].tool_calls is None
    assert sent[1].content == "It was found."


async def test_a_result_without_its_call_is_kept_as_text():
    sent = await sent_history([{"role": "tool", "tool_call_id": "call-9", "content": "orphan"}])

    assert sent[0].tool_call_id is None
    assert sent[0].content == "orphan"


async def test_history_content_made_of_parts_keeps_its_parts():
    from agnt5.lm import FilePart, TextPart

    photo = FilePart(data="eA==", media_type="image/png")
    sent = await sent_history(
        [{"role": "user", "content": [TextPart(text="What is this?"), photo]}]
    )

    assert sent[0].content == [TextPart(text="What is this?"), photo]
