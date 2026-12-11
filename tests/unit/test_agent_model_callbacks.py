"""An agent's model callbacks, and how they change what the model is asked
and what the agent goes on with."""

from agnt5.agent import Agent
from agnt5.lm import GenerateRequest, GenerateResponse, LanguageModel
from agnt5.lm.events import LMCompleted, LMContentBlockDelta


class Streams(LanguageModel):
    """Answers only through stream(), as a streaming provider does."""

    supports_streaming_tools = True

    def __init__(self, *texts):
        self.texts = list(texts)
        self.requests = []

    async def generate(self, request):  # pragma: no cover - must not be called
        raise AssertionError("the agent should have streamed this call")

    async def stream(self, request: GenerateRequest):
        self.requests.append(request)
        text = self.texts.pop(0)
        ids = {"name": "mock", "correlation_id": "c", "parent_correlation_id": "p"}
        for word in text.split(" "):
            yield LMContentBlockDelta(**ids, content=word, block_type="text", index=0)
        yield LMCompleted(
            **ids,
            model="mock",
            provider="mock",
            output_data={"text": text, "tool_calls": None},
            finish_reason="stop",
        )


async def test_an_agent_with_model_callbacks_still_streams_the_reply():
    seen = []
    model = Streams("one two three")
    agent = Agent(
        name="writer",
        model=model,
        instructions="Write.",
        before_model_callback=lambda ctx, request: None,
        after_model_callback=lambda ctx, request, response: seen.append(response.text),
    )

    events = [event async for event in agent.stream("Count")]

    deltas = [e.content for e in events if isinstance(e, LMContentBlockDelta)]
    assert deltas == ["one", "two", "three"]
    assert seen == ["one two three"]


async def test_the_reply_after_model_returns_is_the_one_the_agent_uses():
    model = Streams("draft answer")
    agent = Agent(
        name="writer",
        model=model,
        instructions="Write.",
        after_model_callback=lambda ctx, request, response: GenerateResponse(
            text=response.text.replace("draft", "final")
        ),
    )

    assert (await agent.run("Answer")).output == "final answer"


async def test_a_before_model_answer_is_used_without_asking_the_model():
    model = Streams()
    agent = Agent(
        name="writer",
        model=model,
        instructions="Write.",
        before_model_callback=lambda ctx, request: GenerateResponse(text="from the cache"),
    )

    assert (await agent.run("Answer")).output == "from the cache"
    assert model.requests == []


async def test_a_request_before_model_changed_is_the_one_the_model_gets():
    model = Streams("ok")

    def lower_temperature(ctx, request):
        request.config.temperature = 0.0

    agent = Agent(
        name="writer",
        model=model,
        instructions="Write.",
        before_model_callback=lower_temperature,
    )

    await agent.run("Answer")
    assert model.requests[0].config.temperature == 0.0
