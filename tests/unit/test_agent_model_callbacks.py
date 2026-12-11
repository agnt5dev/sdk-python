"""An agent's model callbacks, and how they change what the model is asked
and what the agent goes on with."""

from types import SimpleNamespace

from agnt5.agent import Agent
from agnt5.lm import GenerateRequest, GenerateResponse, LanguageModel, LMClient
from agnt5.lm.events import LMContentBlockDelta


class GenerateOnly(LanguageModel):
    """A custom model that implements only generate(), as some do."""

    def __init__(self, *texts):
        self.texts = list(texts)
        self.requests = []

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        self.requests.append(request)
        return GenerateResponse(text=self.texts.pop(0))

    async def stream(self, request):  # pragma: no cover - must not be called
        raise NotImplementedError
        yield


def streaming_provider(monkeypatch, *words):
    """Make the built-in client's provider stream ``words`` one chunk each."""

    def chunk(chunk_type, text=None):
        return SimpleNamespace(
            chunk_type=chunk_type,
            block_type="text",
            index=0,
            text=text,
            model="gpt-4o-mini",
            usage=None,
            finish_reason="stop",
            tool_calls=None,
            citations=[],
        )

    async def stream_iter(**kwargs):
        yield chunk("content_block_start")
        for word in words:
            yield chunk("delta", word)
        yield chunk("content_block_stop")
        yield chunk("completed", " ".join(words))

    async def generate(**kwargs):  # pragma: no cover - must not be called
        raise AssertionError("the agent should have streamed this call")

    def init(self, *args, **kwargs):
        self._provider = "openai"
        self._default_model = None
        self._rust_lm = SimpleNamespace(generate=generate, stream_iter=stream_iter)

    monkeypatch.setattr(LMClient, "__init__", init)


async def test_an_agent_with_model_callbacks_still_streams_the_reply(monkeypatch):
    streaming_provider(monkeypatch, "one", "two", "three")
    seen = []
    agent = Agent(
        name="writer",
        model="openai/gpt-4o-mini",
        instructions="Write.",
        before_model_callback=lambda ctx, request: None,
        after_model_callback=lambda ctx, request, response: seen.append(response.text),
    )

    events = [event async for event in agent.stream("Count")]

    deltas = [e.content for e in events if isinstance(e, LMContentBlockDelta)]
    assert deltas == ["one", "two", "three"]
    assert seen == ["one two three"]


async def test_a_custom_model_with_model_callbacks_is_still_called_through_generate():
    model = GenerateOnly("hello")
    agent = Agent(
        name="writer",
        model=model,
        instructions="Write.",
        after_model_callback=lambda ctx, request, response: None,
    )

    assert (await agent.run("Hi")).output == "hello"
    assert len(model.requests) == 1


async def test_the_reply_after_model_returns_is_the_one_the_agent_uses(monkeypatch):
    streaming_provider(monkeypatch, "draft", "answer")
    agent = Agent(
        name="writer",
        model="openai/gpt-4o-mini",
        instructions="Write.",
        after_model_callback=lambda ctx, request, response: GenerateResponse(
            text=response.text.replace("draft", "final")
        ),
    )

    assert (await agent.run("Answer")).output == "final answer"


async def test_a_before_model_answer_is_used_without_asking_the_model():
    model = GenerateOnly()
    agent = Agent(
        name="writer",
        model=model,
        instructions="Write.",
        before_model_callback=lambda ctx, request: GenerateResponse(text="from the cache"),
    )

    assert (await agent.run("Answer")).output == "from the cache"
    assert model.requests == []


async def test_a_request_before_model_changed_is_the_one_the_model_gets():
    model = GenerateOnly("ok")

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


async def test_an_agent_without_model_callbacks_still_adds_up_its_model_costs():
    from agnt5 import Context
    from agnt5.tool import tool

    @tool
    async def noop(ctx: Context) -> str:
        """Do nothing."""
        return "ok"

    class Priced(GenerateOnly):
        async def generate(self, request):
            response = await super().generate(request)
            response.cost_usd = 0.25
            return response

    # A custom model without streamed tool calls is called through generate().
    agent = Agent(name="writer", model=Priced("a", "b"), instructions="Write.", tools=[noop])
    await agent.run("Hi")
    assert agent.cumulative_cost_usd == 0.25
