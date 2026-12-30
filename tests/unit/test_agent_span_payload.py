"""What an agent and its tools put in trace spans, by default and opted in."""

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from agnt5 import Agent, Context, tool
from agnt5._capture import SpanPayloadPolicy, model_span_redactor
from agnt5._serialization import serialize
from agnt5.agent import handoff
from agnt5.context import _current_context, set_current_context
from agnt5.lm import GenerateResponse, LanguageModel
from agnt5.lm.events import (
    LMCompleted,
    LMContentBlockCompleted,
    LMContentBlockDelta,
    LMContentBlockStarted,
)
from agnt5.tool import ToolRegistry
from agnt5.worker._executors import ExecutorMixin

API_KEY = "synthetic-api-key"
QUESTION = "Refund order 42 for jane@example.com"
ANSWER = "Refunded jane@example.com"
RESULT_NOTE = "refund sent to jane@example.com"
PRIVATE = (API_KEY, QUESTION, ANSWER, RESULT_NOTE, "jane@example.com")


class ScriptedModel(LanguageModel):
    def __init__(self, *responses):
        self.responses = list(responses)

    async def generate(self, request):
        return self.responses.pop(0)

    async def stream(self, request):
        """How a handoff runs the agent it hands to."""
        text = self.responses.pop(0).text
        ids = {"name": "scripted", "correlation_id": "lm-1", "parent_correlation_id": "p-1"}
        yield LMContentBlockStarted(**ids, block_type="text", index=0)
        yield LMContentBlockDelta(**ids, content=text, block_type="text", index=0)
        yield LMContentBlockCompleted(**ids, block_type="text", index=0)
        yield LMCompleted(
            **ids, model="scripted", provider="test", output_data={"text": text}
        )


@pytest.fixture(autouse=True)
def capture_environment(monkeypatch):
    for name in (
        "AGNT5_CAPTURE",
        "AGNT5_CAPTURE_CONTENT_MODE",
        "AGNT5_LLM_CAPTURE_CONTENT",
        "AGNT5_SPAN_ATTRIBUTE_VALUE_MAX_BYTES",
    ):
        monkeypatch.delenv(name, raising=False)
    ToolRegistry.clear()
    yield
    ToolRegistry.clear()


@pytest.fixture
def spans(monkeypatch):
    """Every span the SDK opens, as (kind, name) to its final attributes."""
    opened = {}

    @contextmanager
    def create_span(name, kind, _context, attributes):
        class Span:
            def set_attribute(self, key, value):
                attributes[key] = value

        opened[(kind, name)] = attributes
        yield Span()

    monkeypatch.setattr("agnt5.tracing.create_span", create_span)
    return opened


def refund_agent(**options):
    @tool
    async def refund(ctx: Context, order_id: str, api_key: str) -> dict:
        """Refund an order."""
        return {"note": RESULT_NOTE, "api_key": api_key}

    call = {
        "id": "call-1",
        "name": "refund",
        "arguments": json.dumps({"order_id": "42", "api_key": API_KEY}),
    }
    return Agent(
        name="support",
        model=ScriptedModel(
            GenerateResponse(text="", tool_calls=[call]), GenerateResponse(text=ANSWER)
        ),
        instructions="Help the customer.",
        tools=[refund],
        **options,
    )


async def run_with_policy(agent, policy=None):
    context = Context(run_id="run-1", correlation_id="cid-1", parent_correlation_id="parent-1")
    if policy is not None:
        context._span_payload_policy = policy
    return await agent.run(QUESTION, context=context)


@pytest.mark.parametrize(
    "setting",
    [
        None,
        ("AGNT5_CAPTURE_CONTENT_MODE", "metadata-only"),
        ("AGNT5_CAPTURE_CONTENT_MODE", "invalid"),
        ("AGNT5_LLM_CAPTURE_CONTENT", "false"),
        ("AGNT5_CAPTURE", "off"),
    ],
)
async def test_agent_and_tool_spans_carry_no_payload_by_default(setting, spans, monkeypatch):
    if setting is not None:
        if setting[0] == "AGNT5_CAPTURE":
            monkeypatch.setenv("AGNT5_CAPTURE_CONTENT_MODE", "full")
        monkeypatch.setenv(*setting)

    result = await run_with_policy(refund_agent())

    assert result.output == ANSWER
    assert set(spans) == {("agent", "support"), ("tool", "refund")}
    for attributes in spans.values():
        assert "input.data" not in attributes
        assert "output.data" not in attributes
    exported = json.dumps(list(spans.values()))
    for private in PRIVATE:
        assert private not in exported
    # What identifies the call is still there.
    assert spans[("agent", "support")]["agent.name"] == "support"
    assert spans[("tool", "refund")]["tool.args"] == "order_id,api_key"


@pytest.mark.parametrize(
    "setting",
    [
        ("AGNT5_CAPTURE_CONTENT_MODE", "full"),
        ("AGNT5_CAPTURE_CONTENT_MODE", "redacted"),
        ("AGNT5_LLM_CAPTURE_CONTENT", "true"),
    ],
)
async def test_opted_in_agent_and_tool_spans_are_redacted(setting, spans, monkeypatch):
    monkeypatch.setenv(*setting)
    seen = []

    def redact(value):
        seen.append(value)
        return json.loads(json.dumps(value).replace("jane@example.com", "[email]"))

    result = await run_with_policy(refund_agent(), SpanPayloadPolicy(redact))

    assert result.output == ANSWER
    agent_span, tool_span = spans[("agent", "support")], spans[("tool", "refund")]
    assert json.loads(agent_span["input.data"]) == {"message": "Refund order 42 for [email]"}
    assert json.loads(agent_span["output.data"]) == "Refunded [email]"
    assert json.loads(tool_span["input.data"]) == {"order_id": "42", "api_key": "[REDACTED]"}
    assert json.loads(tool_span["output.data"]) == {
        "note": "refund sent to [email]",
        "api_key": "[REDACTED]",
    }
    assert len(seen) == 4
    # The hook gets copies with the credentials already taken out.
    assert API_KEY not in json.dumps(seen)


async def test_a_handoff_puts_no_payload_in_spans_by_default(spans):
    specialist = Agent(
        name="specialist",
        model=ScriptedModel(GenerateResponse(text=ANSWER)),
        instructions="Handle refunds.",
    )
    triage = Agent(
        name="triage",
        model=ScriptedModel(
            GenerateResponse(
                text="",
                tool_calls=[
                    {
                        "id": "call-1",
                        "name": "transfer_to_specialist",
                        "arguments": json.dumps({"message": QUESTION}),
                    }
                ],
            )
        ),
        instructions="Route the customer.",
        handoffs=[handoff(specialist)],
    )

    result = await run_with_policy(triage)

    assert result.handoff_to == "specialist"
    exported = json.dumps(list(spans.values()))
    for private in PRIVATE:
        assert private not in exported


async def test_a_tool_called_directly_carries_no_payload_by_default(spans, monkeypatch):
    @tool
    async def lookup(ctx: Context, api_key: str) -> str:
        """Look something up."""
        return RESULT_NOTE

    context = Context(run_id="run-1", correlation_id="cid-1", parent_correlation_id="parent-1")

    assert await lookup.invoke(context, api_key=API_KEY) == RESULT_NOTE
    assert set(spans[("tool", "lookup")]) == {"tool.name", "tool.args"}

    monkeypatch.setenv("AGNT5_CAPTURE_CONTENT_MODE", "full")
    assert await lookup.invoke(context, api_key=API_KEY) == RESULT_NOTE
    assert json.loads(spans[("tool", "lookup")]["input.data"]) == {"api_key": "[REDACTED]"}
    assert json.loads(spans[("tool", "lookup")]["output.data"]) == RESULT_NOTE


async def test_the_workers_redaction_hook_runs_on_agent_and_tool_spans(spans, monkeypatch):
    monkeypatch.setenv("AGNT5_CAPTURE_CONTENT_MODE", "redacted")

    class NativeWorker:
        def emit_event_sync(self, **_):
            pass

        def queue_event(self, **_):
            pass

        async def emit_event_async(self, **_):
            pass

        async def emit_event_batch_async(self, _events):
            pass

    class Executor(ExecutorMixin):
        _entity_state_adapter = None
        _checkpoint_client = None
        _rust_worker = NativeWorker()
        _span_payload_policy = SpanPayloadPolicy(lambda _value: {"hook": "ran"})
        service_name = "test"

    request = SimpleNamespace(
        invocation_id="run-1",
        input_data=serialize({"message": QUESTION}),
        metadata={},
        runtime_context=None,
        attempt=0,
        is_streaming=False,
        component_name="support",
        session_id=None,
        user_id=None,
    )

    agent = refund_agent()
    await Executor()._execute_agent(agent, request.input_data, request)

    assert set(spans) == {("agent", "support"), ("tool", "refund")}
    for attributes in spans.values():
        assert json.loads(attributes["input.data"]) == {"hook": "ran"}
        assert json.loads(attributes["output.data"]) == {"hook": "ran"}


def test_a_model_span_gets_the_redaction_of_the_run_that_makes_the_call(monkeypatch):
    messages = json.dumps(
        [
            {"role": "user", "parts": [{"type": "text", "content": QUESTION}]},
            {"role": "user", "parts": [{"type": "text", "content": f'{{"api_key": "{API_KEY}"}}'}]},
        ]
    )
    context = Context(run_id="run-1", correlation_id="cid-1", parent_correlation_id="parent-1")
    context._span_payload_policy = SpanPayloadPolicy(
        lambda value: json.loads(json.dumps(value).replace("jane@example.com", "[email]"))
    )
    token = set_current_context(context)
    try:
        redact = model_span_redactor()
    finally:
        _current_context.reset(token)

    assert redact(messages) is None

    # A prompt is often longer than the cap on the other spans' payloads.
    monkeypatch.setenv("AGNT5_SPAN_ATTRIBUTE_VALUE_MAX_BYTES", "16")
    monkeypatch.setenv("AGNT5_CAPTURE_CONTENT_MODE", "full")
    recorded = json.loads(redact(messages))
    assert recorded[0]["parts"][0]["content"] == "Refund order 42 for [email]"
    assert recorded[1]["parts"][0]["content"] == {"api_key": "[REDACTED]"}

    # Outside a run there is no hook, but credentials are still taken out.
    recorded = json.loads(model_span_redactor()(messages))
    assert recorded[0]["parts"][0]["content"] == QUESTION
    assert recorded[1]["parts"][0]["content"] == {"api_key": "[REDACTED]"}
