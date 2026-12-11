"""Sources a model cites reach the caller.

With built-in web search, Claude and Gemini send the pages they used. The core
returns them as ``citations``; these tests check they survive every Python path
to the caller: a single call, a stream, a replayed call, and an agent run,
including one continued after a pause.
"""

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from agnt5 import Agent
from agnt5._serialization import serialize
from agnt5.agent import AgentContext, AgentRegistry, AgentResult, handoff
from agnt5.agent.events import AgentCompleted
from agnt5.lm import (
    Citation,
    GenerateRequest,
    GenerateResponse,
    LanguageModel,
    LMClient,
    Message,
    TokenUsage,
)
from agnt5.lm.events import (
    LMCompleted,
    LMContentBlockCompleted,
    LMContentBlockDelta,
    LMContentBlockStarted,
)
from agnt5.tool import ToolRegistry, tool
from agnt5.worker._executors import ExecutorMixin
from agnt5.workflow import WorkflowContext, WorkflowEntity

CRM = Citation(url="https://example.com/crm", title="CRM guide", cited_text="Built for firms.")
REVIEW = Citation(url="https://example.org/review", title="Review", cited_text=None)


@pytest.fixture(autouse=True)
def clear_registries():
    ToolRegistry.clear()
    AgentRegistry.clear()
    yield
    ToolRegistry.clear()
    AgentRegistry.clear()


def _bare_client(rust_lm) -> LMClient:
    client = LMClient.__new__(LMClient)
    client._provider = "anthropic"
    client._default_model = None
    client._rust_lm = rust_lm
    return client


def _native_response(citations):
    return SimpleNamespace(
        content="Firms like it.",
        usage=None,
        tool_calls=None,
        id="msg_1",
        finish_reason="end_turn",
        citations=citations,
    )


def test_native_citations_become_citation_objects():
    client = _bare_client(rust_lm=None)

    response = client._convert_response(
        _native_response(
            [CRM.to_dict(), {"url": REVIEW.url, "title": "Review", "cited_text": None}]
        )
    )

    assert response.text == "Firms like it."
    assert response.citations == [CRM, REVIEW]


def test_response_without_citations_has_an_empty_list():
    client = _bare_client(rust_lm=None)

    assert client._convert_response(_native_response([])).citations == []
    assert GenerateResponse(text="hi").citations == []


def test_cached_response_keeps_its_citations():
    response = GenerateResponse(text="Firms like it.", citations=[CRM, REVIEW])

    restored = GenerateResponse.from_dict(response.to_dict())

    assert restored.citations == [CRM, REVIEW]


def test_cached_response_without_citations_is_unchanged():
    assert "citations" not in GenerateResponse(text="hi").to_dict()
    assert GenerateResponse.from_dict({"text": "hi"}).citations == []


@pytest.mark.asyncio
async def test_stream_completion_event_carries_citations():
    async def stream_iter(**_kwargs):
        yield SimpleNamespace(
            chunk_type="completed",
            text="Firms like it.",
            model="claude-sonnet-5-5",
            usage=None,
            finish_reason="end_turn",
            tool_calls=None,
            citations=[CRM.to_dict()],
            block_type=None,
            index=None,
        )

    client = _bare_client(SimpleNamespace(stream_iter=stream_iter))
    request = GenerateRequest(model="anthropic/claude-sonnet-5-5", messages=[Message.user("q")])

    events = [event async for event in client.stream(request)]

    completed = [event for event in events if isinstance(event, LMCompleted)]
    assert len(completed) == 1
    assert completed[0].output_data["citations"] == [CRM.to_dict()]


class StreamingModel(LanguageModel):
    """Answers through stream(), as the agent loop calls it without tools."""

    def __init__(self, citations):
        self.citations = citations

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        raise NotImplementedError

    async def stream(self, request: GenerateRequest):
        ids = {"name": "mock", "correlation_id": "c", "parent_correlation_id": "p"}
        yield LMContentBlockStarted(**ids, block_type="text", index=0)
        yield LMContentBlockDelta(**ids, content="Firms like it.", block_type="text", index=0)
        yield LMContentBlockCompleted(**ids, block_type="text", index=0)
        yield LMCompleted(
            **ids,
            model="mock",
            provider="mock",
            output_data={
                "text": "Firms like it.",
                "citations": [citation.to_dict() for citation in self.citations],
            },
        )


@pytest.mark.asyncio
async def test_streaming_agent_run_returns_citations():
    agent = Agent(name="researcher", model=StreamingModel([CRM, REVIEW]), instructions="Answer.")

    result = await agent.run("Which CRM?")

    assert result.output == "Firms like it."
    assert result.citations == [CRM, REVIEW]


class TurnModel(LanguageModel):
    """Returns one scripted response per call, from generate() or, as the
    agent loop calls it without tools, from stream()."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        self.requests.append(request)
        return self.responses[len(self.requests) - 1]

    async def stream(self, request: GenerateRequest):
        response = await self.generate(request)
        yield LMCompleted(
            name="mock",
            correlation_id="c",
            parent_correlation_id="p",
            model="mock",
            provider="mock",
            output_data={
                "text": response.text,
                "tool_calls": response.tool_calls,
                "citations": [citation.to_dict() for citation in response.citations or []],
            },
        )


def _usage():
    return TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2)


@pytest.mark.asyncio
async def test_agent_collects_citations_from_every_turn_without_repeats():
    @tool
    async def lookup(ctx, name: str) -> str:
        """Look up a vendor."""
        return f"{name} is fine"

    model = TurnModel(
        [
            GenerateResponse(
                text="",
                tool_calls=[{"id": "call-1", "name": "lookup", "arguments": '{"name": "acme"}'}],
                usage=_usage(),
                citations=[CRM],
            ),
            GenerateResponse(text="Firms like it.", usage=_usage(), citations=[CRM, REVIEW]),
        ]
    )
    agent = Agent(name="researcher", model=model, instructions="Answer.", tools=[lookup])

    result = await agent.run("Which CRM?")

    assert len(model.requests) == 2
    assert result.citations == [CRM, REVIEW]


def _workflow_ctx() -> WorkflowContext:
    return WorkflowContext(workflow_entity=WorkflowEntity(run_id="cite-run"), run_id="cite-run")


@pytest.mark.asyncio
async def test_agent_resumed_after_a_pause_keeps_earlier_citations():
    model = TurnModel([GenerateResponse(text="Firms like it.", usage=_usage(), citations=[REVIEW])])
    agent = Agent(name="researcher", model=model, instructions="Answer.")

    with pytest.warns(DeprecationWarning, match="resume_from_hitl"):
        result = await agent.resume_from_hitl(
            context=_workflow_ctx(),
            agent_context={
                "messages": [{"role": "user", "content": "Which CRM?"}],
                "iteration": 0,
                "all_tool_calls": [],
                "all_citations": [CRM.to_dict()],
                "tool_results": [],
                "pending_tool_call": {"name": "ask_user", "arguments": "{}", "tool_call_index": 0},
            },
            user_response="small firms",
        )

    assert result.citations == [CRM, REVIEW]


@pytest.mark.asyncio
async def test_agent_paused_before_citations_were_kept_resumes_without_them():
    model = TurnModel([GenerateResponse(text="Firms like it.", usage=_usage())])
    agent = Agent(name="researcher", model=model, instructions="Answer.")

    with pytest.warns(DeprecationWarning, match="resume_from_hitl"):
        result = await agent.resume_from_hitl(
            context=_workflow_ctx(),
            agent_context={
                "messages": [{"role": "user", "content": "Which CRM?"}],
                "iteration": 0,
                "all_tool_calls": [],
                "tool_results": [],
                "pending_tool_call": {"name": "ask_user", "arguments": "{}", "tool_call_index": 0},
            },
            user_response="small firms",
        )

    assert result.output == "Firms like it."
    assert result.citations == []


# Hosted agents: the worker records and returns the agent's result itself.


class _PayloadWorker:
    """Records each emitted event's type and payload."""

    def __init__(self) -> None:
        self.events: list[tuple[str, Any]] = []

    def _record(self, event_type, data):
        if isinstance(data, (bytes, bytearray)) and data:
            data = json.loads(data)
        self.events.append((event_type, data))

    def emit_event_sync(self, *, event_type: str, **kwargs) -> None:
        self._record(event_type, kwargs.get("event_data"))

    async def emit_event_async(self, *, event_type: str, **kwargs) -> None:
        self._record(event_type, kwargs.get("event_data"))

    async def emit_event_batch_async(self, events) -> None:
        for event in events:
            self._record(event[1], event[2])

    def queue_event(self, *, event_type: str, **kwargs) -> None:
        self._record(event_type, kwargs.get("event_data"))

    def output_of(self, event_type: str) -> Any:
        payloads = [data for kind, data in self.events if kind == event_type]
        assert payloads, f"no {event_type} event in {[kind for kind, _ in self.events]}"
        data = payloads[-1]
        return data.get("output_data", data) if isinstance(data, dict) else data


class _HostedExecutor(ExecutorMixin):
    def __init__(self, worker) -> None:
        self._entity_state_adapter = object()
        self._checkpoint_client = None
        self._rust_worker = worker
        self.service_name = "test"


def _hosted_request():
    return SimpleNamespace(
        invocation_id="run-cited-agent",
        input_data=serialize({"message": "Which CRM?"}),
        runtime_context=None,
        metadata={},
        session_id="",
        user_id="",
        attempt=0,
        is_streaming=True,
        component_name="researcher",
    )


class _StreamingHostedAgent:
    name = "researcher"

    def __init__(self, citations):
        self.citations = citations

    async def stream(self, message, context):
        output = {"output": "Firms like it.", "tool_calls": []}
        if self.citations:
            output["citations"] = [citation.to_dict() for citation in self.citations]
        yield AgentCompleted(
            name=self.name,
            correlation_id="agent-1",
            parent_correlation_id="run-1",
            output_data=output,
        )


class _NonStreamingHostedAgent:
    name = "researcher"

    def stream(self, message, context):
        async def finish():
            return AgentResult(
                output="Firms like it.", tool_calls=[], context=context, citations=[CRM, REVIEW]
            )

        return finish()


@pytest.mark.asyncio
async def test_hosted_streaming_agent_records_and_returns_citations():
    worker = _PayloadWorker()

    await _HostedExecutor(worker)._execute_agent(
        _StreamingHostedAgent([CRM, REVIEW]), b"", _hosted_request()
    )

    expected = [CRM.to_dict(), REVIEW.to_dict()]
    assert worker.output_of("agent.completed")["citations"] == expected
    assert worker.output_of("run.completed")["citations"] == expected


@pytest.mark.asyncio
async def test_hosted_agent_without_citations_records_the_same_result_as_before():
    worker = _PayloadWorker()

    await _HostedExecutor(worker)._execute_agent(_StreamingHostedAgent([]), b"", _hosted_request())

    assert worker.output_of("run.completed") == {"output": "Firms like it.", "tool_calls": []}


@pytest.mark.asyncio
async def test_hosted_non_streaming_agent_records_and_returns_citations():
    worker = _PayloadWorker()

    await _HostedExecutor(worker)._execute_agent(_NonStreamingHostedAgent(), b"", _hosted_request())

    assert worker.output_of("run.completed")["citations"] == [CRM.to_dict(), REVIEW.to_dict()]


# Handoffs: the target's answer is what the run returns, so its sources must be too.


@pytest.mark.asyncio
async def test_handoff_result_carries_the_target_agents_citations():
    target = Agent(name="target", model=StreamingModel([REVIEW]), instructions="Answer.")
    source = Agent(
        name="source",
        model=TurnModel(
            [
                GenerateResponse(
                    text="",
                    tool_calls=[
                        {
                            "id": "call-1",
                            "name": "transfer_to_target",
                            "arguments": '{"message": "Which CRM?"}',
                        }
                    ],
                    usage=_usage(),
                    citations=[CRM],
                )
            ]
        ),
        instructions="Route.",
        handoffs=[handoff(target, "Transfer to target")],
    )
    ctx = AgentContext(run_id="run-handoff-citations", agent_name="source")
    ctx.emit = lambda event: None
    ctx._emit_checkpoint_async = AsyncMock()

    result = await source.run("Which CRM?", context=ctx)

    assert result.handoff_to == "target"
    assert result.output == "Firms like it."
    assert result.citations == [CRM, REVIEW]
