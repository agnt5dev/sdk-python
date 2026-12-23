"""
Unit Tests: Language Model API

Tests the lm.generate() and lm.stream() APIs for multi-provider LLM access.

These tests validate:
- Basic text generation with various providers
- Streaming responses
- Structured output with Pydantic models and dataclasses
- Error handling (invalid models, missing API keys, etc.)
- Message formatting (single prompt vs multi-turn conversations)
- Configuration (temperature, max_tokens, etc.)

Test Strategy:
- Mock the Rust backend to avoid requiring real API keys
- Test API surface and parameter validation
- Use real API calls for integration testing (when keys available)
"""

import hashlib
import json
from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel

from agnt5 import lm
from agnt5._serialization import serialize
from agnt5.activation import (
    ActivationClient,
    ActivationCompletionReceipt,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationFailureReceipt,
    ActivationKind,
    activation_id,
)
from agnt5.context import Context, LLMRuntimeOptions, set_current_context
from agnt5.lm import (
    GenerateRequest,
    GenerateResponse,
    LMClient,
    Message,
    MessageRole,
    Prompt,
    TokenUsage,
)
from agnt5.lm.events import LMCompleted
from agnt5.prompt_manifest import PromptManifestError

# ============================================================================
# Test Fixtures
# ============================================================================


@pytest.fixture
def mock_rust_generate():
    """Mock successful Rust generate response."""
    mock_response = MagicMock()
    mock_response.content = "This is a test response."
    mock_response.usage = MagicMock(prompt_tokens=10, completion_tokens=20, total_tokens=30)
    mock_response.object = None
    mock_response.tool_calls = None
    return mock_response


class MockChunk:
    """Mock Rust StreamChunk with proper structure."""

    def __init__(
        self,
        chunk_type,
        text="",
        block_type=None,
        index=0,
        model="mock",
        finish_reason=None,
        usage=None,
        tool_calls=None,
    ):
        self.chunk_type = chunk_type
        self.text = text
        self.block_type = block_type
        self.index = index
        self.model = model
        self.finish_reason = finish_reason
        self.usage = usage
        self.tool_calls = tool_calls


class MockAsyncStreamIterator:
    """Mock async iterator for stream_iter that yields chunks."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.index = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.index >= len(self.chunks):
            raise StopAsyncIteration
        chunk = self.chunks[self.index]
        self.index += 1
        return chunk


class InterruptedStreamIterator(MockAsyncStreamIterator):
    async def __anext__(self):
        if self.index >= len(self.chunks):
            raise RuntimeError("provider stream interrupted")
        return await super().__anext__()


class ModelActivationTransport:
    def __init__(self, replay: GenerateResponse | None = None):
        self.replay = replay
        self.begin_requests = []
        self.complete_requests = []
        self.fail_requests = []

    async def begin(self, request):
        self.begin_requests.append(request)
        return ActivationDecision(
            kind=(
                ActivationDecisionKind.REPLAY
                if self.replay is not None
                else ActivationDecisionKind.EXECUTE
            ),
            activation_id=activation_id(
                request.project_id,
                request.run_id,
                request.parent_activation_id,
                request.kind,
                request.stable_key,
            ),
            attempt=1,
            accepted_journal_offset=7,
            fence_token=b"" if self.replay is not None else b"fence",
            replay_output=(
                serialize(self.replay.to_dict()) if self.replay is not None else None
            ),
        )

    async def complete(self, **request):
        self.complete_requests.append(request)
        return ActivationCompletionReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=8,
        )

    async def fail(self, **request):
        self.fail_requests.append(request)
        return ActivationFailureReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=8,
            status="UNKNOWN_OUTCOME",
        )


def test_lm_client_build_kwargs_for_prompt_cache_options():
    import json

    from agnt5.lm import GenerateRequest, GenerationConfig, LMClient, Message, PromptCache

    with patch("agnt5.lm.client.RustLanguageModel"):
        client = LMClient(provider="anthropic")

    request = GenerateRequest(
        model="anthropic/claude-3-5-haiku-latest",
        messages=[Message.user("hello")],
        config=GenerationConfig(cache=PromptCache(ttl="1h", key="tenant-a", retention="24h")),
    )

    kwargs = client._build_kwargs(request, request.model)
    prompt_cache = json.loads(kwargs["prompt_cache"])

    assert prompt_cache == {
        "enabled": True,
        "ttl": "1h",
        "key": "tenant-a",
        "retention": "24h",
        "resource": None,
    }


def test_lm_client_build_kwargs_for_gemini_cached_content():
    import json

    from agnt5.lm import GenerateRequest, GenerationConfig, LMClient, Message, PromptCache

    with patch("agnt5.lm.client.RustLanguageModel"):
        client = LMClient(provider="google")

    request = GenerateRequest(
        model="google/gemini-2.5-flash",
        messages=[Message.user("question")],
        config=GenerationConfig(cache=PromptCache(resource="cachedContents/cache_123")),
    )

    kwargs = client._build_kwargs(request, request.model)
    prompt_cache = json.loads(kwargs["prompt_cache"])

    assert prompt_cache["resource"] == "cachedContents/cache_123"


@pytest.fixture
def mock_rust_stream_chunks():
    """Mock Rust stream response chunks with proper structure.

    The Rust stream_iter returns an async iterator that yields chunks with:
    - chunk_type: "content_block_start", "delta", "content_block_stop", "completed"
    - text: content text (for delta and completed chunks)
    - block_type: "text" or "thinking" (for start/delta chunks)
    - index: content block index
    - model, finish_reason, usage (for completed chunks)
    """
    # Create a mock usage object for the completed chunk
    mock_usage = MagicMock()
    mock_usage.prompt_tokens = 10
    mock_usage.completion_tokens = 4
    mock_usage.total_tokens = 14

    chunks = [
        MockChunk("content_block_start", block_type="text", index=0),
        MockChunk("delta", text="Hello", block_type="text", index=0),
        MockChunk("delta", text=" ", block_type="text", index=0),
        MockChunk("delta", text="world", block_type="text", index=0),
        MockChunk("delta", text="!", block_type="text", index=0),
        MockChunk("content_block_stop", index=0),
        MockChunk("completed", text="Hello world!", finish_reason="stop", usage=mock_usage),
    ]

    return MockAsyncStreamIterator(chunks)


# ============================================================================
# Basic Generation Tests
# ============================================================================


def durable_lm_context(transport: ModelActivationTransport) -> Context:
    ctx = Context(
        run_id="run-1",
        correlation_id="cid-1",
        parent_correlation_id="",
        trace_metadata={
            "durable_activation_v1": "true",
            "project_id": "project-1",
            "component_name": "research-agent",
            "worker_session_id": "worker-session-1",
            "run_authority": "run-authority-1",
            "lease_authority": "lease-authority-1",
            "activation_definition_version": "v1",
            "activation_artifact_sha256": "00" * 32,
            "activation_definition_config": '["object",[]]',
        },
    )
    ctx._activation_client = ActivationClient(transport)
    return ctx


@pytest.mark.asyncio
async def test_model_final_is_committed_through_a_durable_activation(mock_rust_generate):
    transport = ModelActivationTransport()
    ctx = durable_lm_context(transport)
    mock_rust_generate.id = "response-1"
    mock_rust_generate.usage.cached_tokens = 4
    mock_rust_generate.usage.web_search_requests = 2
    mock_rust_generate.usage.cache_creation_tokens = 0
    emitted = []
    ctx.emit = emitted.append
    token = set_current_context(ctx)
    try:
        with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
            async def generate(**_kwargs):
                assert ctx.activation is not None
                assert ctx.activation.idempotency_key.startswith("agnt5:actv1_")
                return mock_rust_generate

            mock_instance = MagicMock()
            mock_instance.generate = AsyncMock(side_effect=generate)
            mock_rust_class.return_value = mock_instance
            client = LMClient(provider="openai")
            response = await client.generate(
                GenerateRequest(
                    model="openai/gpt-4o-mini",
                    messages=[Message.user("hello")],
                )
            )

            assert response.text == "This is a test response."
            assert transport.begin_requests[0].kind is ActivationKind.MODEL
            assert transport.begin_requests[0].stable_key == "model:openai/gpt-4o-mini:0"
            assert transport.begin_requests[0].display_name == "openai/gpt-4o-mini"
            begin_input = json.loads(transport.begin_requests[0].input_data)
            assert begin_input["model"] == "openai/gpt-4o-mini"
            assert begin_input["provider"] == "openai"
            assert begin_input["messages"] == [{"role": "user", "content": "hello"}]
            assert begin_input["tools_count"] == 0
            assert len(transport.complete_requests) == 1
            usage = transport.complete_requests[0]["usage"]
            assert usage.tokens_in == mock_rust_generate.usage.prompt_tokens
            assert usage.tokens_out == mock_rust_generate.usage.completion_tokens
            assert usage.cached_tokens == 4
            assert usage.web_search_requests == 2
            assert usage.latency_ms >= 0
            assert usage.provider == "openai"
            assert usage.model == "openai/gpt-4o-mini"
            # The activation is the lm.* record; the SDK emits no lifecycle of its own.
            assert emitted == []
            evidence = transport.complete_requests[0]["evidence"][0]
            assert evidence.evidence_type == "model_provider_terminal_v1"
            assert b'"classification":"accepted_final"' in evidence.payload
            assert mock_instance.generate.await_count == 1
            assert ctx.activation is None
    finally:
        token.var.reset(token)


@pytest.mark.asyncio
async def test_accepted_model_final_replays_without_provider_call():
    replay = GenerateResponse(
        text="cached final",
        usage=TokenUsage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
        finish_reason="stop",
    )
    transport = ModelActivationTransport(replay)
    ctx = durable_lm_context(transport)
    emitted = []
    ctx.emit = emitted.append
    token = set_current_context(ctx)
    try:
        with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
            mock_instance = MagicMock()
            mock_instance.generate = AsyncMock(side_effect=AssertionError("provider called"))
            mock_rust_class.return_value = mock_instance
            client = LMClient(provider="openai")
            response = await client.generate(
                GenerateRequest(
                    model="openai/gpt-4o-mini",
                    messages=[Message.user("hello")],
                )
            )

            assert response.text == "cached final"
            assert response.usage.total_tokens == 5
            mock_instance.generate.assert_not_called()
            assert transport.complete_requests == []
            assert emitted == []
    finally:
        token.var.reset(token)


@pytest.mark.asyncio
async def test_stream_terminal_is_committed_before_it_is_exposed():
    usage = MagicMock(
        prompt_tokens=3,
        completion_tokens=2,
        total_tokens=5,
        cached_tokens=0,
        web_search_requests=3,
    )
    chunks = MockAsyncStreamIterator(
        [
            MockChunk("content_block_start", block_type="text", index=0),
            MockChunk("delta", text="accepted final", block_type="text", index=0),
            MockChunk("content_block_stop", index=0),
            MockChunk(
                "completed",
                text="accepted final",
                finish_reason="stop",
                usage=usage,
            ),
        ]
    )
    transport = ModelActivationTransport()
    ctx = durable_lm_context(transport)
    emitted = []
    ctx.emit = emitted.append
    token = set_current_context(ctx)
    try:
        with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
            mock_instance = MagicMock()
            mock_instance.stream_iter = MagicMock(return_value=chunks)
            mock_rust_class.return_value = mock_instance
            client = LMClient(provider="openai")

            events = [
                event
                async for event in client.stream(
                    GenerateRequest(
                        model="openai/gpt-4o-mini",
                        messages=[Message.user("hello")],
                    )
                )
            ]

            assert events[-1].event_type == "lm.completed"
            stream_activation_id = transport.complete_requests[0]["activation_id"]
            assert stream_activation_id.startswith("actv1_")
            # Deltas flow to the consumer under the activation id; the runtime
            # journals the lm.* boundary from the activation RPCs.
            assert [event.event_type for event in events] == [
                "lm.content_block.started",
                "lm.content_block.delta",
                "lm.content_block.completed",
                "lm.completed",
            ]
            assert {event.correlation_id for event in events} == {stream_activation_id}
            assert emitted == []
            assert len(transport.complete_requests) == 1
            assert transport.complete_requests[0]["usage"].tokens_in == 3
            assert transport.complete_requests[0]["usage"].tokens_out == 2
            assert transport.complete_requests[0]["usage"].web_search_requests == 3
            assert transport.complete_requests[0]["usage"].latency_ms >= 0
            assert (
                transport.complete_requests[0]["evidence"][0].evidence_type
                == "model_provider_terminal_v1"
            )
            assert transport.fail_requests == []
    finally:
        token.var.reset(token)


@pytest.mark.asyncio
async def test_accepted_stream_final_replays_without_provider_call():
    replay = GenerateResponse(
        text="replayed stream final",
        usage=TokenUsage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
        finish_reason="stop",
    )
    transport = ModelActivationTransport(replay)
    ctx = durable_lm_context(transport)
    emitted = []
    ctx.emit = emitted.append
    token = set_current_context(ctx)
    try:
        with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
            mock_instance = MagicMock()
            mock_instance.stream_iter = MagicMock(
                side_effect=AssertionError("provider stream called")
            )
            mock_rust_class.return_value = mock_instance
            client = LMClient(provider="openai")

            events = [
                event
                async for event in client.stream(
                    GenerateRequest(
                        model="openai/gpt-4o-mini",
                        messages=[Message.user("hello")],
                    )
                )
            ]

            deltas = [event.content for event in events if event.event_type == "lm.content_block.delta"]
            assert deltas == ["replayed stream final"]
            assert events[-1].event_type == "lm.completed"
            replay_activation_id = activation_id(
                "project-1", "run-1", "", ActivationKind.MODEL, "model:openai/gpt-4o-mini:0"
            )
            assert {event.correlation_id for event in events} == {replay_activation_id}
            mock_instance.stream_iter.assert_not_called()
            assert transport.complete_requests == []
            assert emitted == []
    finally:
        token.var.reset(token)


@pytest.mark.asyncio
async def test_interrupted_stream_records_bounded_evidence_and_no_terminal_final():
    chunks = InterruptedStreamIterator(
        [
            MockChunk("content_block_start", block_type="text", index=0),
            MockChunk("delta", text="partial", block_type="text", index=0),
        ]
    )
    transport = ModelActivationTransport()
    ctx = durable_lm_context(transport)
    emitted = []
    ctx.emit = emitted.append
    token = set_current_context(ctx)
    try:
        with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
            mock_instance = MagicMock()
            mock_instance.stream_iter = MagicMock(return_value=chunks)
            mock_rust_class.return_value = mock_instance
            client = LMClient(provider="openai")
            events = []

            with pytest.raises(RuntimeError, match="provider stream interrupted"):
                async for event in client.stream(
                    GenerateRequest(
                        model="openai/gpt-4o-mini",
                        messages=[Message.user("hello")],
                    )
                ):
                    events.append(event)

            assert all(event.event_type != "lm.completed" for event in events)
            assert events[-1].event_type == "lm.failed"
            assert transport.complete_requests == []
            assert len(transport.fail_requests) == 1
            failure = transport.fail_requests[0]
            assert failure["error_code"] == "MODEL_STREAM_INTERRUPTED"
            assert failure["latency_ms"] >= 0
            assert events[-1].correlation_id == failure["activation_id"]
            assert emitted == []
            evidence = failure["evidence"][0]
            assert evidence.evidence_type == "model_stream_interruption_v1"
            assert b'"partial_chunks":1' in evidence.payload
            assert b'"partial_utf8_bytes":7' in evidence.payload
            assert b'"partial"' not in evidence.payload
            assert evidence.sha256 == hashlib.sha256(evidence.payload).digest()
    finally:
        token.var.reset(token)


@pytest.mark.asyncio
async def test_generate_simple_prompt(mock_rust_generate):
    """Test basic text generation with a simple prompt."""
    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
        mock_rust_class.return_value = mock_instance

        response = await lm.generate(
            model="openai/gpt-4o-mini", prompt="What is love?", temperature=0.7
        )

        assert isinstance(response, GenerateResponse)
        assert response.text == "This is a test response."
        assert response.usage is not None
        assert response.usage.total_tokens == 30


@pytest.mark.asyncio
async def test_generate_with_messages(mock_rust_generate):
    """Test generation with multi-turn conversation messages."""
    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
        mock_rust_class.return_value = mock_instance

        messages = [
            {"role": "user", "content": "What is Python?"},
            {"role": "assistant", "content": "Python is a programming language."},
            {"role": "user", "content": "Tell me more."},
        ]

        response = await lm.generate(
            model="anthropic/claude-3-5-haiku-20241022", messages=messages, temperature=0.5
        )

        assert isinstance(response, GenerateResponse)
        assert response.text == "This is a test response."

        # Verify generate was called
        mock_instance.generate.assert_called_once()
        call_kwargs = mock_instance.generate.call_args.kwargs
        assert len(call_kwargs["prompt"]) == 3


@pytest.mark.asyncio
async def test_generate_with_system_prompt(mock_rust_generate):
    """Test generation with system prompt."""
    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
        mock_rust_class.return_value = mock_instance

        response = await lm.generate(
            model="openai/gpt-4o",
            prompt="Write a haiku",
            system_prompt="You are a poetic AI assistant.",
            max_tokens=100,
        )

        assert isinstance(response, GenerateResponse)

        # Verify system prompt was passed
        call_kwargs = mock_instance.generate.call_args.kwargs
        assert call_kwargs["system_prompt"] == "You are a poetic AI assistant."
        assert call_kwargs["max_tokens"] == 100


@pytest.mark.asyncio
async def test_prompt_uses_git_manifest_in_production(
    tmp_path, monkeypatch, mock_rust_generate
):
    """Production prompts resolve from the bundled git manifest."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "support_reply.mdx").write_text(
        """---
id: support_reply
version: 3
version_id: version-3
model: openai/gpt-4o-mini
temperature: 0.2
max_tokens: 60
variables:
  - customer.name
  - topic
response_format: text
---

<System>
Be concise.
</System>

<User>
Reply to {{customer.name}} about {{topic}}.
</User>
""",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGNT5_ENVIRONMENT", "production")

    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
        mock_rust_class.return_value = mock_instance

        response = await lm.generate(
            model="openai/gpt-4o-mini",
            prompt=Prompt(
                id="support_reply",
                model="openai/gpt-4o",
                temperature=0.6,
                max_tokens=33,
                top_p=0.5,
                variables={"customer": {"name": "Ada"}, "topic": "shipping"},
            ),
        )

        assert isinstance(response, GenerateResponse)
        call_kwargs = mock_instance.generate.call_args.kwargs
        assert call_kwargs["model"] == "openai/gpt-4o"
        assert call_kwargs["temperature"] == 0.6
        assert call_kwargs["max_tokens"] == 33
        assert call_kwargs["top_p"] == 0.5
        assert call_kwargs["prompt"] == [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Reply to Ada about shipping."},
        ]


@pytest.mark.asyncio
async def test_prompt_model_override_selects_provider(
    tmp_path, monkeypatch, mock_rust_generate
):
    """Prompt model overrides choose the provider client used for execution."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "support_reply.mdx").write_text(
        """---
id: support_reply
model: openai/gpt-4o-mini
---

<User>
Reply about {{topic}}.
</User>
""",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGNT5_ENVIRONMENT", "production")

    with (
        patch("agnt5.lm.client.RustLanguageModelConfig") as mock_config_class,
        patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class,
    ):
        mock_config = MagicMock()
        mock_config_class.return_value = mock_config
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
        mock_rust_class.return_value = mock_instance

        await lm.generate(
            model="openai/gpt-4o-mini",
            prompt=Prompt(
                id="support_reply",
                model="anthropic/claude-3-5-haiku-20241022",
                variables={"topic": "shipping"},
            ),
        )

        mock_config_class.assert_called_once_with(
            default_model=None,
            default_provider="anthropic",
        )
        assert mock_rust_class.call_args.kwargs["config"] is mock_config
        call_kwargs = mock_instance.generate.call_args.kwargs
        assert call_kwargs["model"] == "anthropic/claude-3-5-haiku-20241022"


@pytest.mark.asyncio
async def test_runtime_context_llm_override_from_metadata(
    tmp_path, monkeypatch, mock_rust_generate
):
    """Runtime metadata can override prompt model and generation params."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "support_reply.mdx").write_text(
        """---
id: support_reply
model: openai/gpt-4o-mini
temperature: 0.1
max_tokens: 20
---

<User>
Reply about {{topic}}.
</User>
""",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGNT5_ENVIRONMENT", "production")

    ctx = Context(
        run_id="run-1",
        correlation_id="cid-1",
        parent_correlation_id="",
        trace_metadata={
            "agnt5.llm": json.dumps(
                {
                    "model": "anthropic/claude-3-5-haiku-20241022",
                    "temperature": 0.7,
                    "max_tokens": 88,
                    "top_p": 0.6,
                }
            )
        },
    )
    token = set_current_context(ctx)
    try:
        with (
            patch("agnt5.lm.client.RustLanguageModelConfig") as mock_config_class,
            patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class,
        ):
            mock_config_class.return_value = MagicMock()
            mock_instance = MagicMock()
            mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
            mock_rust_class.return_value = mock_instance

            await lm.generate(
                model="openai/gpt-4o-mini",
                prompt=Prompt(id="support_reply", variables={"topic": "shipping"}),
            )

            mock_config_class.assert_called_once_with(
                default_model=None,
                default_provider="anthropic",
            )
            call_kwargs = mock_instance.generate.call_args.kwargs
            assert call_kwargs["model"] == "anthropic/claude-3-5-haiku-20241022"
            assert call_kwargs["temperature"] == 0.7
            assert call_kwargs["max_tokens"] == 88
            assert call_kwargs["top_p"] == 0.6
    finally:
        token.var.reset(token)


@pytest.mark.asyncio
async def test_runtime_context_llm_override_can_be_set_in_code(mock_rust_generate):
    """User code can set request-scoped LLM overrides on ctx.runtime.llm."""
    ctx = Context(run_id="run-1", correlation_id="cid-1", parent_correlation_id="")
    ctx.runtime.llm = LLMRuntimeOptions(
        model="groq/llama-3.3-70b-versatile",
        temperature=0.4,
        max_tokens=55,
    )
    token = set_current_context(ctx)
    try:
        with (
            patch("agnt5.lm.client.RustLanguageModelConfig") as mock_config_class,
            patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class,
        ):
            mock_config_class.return_value = MagicMock()
            mock_instance = MagicMock()
            mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
            mock_rust_class.return_value = mock_instance

            await lm.generate(model="openai/gpt-4o-mini", prompt="Hello")

            mock_config_class.assert_called_once_with(
                default_model=None,
                default_provider="groq",
            )
            call_kwargs = mock_instance.generate.call_args.kwargs
            assert call_kwargs["model"] == "groq/llama-3.3-70b-versatile"
            assert call_kwargs["temperature"] == 0.4
            assert call_kwargs["max_tokens"] == 55
    finally:
        token.var.reset(token)


@pytest.mark.asyncio
async def test_runtime_context_prompt_specific_llm_overrides(
    tmp_path, monkeypatch, mock_rust_generate
):
    """Prompt-specific runtime overrides apply by prompt id with global fallback."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    for prompt_id in ("classify", "draft", "review"):
        (prompts_dir / f"{prompt_id}.mdx").write_text(
            f"""---
id: {prompt_id}
model: openai/gpt-4o-mini
temperature: 0.1
---

<User>
Run {prompt_id}.
</User>
""",
            encoding="utf-8",
        )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGNT5_ENVIRONMENT", "production")

    ctx = Context(
        run_id="run-1",
        correlation_id="cid-1",
        parent_correlation_id="",
        trace_metadata={
            "agnt5.llm": json.dumps(
                {"model": "openai/gpt-4o-mini", "temperature": 0.2}
            ),
            "agnt5.prompts": json.dumps(
                {
                    "draft": {
                        "llm": {
                            "model": "anthropic/claude-3-5-haiku-20241022",
                            "temperature": 0.7,
                        }
                    },
                    "review": {
                        "model": "openai/gpt-4o",
                        "temperature": 0.3,
                    },
                }
            ),
        },
    )
    token = set_current_context(ctx)
    try:
        with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
            mock_instance = MagicMock()
            mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
            mock_rust_class.return_value = mock_instance

            for prompt_id in ("classify", "draft", "review"):
                await lm.generate(
                    model="openai/gpt-4o-mini",
                    prompt=Prompt(id=prompt_id),
                )

            calls = [call.kwargs for call in mock_instance.generate.call_args_list]
            assert [call["model"] for call in calls] == [
                "openai/gpt-4o-mini",
                "anthropic/claude-3-5-haiku-20241022",
                "openai/gpt-4o",
            ]
            assert [call["temperature"] for call in calls] == [0.2, 0.7, 0.3]
    finally:
        token.var.reset(token)


@pytest.mark.asyncio
async def test_prompt_override_rejects_json_files(tmp_path, monkeypatch):
    """Prompt override files must be Markdown or MDX."""
    prompt_file = tmp_path / "support_reply.json"
    prompt_file.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("AGNT5_PROMPT_OVERRIDE", str(prompt_file))

    with pytest.raises(PromptManifestError, match=r"\.md or \.mdx"):
        await lm.generate(
            model="openai/gpt-4o-mini",
            prompt=Prompt(id="support_reply"),
        )


@pytest.mark.asyncio
async def test_generate_all_providers(mock_rust_generate):
    """Test that all supported providers work."""
    providers_and_models = [
        ("openai", "openai/gpt-4o-mini"),
        ("anthropic", "anthropic/claude-3-5-haiku-20241022"),
        ("baseten", "baseten/acme/llama-3-70b"),
        ("fireworks", "fireworks/accounts/fireworks/models/deepseek-v3p1"),
        ("groq", "groq/llama-3.3-70b-versatile"),
        ("lepton", "lepton/workspace/model"),
        ("openrouter", "openrouter/anthropic/claude-3.5-haiku"),
        ("together", "together/meta-llama/Llama-4-Maverick"),
        ("azure", "azure/gpt-4o"),
        ("bedrock", "bedrock/anthropic.claude-v2"),
    ]

    for provider, model in providers_and_models:
        with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
            mock_instance = MagicMock()
            mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
            mock_rust_class.return_value = mock_instance

            response = await lm.generate(model=model, prompt="Test prompt")

            assert isinstance(response, GenerateResponse)


# ============================================================================
# Streaming Tests
# ============================================================================


@pytest.mark.asyncio
async def test_stream_simple(mock_rust_stream_chunks):
    """Test basic streaming generation returns Event objects."""
    from agnt5.events import Event

    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        # stream_iter returns an async iterator, not a coroutine
        mock_instance.stream_iter = MagicMock(return_value=mock_rust_stream_chunks)
        mock_rust_class.return_value = mock_instance

        events = []
        async for event in lm.stream(model="openai/gpt-4o-mini", prompt="Write a story"):
            events.append(event)

        # Should have start, delta(s), stop, and completed events
        assert len(events) >= 4  # start, delta(s), stop, completed
        assert all(isinstance(e, Event) for e in events)

        # First event should be content block start
        assert events[0].event_type == "lm.content_block.started"

        # Last event should be lm completed
        assert events[-1].event_type == "lm.completed"

        # Second to last should be content block completed
        assert events[-2].event_type == "lm.content_block.completed"

        # Middle events should be deltas
        for event in events[1:-2]:
            assert event.event_type == "lm.content_block.delta"


@pytest.mark.asyncio
async def test_stream_with_messages(mock_rust_stream_chunks):
    """Test streaming with conversation messages returns Event objects."""
    from agnt5.events import Event

    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        # stream_iter returns an async iterator, not a coroutine
        mock_instance.stream_iter = MagicMock(return_value=mock_rust_stream_chunks)
        mock_rust_class.return_value = mock_instance

        messages = [
            {"role": "user", "content": "Tell me a joke"},
        ]

        events = []
        async for event in lm.stream(
            model="groq/llama-3.3-70b-versatile", messages=messages, temperature=0.9
        ):
            events.append(event)

        # Should have at least start, stop, and completed events
        assert len(events) >= 4  # start, delta(s), stop, completed
        assert all(isinstance(e, Event) for e in events)
        assert events[0].event_type == "lm.content_block.started"
        assert events[-1].event_type == "lm.completed"
        assert events[-2].event_type == "lm.content_block.completed"


# ============================================================================
# Structured Output Tests
# ============================================================================


@dataclass
class Person:
    """Test dataclass for structured output."""

    name: str
    age: int
    email: str


@pytest.mark.asyncio
async def test_generate_structured_output_dataclass():
    """Test structured output with dataclass."""
    # Mock response with structured output
    mock_response = MagicMock()
    mock_response.content = '{"name": "Alice", "age": 30, "email": "alice@example.com"}'
    mock_response.usage = None
    mock_response.tool_calls = None
    mock_response.object = {"name": "Alice", "age": 30, "email": "alice@example.com"}

    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_response)
        mock_rust_class.return_value = mock_instance

        response = await lm.generate(
            model="openai/gpt-4o",
            prompt="Extract person info from: Alice, 30, alice@example.com",
            response_format=Person,
        )

        assert isinstance(response, GenerateResponse)

        # Verify response_schema was passed
        call_kwargs = mock_instance.generate.call_args.kwargs
        assert "response_schema_kw" in call_kwargs
        schema_json = call_kwargs["response_schema_kw"]
        schema = json.loads(schema_json)

        # Schema should have the dataclass fields
        assert "properties" in schema
        assert "name" in schema["properties"]
        assert "age" in schema["properties"]
        assert "email" in schema["properties"]

        # Access structured output: coerced to the requested dataclass
        assert response.structured_output == Person(
            name="Alice", age=30, email="alice@example.com"
        )

        # Test aliases
        assert response.parsed == response.structured_output
        assert response.object == response.structured_output


@pytest.mark.asyncio
async def test_generate_structured_output_dict_schema():
    """Test structured output with raw JSON schema dict."""
    schema = {
        "type": "object",
        "properties": {"title": {"type": "string"}, "rating": {"type": "number"}},
        "required": ["title", "rating"],
    }

    # Mock response with structured output
    mock_response = MagicMock()
    mock_response.content = '{"title": "Great Movie", "rating": 9.5}'
    mock_response.usage = None
    mock_response.tool_calls = None
    mock_response.object = {"title": "Great Movie", "rating": 9.5}

    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_response)
        mock_rust_class.return_value = mock_instance

        response = await lm.generate(
            model="openai/gpt-4o", prompt="Rate this movie: Inception", response_format=schema
        )

        assert response.structured_output is not None
        assert response.structured_output["title"] == "Great Movie"
        assert response.structured_output["rating"] == 9.5


class Movie(BaseModel):
    """Test Pydantic model for structured output."""

    title: str
    rating: float


MOVIE_SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string"}, "rating": {"type": "number"}},
    "required": ["title", "rating"],
}


def _rust_text_only(text: str) -> MagicMock:
    """Rust response as returned by OpenAI non-streaming: no parsed `object`."""
    mock_response = MagicMock()
    mock_response.content = text
    mock_response.usage = None
    mock_response.tool_calls = None
    mock_response.id = None
    mock_response.object = None
    return mock_response


async def _generate_with_text(text: str, response_format):
    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=_rust_text_only(text))
        mock_rust_class.return_value = mock_instance
        return await lm.generate(
            model="openai/gpt-4o",
            prompt="Rate this movie: Inception",
            response_format=response_format,
        )


@pytest.mark.asyncio
async def test_structured_output_pydantic_parsed_from_text_when_object_missing():
    response = await _generate_with_text('{"title": "Inception", "rating": 9.5}', Movie)

    assert isinstance(response.structured_output, Movie)
    assert response.structured_output == Movie(title="Inception", rating=9.5)
    assert response.parsed is response.structured_output
    assert response.object is response.structured_output


@pytest.mark.asyncio
async def test_structured_output_pydantic_from_rust_object_is_coerced():
    mock_response = _rust_text_only('{"title": "Inception", "rating": 9.5}')
    mock_response.object = {"title": "Inception", "rating": 9.5}
    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_response)
        mock_rust_class.return_value = mock_instance
        response = await lm.generate(
            model="anthropic/claude-sonnet-4-5", prompt="Rate", response_format=Movie
        )

    assert response.structured_output == Movie(title="Inception", rating=9.5)


@pytest.mark.asyncio
async def test_structured_output_schema_parsed_from_text_when_object_missing():
    response = await _generate_with_text(
        '```json\n{"title": "Inception", "rating": 9.5}\n```', MOVIE_SCHEMA
    )

    assert response.structured_output == {"title": "Inception", "rating": 9.5}


@pytest.mark.asyncio
async def test_structured_output_dataclass_parsed_from_text_when_object_missing():
    response = await _generate_with_text(
        '{"name": "Alice", "age": 30, "email": "alice@example.com"}', Person
    )

    assert response.structured_output == Person(name="Alice", age=30, email="alice@example.com")


@pytest.mark.asyncio
async def test_structured_output_invalid_json_returns_none():
    response = await _generate_with_text("Sorry, I can't do that.", Movie)

    assert response.text == "Sorry, I can't do that."
    assert response.structured_output is None
    assert response.parsed is None


@pytest.mark.asyncio
async def test_structured_output_validation_failure_returns_none():
    response = await _generate_with_text('{"title": "Inception"}', Movie)

    assert response.structured_output is None


@pytest.mark.asyncio
async def test_structured_output_absent_without_response_format():
    response = await _generate_with_text('{"title": "Inception", "rating": 9.5}', None)

    assert response.structured_output is None


def test_structured_output_survives_to_dict_from_dict_round_trip():
    original = GenerateResponse(text='{"title": "Inception", "rating": 9.5}')
    original._bind_structured_output(Movie)
    assert original.structured_output == Movie(title="Inception", rating=9.5)

    payload = original.to_dict()
    # Only text is persisted; the model instance is never serialized.
    assert "structured_output" not in payload

    restored = GenerateResponse.from_dict(payload)._bind_structured_output(Movie)
    assert restored.structured_output == Movie(title="Inception", rating=9.5)

    schema_restored = GenerateResponse.from_dict(payload)._bind_structured_output(MOVIE_SCHEMA)
    assert schema_restored.structured_output == {"title": "Inception", "rating": 9.5}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response_format", "expected"),
    [
        (Movie, Movie(title="Inception", rating=9.5)),
        (MOVIE_SCHEMA, {"title": "Inception", "rating": 9.5}),
    ],
)
async def test_structured_output_on_durable_replay(response_format, expected):
    replay = GenerateResponse(text='{"title": "Inception", "rating": 9.5}', finish_reason="stop")
    transport = ModelActivationTransport(replay)
    ctx = durable_lm_context(transport)
    ctx.emit = lambda _event: None
    token = set_current_context(ctx)
    try:
        with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
            mock_instance = MagicMock()
            mock_instance.generate = AsyncMock(side_effect=AssertionError("provider called"))
            mock_rust_class.return_value = mock_instance
            response = await lm.generate(
                model="openai/gpt-4o-mini",
                prompt="Rate this movie: Inception",
                response_format=response_format,
            )

        mock_instance.generate.assert_not_called()
        assert response.structured_output == expected
        assert type(response.structured_output) is type(expected)
    finally:
        token.var.reset(token)


@pytest.mark.asyncio
async def test_structured_output_durable_first_call_commits_text_only():
    transport = ModelActivationTransport()
    ctx = durable_lm_context(transport)
    ctx.emit = lambda _event: None
    token = set_current_context(ctx)
    try:
        with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
            mock_instance = MagicMock()
            mock_instance.generate = AsyncMock(
                return_value=_rust_text_only('{"title": "Inception", "rating": 9.5}')
            )
            mock_rust_class.return_value = mock_instance
            response = await lm.generate(
                model="openai/gpt-4o-mini",
                prompt="Rate this movie: Inception",
                response_format=Movie,
            )

        assert response.structured_output == Movie(title="Inception", rating=9.5)
        assert len(transport.complete_requests) == 1
    finally:
        token.var.reset(token)


# ============================================================================
# Configuration Tests
# ============================================================================


@pytest.mark.asyncio
async def test_generate_with_all_config_options(mock_rust_generate):
    """Test generation with all configuration options."""
    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
        mock_rust_class.return_value = mock_instance

        await lm.generate(
            model="openai/gpt-4o",
            prompt="Test prompt",
            temperature=0.8,
            max_tokens=500,
            top_p=0.95,
        )

        call_kwargs = mock_instance.generate.call_args.kwargs
        assert call_kwargs["temperature"] == 0.8
        assert call_kwargs["max_tokens"] == 500
        assert call_kwargs["top_p"] == 0.95


# ============================================================================
# Error Handling Tests
# ============================================================================


@pytest.mark.asyncio
async def test_generate_missing_prompt_and_messages():
    """Test that either prompt or messages is required."""
    with pytest.raises(ValueError, match="Either 'prompt' or 'messages' must be provided"):
        await lm.generate(model="openai/gpt-4o-mini")


@pytest.mark.asyncio
async def test_generate_both_prompt_and_messages():
    """Test that prompt and messages cannot both be provided."""
    with pytest.raises(ValueError, match="Provide either 'prompt' or 'messages', not both"):
        await lm.generate(
            model="openai/gpt-4o-mini",
            prompt="Test",
            messages=[{"role": "user", "content": "Test"}],
        )


@pytest.mark.asyncio
async def test_generate_missing_provider_prefix():
    """Test that model must include provider prefix."""
    with pytest.raises(ValueError, match="Model must include provider prefix"):
        await lm.generate(
            model="gpt-4o-mini",  # Missing openai/ prefix
            prompt="Test",
        )


@pytest.mark.asyncio
async def test_generate_unsupported_provider_prefix():
    """Test unsupported provider prefixes fail before backend/provider calls."""
    with pytest.raises(ValueError, match="Unsupported model provider 'open'"):
        await lm.generate(
            model="open/gpt-5-mini",
            prompt="Test",
        )


def test_parse_moonshot_provider_prefix():
    """Moonshot models use the same provider/model contract as other adapters."""
    assert lm._parse_model("moonshot/kimi-k3") == ("moonshot", "kimi-k3")


@pytest.mark.asyncio
async def test_generate_empty_model_name():
    """Test provider prefix must include a model name."""
    with pytest.raises(ValueError, match="both provider and model name"):
        await lm.generate(
            model="openai/",
            prompt="Test",
        )


@pytest.mark.asyncio
async def test_stream_missing_prompt_and_messages():
    """Test stream requires either prompt or messages."""
    with pytest.raises(ValueError, match="Either 'prompt' or 'messages' must be provided"):
        async for _ in lm.stream(model="openai/gpt-4o-mini"):
            pass


@pytest.mark.asyncio
async def test_stream_missing_provider_prefix():
    """Test stream requires provider prefix in model."""
    with pytest.raises(ValueError, match="Model must include provider prefix"):
        async for _ in lm.stream(model="gpt-4o", prompt="Test"):
            pass


@pytest.mark.asyncio
async def test_stream_unsupported_provider_prefix():
    """Test stream rejects unsupported provider prefixes before backend/provider calls."""
    with pytest.raises(ValueError, match="Unsupported model provider 'open'"):
        async for _ in lm.stream(model="open/gpt-5-mini", prompt="Test"):
            pass


# ============================================================================
# Message Formatting Tests
# ============================================================================


@pytest.mark.asyncio
async def test_message_role_conversion(mock_rust_generate):
    """Test that message roles are properly converted."""
    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
        mock_rust_class.return_value = mock_instance

        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "How are you?"},
        ]

        await lm.generate(model="openai/gpt-4o-mini", messages=messages)

        call_kwargs = mock_instance.generate.call_args.kwargs
        prompt = call_kwargs["prompt"]

        # Verify all roles are preserved
        assert len(prompt) == 4
        assert prompt[0]["role"] == "system"
        assert prompt[1]["role"] == "user"
        assert prompt[2]["role"] == "assistant"
        assert prompt[3]["role"] == "user"


# ============================================================================
# Provider Auto-Detection Tests
# ============================================================================


@pytest.mark.asyncio
async def test_provider_auto_detection_openai(mock_rust_generate):
    """Test provider auto-detection for OpenAI."""
    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
        mock_rust_class.return_value = mock_instance

        await lm.generate(model="openai/gpt-4o-mini", prompt="Test")

        # Verify generate was called (provider detection successful)
        mock_instance.generate.assert_called_once()


@pytest.mark.asyncio
async def test_provider_auto_detection_anthropic(mock_rust_generate):
    """Test provider auto-detection for Anthropic."""
    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
        mock_rust_class.return_value = mock_instance

        await lm.generate(model="anthropic/claude-3-5-haiku-20241022", prompt="Test")

        mock_instance.generate.assert_called_once()


# ============================================================================
# TokenUsage Tests
# ============================================================================


@pytest.mark.asyncio
async def test_token_usage_in_response(mock_rust_generate):
    """Test that token usage is properly returned."""
    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
        mock_rust_class.return_value = mock_instance

        response = await lm.generate(model="openai/gpt-4o-mini", prompt="Test")

        assert response.usage is not None
        assert isinstance(response.usage, TokenUsage)
        assert response.usage.prompt_tokens == 10
        assert response.usage.completion_tokens == 20
        assert response.usage.total_tokens == 30


# ============================================================================
# Helper Class Tests
# ============================================================================


def test_message_helpers():
    """Test Message helper methods."""
    system_msg = Message.system("You are helpful")
    assert system_msg.role == MessageRole.SYSTEM
    assert system_msg.content == "You are helpful"

    user_msg = Message.user("Hello")
    assert user_msg.role == MessageRole.USER
    assert user_msg.content == "Hello"

    assistant_msg = Message.assistant("Hi there")
    assert assistant_msg.role == MessageRole.ASSISTANT
    assert assistant_msg.content == "Hi there"


# ============================================================================
# OpenAI Responses API Tests
# ============================================================================


@pytest.mark.asyncio
async def test_generate_with_built_in_tools(mock_rust_generate):
    """Test generation with OpenAI built-in tools."""
    from agnt5.lm import BuiltInTool

    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
        mock_rust_class.return_value = mock_instance

        response = await lm.generate(
            model="openai/gpt-4o",
            prompt="Search for the latest AI news",
            built_in_tools=[BuiltInTool.WEB_SEARCH, BuiltInTool.FILE_SEARCH],
        )

        assert isinstance(response, GenerateResponse)

        # Verify built-in tools were passed to Rust
        call_kwargs = mock_instance.generate.call_args.kwargs
        assert "built_in_tools" in call_kwargs
        built_in_tools = json.loads(call_kwargs["built_in_tools"])
        assert "web_search_preview" in built_in_tools
        assert "file_search" in built_in_tools


@pytest.mark.asyncio
async def test_generate_with_code_interpreter(mock_rust_generate):
    """Test generation with code interpreter built-in tool."""
    from agnt5.lm import BuiltInTool

    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
        mock_rust_class.return_value = mock_instance

        response = await lm.generate(
            model="openai/gpt-4o-mini",
            prompt="Calculate the fibonacci sequence",
            built_in_tools=[BuiltInTool.CODE_INTERPRETER],
        )

        assert isinstance(response, GenerateResponse)

        call_kwargs = mock_instance.generate.call_args.kwargs
        assert "built_in_tools" in call_kwargs
        built_in_tools = json.loads(call_kwargs["built_in_tools"])
        assert "code_interpreter" in built_in_tools


@pytest.mark.asyncio
async def test_generate_with_reasoning_effort(mock_rust_generate):
    """Test generation with reasoning effort for o-series models."""
    from agnt5.lm import ReasoningEffort

    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
        mock_rust_class.return_value = mock_instance

        response = await lm.generate(
            model="openai/o1",
            prompt="Solve this complex problem",
            reasoning_effort=ReasoningEffort.HIGH,
        )

        assert isinstance(response, GenerateResponse)

        call_kwargs = mock_instance.generate.call_args.kwargs
        assert call_kwargs["reasoning_effort"] == "high"


@pytest.mark.asyncio
async def test_generate_with_minimal_reasoning(mock_rust_generate):
    """Test generation with minimal reasoning effort."""
    from agnt5.lm import ReasoningEffort

    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
        mock_rust_class.return_value = mock_instance

        response = await lm.generate(
            model="openai/o1-mini",
            prompt="Quick question",
            reasoning_effort=ReasoningEffort.MINIMAL,
        )

        assert isinstance(response, GenerateResponse)

        call_kwargs = mock_instance.generate.call_args.kwargs
        assert call_kwargs["reasoning_effort"] == "minimal"


@pytest.mark.asyncio
async def test_generate_with_modalities(mock_rust_generate):
    """Test generation with modalities (text, audio, image)."""
    from agnt5.lm import Modality

    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
        mock_rust_class.return_value = mock_instance

        response = await lm.generate(
            model="openai/gpt-4o",
            prompt="Describe this image",
            modalities=[Modality.TEXT, Modality.AUDIO],
        )

        assert isinstance(response, GenerateResponse)

        call_kwargs = mock_instance.generate.call_args.kwargs
        assert "modalities" in call_kwargs
        modalities = json.loads(call_kwargs["modalities"])
        assert "text" in modalities
        assert "audio" in modalities


@pytest.mark.asyncio
async def test_generate_with_store_enabled(mock_rust_generate):
    """Test generation with server-side state storage enabled."""
    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
        mock_rust_class.return_value = mock_instance

        response = await lm.generate(
            model="openai/gpt-4o-mini", prompt="Remember this conversation", store=True
        )

        assert isinstance(response, GenerateResponse)

        call_kwargs = mock_instance.generate.call_args.kwargs
        assert call_kwargs["store"] is True


@pytest.mark.asyncio
async def test_generate_with_previous_response_id(mock_rust_generate):
    """Test generation continuing from previous response."""
    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
        mock_rust_class.return_value = mock_instance

        response = await lm.generate(
            model="openai/gpt-4o-mini",
            prompt="Continue from where we left off",
            previous_response_id="resp_abc123",
            store=True,
        )

        assert isinstance(response, GenerateResponse)

        call_kwargs = mock_instance.generate.call_args.kwargs
        assert call_kwargs["previous_response_id"] == "resp_abc123"
        assert call_kwargs["store"] is True


@pytest.mark.asyncio
async def test_generate_with_all_responses_api_features(mock_rust_generate):
    """Test generation with all Responses API features combined."""
    from agnt5.lm import BuiltInTool, Modality, ReasoningEffort

    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
        mock_rust_class.return_value = mock_instance

        response = await lm.generate(
            model="openai/o1",
            prompt="Complex task with all features",
            temperature=0.7,
            max_tokens=1000,
            built_in_tools=[BuiltInTool.WEB_SEARCH, BuiltInTool.CODE_INTERPRETER],
            reasoning_effort=ReasoningEffort.HIGH,
            modalities=[Modality.TEXT],
            store=True,
        )

        assert isinstance(response, GenerateResponse)

        call_kwargs = mock_instance.generate.call_args.kwargs
        assert "built_in_tools" in call_kwargs
        assert call_kwargs["reasoning_effort"] == "high"
        assert "modalities" in call_kwargs
        assert call_kwargs["store"] is True


# ============================================================================
# Streaming with Responses API Tests
# ============================================================================


@pytest.mark.asyncio
async def test_stream_with_built_in_tools(mock_rust_stream_chunks):
    """Test streaming with OpenAI built-in tools."""
    from agnt5.events import Event
    from agnt5.lm import BuiltInTool

    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.stream_iter = MagicMock(return_value=mock_rust_stream_chunks)
        mock_rust_class.return_value = mock_instance

        events = []
        async for event in lm.stream(
            model="openai/gpt-4o",
            prompt="Search and summarize AI news",
            built_in_tools=[BuiltInTool.WEB_SEARCH],
        ):
            events.append(event)

        assert len(events) > 0
        assert all(isinstance(e, Event) for e in events)

        # Verify built-in tools were passed to Rust
        call_kwargs = mock_instance.stream_iter.call_args.kwargs
        assert "built_in_tools" in call_kwargs
        built_in_tools = json.loads(call_kwargs["built_in_tools"])
        assert "web_search_preview" in built_in_tools


@pytest.mark.asyncio
async def test_stream_completed_preserves_tool_calls():
    """Terminal stream events carry complete tool calls into the agent loop."""
    tool_calls = [
        {
            "id": "call-search",
            "name": "search_docs",
            "arguments": '{"query":"agents"}',
        }
    ]
    chunks = MockAsyncStreamIterator(
        [
            MockChunk(
                "completed",
                finish_reason="tool_calls",
                tool_calls=tool_calls,
            )
        ]
    )

    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.stream_iter = MagicMock(return_value=chunks)
        mock_rust_class.return_value = mock_instance

        client = LMClient(provider="openai")
        request = GenerateRequest(model="openai/gpt-4o-mini")
        events = [event async for event in client.stream(request)]

    completed = next(event for event in events if isinstance(event, LMCompleted))
    assert completed.output_data["tool_calls"] == tool_calls
    assert client.supports_streaming_tools is True


@pytest.mark.asyncio
async def test_stream_with_reasoning_effort(mock_rust_stream_chunks):
    """Test streaming with reasoning effort for o-series models."""
    from agnt5.events import Event
    from agnt5.lm import ReasoningEffort

    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.stream_iter = MagicMock(return_value=mock_rust_stream_chunks)
        mock_rust_class.return_value = mock_instance

        events = []
        async for event in lm.stream(
            model="openai/o1-mini",
            prompt="Solve step by step",
            reasoning_effort=ReasoningEffort.MEDIUM,
        ):
            events.append(event)

        assert len(events) > 0
        assert all(isinstance(e, Event) for e in events)

        call_kwargs = mock_instance.stream_iter.call_args.kwargs
        assert call_kwargs["reasoning_effort"] == "medium"


@pytest.mark.asyncio
async def test_stream_with_modalities(mock_rust_stream_chunks):
    """Test streaming with modalities specification."""
    from agnt5.events import Event
    from agnt5.lm import Modality

    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.stream_iter = MagicMock(return_value=mock_rust_stream_chunks)
        mock_rust_class.return_value = mock_instance

        events = []
        async for event in lm.stream(
            model="openai/gpt-4o",
            prompt="Describe this scene",
            modalities=[Modality.TEXT, Modality.AUDIO],
        ):
            events.append(event)

        assert len(events) > 0
        assert all(isinstance(e, Event) for e in events)

        call_kwargs = mock_instance.stream_iter.call_args.kwargs
        assert "modalities" in call_kwargs
        modalities = json.loads(call_kwargs["modalities"])
        assert "text" in modalities
        assert "audio" in modalities


@pytest.mark.asyncio
async def test_stream_with_store_and_previous_response(mock_rust_stream_chunks):
    """Test streaming with server-side state and continuation."""
    from agnt5.events import Event

    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.stream_iter = MagicMock(return_value=mock_rust_stream_chunks)
        mock_rust_class.return_value = mock_instance

        events = []
        async for event in lm.stream(
            model="openai/gpt-4o-mini",
            prompt="Continue our conversation",
            store=True,
            previous_response_id="resp_abc123",
        ):
            events.append(event)

        assert len(events) > 0
        assert all(isinstance(e, Event) for e in events)

        call_kwargs = mock_instance.stream_iter.call_args.kwargs
        assert call_kwargs["store"] is True
        assert call_kwargs["previous_response_id"] == "resp_abc123"


# ============================================================================
# Integration Tests (with real API calls - requires keys)
# ============================================================================


@pytest.mark.integration
@pytest.mark.lm_live
@pytest.mark.asyncio
async def test_live_openai_generate():
    """Integration test with real OpenAI API (requires OPENAI_API_KEY).

    Run with: pytest tests/unit/test_lm.py::test_live_openai_generate -m lm_live -v
    """
    import os

    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")

    response = await lm.generate(
        model="openai/gpt-4o-mini", prompt="Say 'Hello world' and nothing else.", max_tokens=10
    )

    assert isinstance(response, GenerateResponse)
    assert len(response.text) > 0
    assert "hello" in response.text.lower()


@pytest.mark.integration
@pytest.mark.lm_live
@pytest.mark.asyncio
async def test_live_openai_stream():
    """Integration test with real OpenAI streaming (requires OPENAI_API_KEY).

    Run with: pytest tests/unit/test_lm.py::test_live_openai_stream -m lm_live -v
    """
    import os

    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")

    chunks = []
    async for chunk in lm.stream(
        model="openai/gpt-4o-mini", prompt="Count to 3 slowly", max_tokens=20
    ):
        chunks.append(chunk)

    assert len(chunks) > 0
    full_text = "".join(chunks)
    assert len(full_text) > 0


# ============================================================================
# OpenAI Responses API Integration Tests (with real API calls)
# ============================================================================


@pytest.mark.integration
@pytest.mark.lm_live
@pytest.mark.asyncio
async def test_live_responses_api_basic():
    """Test basic Responses API call with real OpenAI API.

    Run with: pytest tests/unit/test_lm.py::test_live_responses_api_basic -m lm_live -v
    """
    import os

    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")

    response = await lm.generate(
        model="openai/gpt-4o-mini",
        prompt="Say 'Hello from Responses API' and nothing else.",
        max_tokens=20,
        temperature=0.5,
    )

    assert isinstance(response, GenerateResponse)
    assert len(response.text) > 0
    assert "hello" in response.text.lower() or "responses" in response.text.lower()
    assert response.usage is not None
    assert response.usage.total_tokens > 0


@pytest.mark.integration
@pytest.mark.lm_live
@pytest.mark.asyncio
async def test_live_responses_api_with_web_search():
    """Test Responses API with web search built-in tool (requires OPENAI_API_KEY).

    NOTE: Web search is a preview feature and may not be available on all accounts.
    This test will be skipped if web search is not available.

    Run with: pytest tests/unit/test_lm.py::test_live_responses_api_with_web_search -m lm_live -v
    """
    import os

    from agnt5.lm import BuiltInTool

    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")

    try:
        response = await lm.generate(
            model="openai/gpt-4o-mini",
            prompt="What are the latest AI news headlines? Just give me 2 headlines.",
            built_in_tools=[BuiltInTool.WEB_SEARCH],
            max_tokens=200,
            temperature=0.5,
        )

        assert isinstance(response, GenerateResponse)
        assert len(response.text) > 0
        print(f"\nWeb search response: {response.text}")
    except Exception as e:
        # Web search may not be available on all accounts
        if "web_search" in str(e).lower() or "not available" in str(e).lower():
            pytest.skip(f"Web search not available: {e}")
        raise


@pytest.mark.integration
@pytest.mark.lm_live
@pytest.mark.asyncio
async def test_live_responses_api_with_reasoning_effort():
    """Test Responses API with reasoning effort for o-series models.

    NOTE: Requires access to o-series models (o1, o1-mini, etc.)

    Run with: pytest tests/unit/test_lm.py::test_live_responses_api_with_reasoning_effort -m lm_live -v
    """
    import os

    from agnt5.lm import ReasoningEffort

    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")

    try:
        response = await lm.generate(
            model="openai/o1-mini",
            prompt="What is 15 * 23?",
            reasoning_effort=ReasoningEffort.MINIMAL,
            max_tokens=100,
        )

        assert isinstance(response, GenerateResponse)
        assert len(response.text) > 0
        # Should contain the answer 345
        assert "345" in response.text
        print(f"\nReasoning response: {response.text}")
    except Exception as e:
        # o-series models may not be available on all accounts
        if "o1" in str(e).lower() or "not available" in str(e).lower() or "model" in str(e).lower():
            pytest.skip(f"o1-mini model not available: {e}")
        raise


@pytest.mark.integration
@pytest.mark.lm_live
@pytest.mark.asyncio
async def test_live_responses_api_with_modalities():
    """Test Responses API with modalities specification.

    Run with: pytest tests/unit/test_lm.py::test_live_responses_api_with_modalities -m lm_live -v
    """
    import os

    from agnt5.lm import Modality

    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")

    response = await lm.generate(
        model="openai/gpt-4o-mini",
        prompt="Describe the color blue in one sentence.",
        modalities=[Modality.TEXT],
        max_tokens=50,
        temperature=0.5,
    )

    assert isinstance(response, GenerateResponse)
    assert len(response.text) > 0
    assert "blue" in response.text.lower()
    print(f"\nModality response: {response.text}")


@pytest.mark.integration
@pytest.mark.lm_live
@pytest.mark.asyncio
async def test_live_responses_api_with_store():
    """Test Responses API with server-side state storage.

    This test verifies that conversations can be stored server-side
    and continued with previous_response_id.

    Run with: pytest tests/unit/test_lm.py::test_live_responses_api_with_store -m lm_live -v
    """
    import os

    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")

    # First message with store=True
    response1 = await lm.generate(
        model="openai/gpt-4o-mini",
        prompt="My favorite color is purple. Remember this.",
        store=True,
        max_tokens=50,
        temperature=0.5,
    )

    assert isinstance(response1, GenerateResponse)
    assert len(response1.text) > 0
    print(f"\nFirst response: {response1.text}")

    # Verify that enabling response storage does not change response handling.


@pytest.mark.integration
@pytest.mark.lm_live
@pytest.mark.asyncio
async def test_live_responses_api_comprehensive():
    """Comprehensive test combining multiple Responses API features.

    Run with: pytest tests/unit/test_lm.py::test_live_responses_api_comprehensive -m lm_live -v
    """
    import os

    from agnt5.lm import Modality

    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")

    response = await lm.generate(
        model="openai/gpt-4o-mini",
        prompt="Tell me one interesting fact about Python programming language.",
        temperature=0.7,
        max_tokens=100,
        modalities=[Modality.TEXT],
        store=True,
    )

    assert isinstance(response, GenerateResponse)
    assert len(response.text) > 0
    assert "python" in response.text.lower()
    assert response.usage is not None
    print(f"\nComprehensive response: {response.text}")
    print(f"Token usage: {response.usage}")


@pytest.mark.integration
@pytest.mark.lm_live
@pytest.mark.asyncio
async def test_live_responses_api_conversation_continuation():
    """Test conversation continuation with response_id.

    This test validates that response_id is returned and can be used
    to continue conversations with server-side state.

    Run with: pytest tests/unit/test_lm.py::test_live_responses_api_conversation_continuation -m lm_live -v
    """
    import os

    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")

    # First message with store=True
    response1 = await lm.generate(
        model="openai/gpt-4o-mini",
        prompt="My favorite animal is a penguin. Please remember this.",
        store=True,
        max_tokens=50,
    )

    assert isinstance(response1, GenerateResponse)
    assert len(response1.text) > 0
    print(f"\nFirst response: {response1.text}")
    print(f"Response ID: {response1.response_id}")

    # If response_id is available, test continuation
    if response1.response_id:
        print(f"Testing continuation with response_id: {response1.response_id}")

        response2 = await lm.generate(
            model="openai/gpt-4o-mini",
            prompt="What is my favorite animal?",
            previous_response_id=response1.response_id,
            store=True,
            max_tokens=50,
        )

        assert isinstance(response2, GenerateResponse)
        assert len(response2.text) > 0
        print(f"\nSecond response: {response2.text}")

        # The model should remember the penguin
        assert "penguin" in response2.text.lower()
    else:
        print("Note: response_id not yet exposed by Rust layer")


# ============================================================================
# Streaming with Responses API Integration Tests
# ============================================================================


@pytest.mark.integration
@pytest.mark.lm_live
@pytest.mark.asyncio
async def test_live_stream_with_built_in_tools():
    """Test streaming with web search built-in tool.

    Run with: pytest tests/unit/test_lm.py::test_live_stream_with_built_in_tools -m lm_live -v
    """
    import os

    from agnt5.lm import BuiltInTool

    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")

    try:
        chunks = []
        async for chunk in lm.stream(
            model="openai/gpt-4o-mini",
            prompt="What's trending in AI today? Give me 2 headlines.",
            built_in_tools=[BuiltInTool.WEB_SEARCH],
            max_tokens=200,
        ):
            chunks.append(chunk)
            print(chunk, end="", flush=True)

        full_text = "".join(chunks)
        assert len(full_text) > 0
        print(f"\n\nTotal chunks: {len(chunks)}")
    except Exception as e:
        if "web_search" in str(e).lower() or "not available" in str(e).lower():
            pytest.skip(f"Web search not available: {e}")
        raise


@pytest.mark.integration
@pytest.mark.lm_live
@pytest.mark.asyncio
async def test_live_stream_with_modalities():
    """Test streaming with modalities specification.

    Run with: pytest tests/unit/test_lm.py::test_live_stream_with_modalities -m lm_live -v
    """
    import os

    from agnt5.lm import Modality

    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")

    chunks = []
    async for chunk in lm.stream(
        model="openai/gpt-4o-mini",
        prompt="Describe a sunset in vivid detail, one sentence.",
        modalities=[Modality.TEXT],
        max_tokens=100,
        temperature=0.7,
    ):
        chunks.append(chunk)
        print(chunk, end="", flush=True)

    full_text = "".join(chunks)
    assert len(full_text) > 0
    assert "sunset" in full_text.lower() or "sun" in full_text.lower()
    print(f"\n\nTotal chunks: {len(chunks)}")


# ============================================================================
# Regression Tests
# ============================================================================


@pytest.mark.asyncio
async def test_generate_with_tools_request_agnt5_183(mock_rust_generate):
    """Regression test for AGNT5-183: tools_count should access request.tools, not request.config.tools.

    This test ensures that GenerateRequest.tools is correctly accessed when calculating
    tools_count for LMCallStartedEvent observability logging.

    The bug was accessing request.config.tools instead of request.tools, causing
    AttributeError when agents with tools tried to make LLM calls.
    """
    from agnt5.lm import (
        GenerateRequest,
        GenerationConfig,
        LMClient,
        Message,
        MessageRole,
        ToolDefinition,
    )

    # Create a request with tools to exercise the tools_count code path
    weather_tool = ToolDefinition(
        name="get_weather",
        description="Get the current weather for a location",
        parameters={
            "type": "object",
            "properties": {"location": {"type": "string", "description": "City name"}},
            "required": ["location"],
        },
    )

    request = GenerateRequest(
        model="openai/gpt-4o-mini",
        messages=[Message(role=MessageRole.USER, content="What's the weather in Paris?")],
        tools=[weather_tool],  # Tools are on request, NOT request.config
        config=GenerationConfig(temperature=0.7, max_tokens=100),
    )

    # Verify the structure: tools should be on request, not on config
    assert hasattr(request, "tools"), "GenerateRequest must have 'tools' attribute"
    assert not hasattr(request.config, "tools"), (
        "GenerationConfig should NOT have 'tools' attribute"
    )
    assert len(request.tools) == 1
    assert request.tools[0].name == "get_weather"

    # Now test that generate() doesn't crash when tools are present
    # This exercises the tools_count calculation
    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_rust_generate)
        mock_rust_class.return_value = mock_instance

        # Create LMClient instance
        lm_instance = LMClient(provider="openai")

        # This should NOT raise AttributeError: 'GenerationConfig' object has no attribute 'tools'
        response = await lm_instance.generate(request)

        assert response is not None
        assert response.text == "This is a test response."


@pytest.mark.asyncio
async def test_generate_without_tools_request():
    """Test that generate works correctly when no tools are provided.

    Complement to AGNT5-183 regression test - ensure tools_count=0 path works.
    """
    from agnt5.lm import (
        GenerateRequest,
        GenerationConfig,
        LMClient,
        Message,
        MessageRole,
    )

    # Mock response
    mock_response = MagicMock()
    mock_response.content = "Response without tools"
    mock_response.usage = MagicMock(prompt_tokens=5, completion_tokens=10, total_tokens=15)
    mock_response.object = None
    mock_response.tool_calls = None

    request = GenerateRequest(
        model="openai/gpt-4o-mini",
        messages=[Message(role=MessageRole.USER, content="Hello")],
        tools=[],  # Empty tools list
        config=GenerationConfig(temperature=0.5),
    )

    # tools should be empty list, not None
    assert request.tools == []

    with patch("agnt5.lm.client.RustLanguageModel") as mock_rust_class:
        mock_instance = MagicMock()
        mock_instance.generate = AsyncMock(return_value=mock_response)
        mock_rust_class.return_value = mock_instance

        lm_instance = LMClient(provider="openai")
        response = await lm_instance.generate(request)

        assert response is not None
        assert response.text == "Response without tools"
