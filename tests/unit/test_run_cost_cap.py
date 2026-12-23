"""A run's cost cap: what a model call reports, and what it gets back.

Every durable model call tells the runtime the most it can cost: its
provider and model, the output-token limit it sends, and the UTF-8 size of
what it sends. On a run with a cost cap the runtime reserves that before the
call runs. When the call fits, its EXECUTE answer carries a spend receipt
whose output limit is what the provider is sent. When it doesn't, the call is
refused and raises ``RunCostCapError``, the same way on every retry. A call
to a model the runtime can't price is refused on a capped run too, and raises
``UnpricedModelError``. A call that fails after the provider reported its
usage sends that usage with the failure, so the run's spend counts it.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import agnt5
from agnt5 import Agent, RunCostCapError, UnpricedModelError
from agnt5.activation import (
    ActivationClient,
    ActivationCompletionReceipt,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationFailureReceipt,
    ActivationKind,
    ActivationRecoveryPolicy,
    ActivationSpendReceipt,
    ActivationUsage,
    BeginActivationRequest,
    ModelCallBounds,
    NativeActivationTransport,
    activation_id,
)
from agnt5.agent import AgentRegistry
from agnt5.context import Context, set_current_context
from agnt5.exceptions import ActivationError, ActivationErrorCode
from agnt5.lm import (
    FilePart,
    GenerateRequest,
    GenerationConfig,
    LMClient,
    Message,
    MessageRole,
    TextPart,
    TokenUsage,
    ToolDefinition,
)
from agnt5.lm._bounds import default_max_output_tokens, input_bytes
from agnt5.worker._core import Worker

REFUSAL = {"cap_micros": 1_000_000, "spent_micros": 50_000, "reservation_micros": 960_000}


class SpendTransport:
    """Answers every begin as a runtime with a cost cap would."""

    def __init__(
        self,
        *,
        spend: ActivationSpendReceipt | None = None,
        refusal: tuple[str, bytes] | None = None,
    ) -> None:
        self.spend = spend
        self.refusal = refusal
        self.begin_requests: list[BeginActivationRequest] = []
        self.complete_requests: list[dict] = []
        self.fail_requests: list[dict] = []

    async def begin(self, request: BeginActivationRequest) -> ActivationDecision:
        self.begin_requests.append(request)
        identity = activation_id(
            request.project_id,
            request.run_id,
            request.parent_activation_id,
            request.kind,
            request.stable_key,
        )
        if self.refusal is not None:
            code, data = self.refusal
            return ActivationDecision(
                kind=ActivationDecisionKind.UNKNOWN_OUTCOME,
                activation_id=identity,
                attempt=0,
                accepted_journal_offset=7,
                message=code,
                error_code=code,
                error_data=data,
            )
        return ActivationDecision(
            kind=ActivationDecisionKind.EXECUTE,
            activation_id=identity,
            attempt=1,
            accepted_journal_offset=7,
            fence_token=b"fence",
            spend=self.spend,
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
            status="FAILED",
        )


def durable_context(transport: SpendTransport) -> Context:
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
            "activation_definition_config": '["object",[]]',
            "activation_artifact_sha256": "00" * 32,
        },
    )
    ctx._activation_client = ActivationClient(transport)
    ctx.emit = lambda *_args, **_kwargs: None
    return ctx


def provider_response() -> SimpleNamespace:
    return SimpleNamespace(
        content="answer",
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cached_tokens=0,
            cache_creation_tokens=0,
        ),
        object=None,
        tool_calls=None,
        id="response-1",
        finish_reason="stop",
        citations=None,
    )


async def generate(
    transport: SpendTransport, request: GenerateRequest, *, provider: str
) -> tuple[object, MagicMock]:
    """Make one durable model call; returns the response and the provider mock."""
    ctx = durable_context(transport)
    token = set_current_context(ctx)
    try:
        with patch("agnt5.lm.client.RustLanguageModel") as rust_class:
            rust = MagicMock()
            rust.generate = AsyncMock(return_value=provider_response())
            rust_class.return_value = rust
            client = LMClient(provider=provider)
            try:
                response = await client.generate(request)
            except Exception as error:  # returned so a test can inspect it
                return error, rust
            return response, rust
    finally:
        token.var.reset(token)


# The bounds a model call sends


@pytest.mark.asyncio
async def test_a_model_call_sends_its_bounds_with_the_developers_max_tokens():
    transport = SpendTransport()
    request = GenerateRequest(
        model="anthropic/claude-sonnet-5",
        system_prompt="Be brief.",
        messages=[Message.user("héllo")],
        config=GenerationConfig(max_tokens=2000),
    )

    await generate(transport, request, provider="anthropic")

    begin = transport.begin_requests[0]
    assert begin.kind is ActivationKind.MODEL
    assert begin.model_bounds == ModelCallBounds(
        provider="anthropic",
        model="anthropic/claude-sonnet-5",
        max_output_tokens=2000,
        # "Be brief." is 9 bytes and "héllo" is 6: é is two bytes in UTF-8.
        input_bytes=15,
    )


@pytest.mark.asyncio
async def test_without_max_tokens_the_bound_is_the_limit_sdk_core_sends():
    transport = SpendTransport()
    request = GenerateRequest(
        model="anthropic/claude-opus-5", messages=[Message.user("hello")]
    )

    await generate(transport, request, provider="anthropic")

    bounds = transport.begin_requests[0].model_bounds
    assert bounds.max_output_tokens == default_max_output_tokens(
        "anthropic", "anthropic/claude-opus-5"
    )
    assert bounds.max_output_tokens == 16_384


@pytest.mark.asyncio
async def test_a_provider_that_picks_its_own_limit_sends_zero():
    transport = SpendTransport()
    request = GenerateRequest(model="openai/gpt-5", messages=[Message.user("hello")])

    await generate(transport, request, provider="openai")

    bounds = transport.begin_requests[0].model_bounds
    assert bounds.provider == "openai"
    assert bounds.max_output_tokens == 0


def test_input_bytes_count_the_messages_system_prompt_and_tool_schemas():
    tool = ToolDefinition(
        name="lookup", description="Find it", parameters={"type": "object"}
    )
    tool_schema = json.dumps(
        {"name": "lookup", "description": "Find it", "parameters": {"type": "object"}},
        ensure_ascii=False,
    )
    tool_calls = [{"id": "call-1", "name": "lookup", "arguments": "{}"}]
    request = GenerateRequest(
        model="anthropic/claude-sonnet-5",
        system_prompt="sys",
        messages=[
            Message.user("abc"),
            Message(role=MessageRole.ASSISTANT, content="", tool_calls=tool_calls),
            Message(role=MessageRole.USER, content="ok", tool_call_id="call-1"),
        ],
        tools=[tool],
    )

    expected = (
        len("sys")
        + len("abc")
        + len(json.dumps(tool_calls).encode("utf-8"))
        + len("ok")
        + len("call-1")
        + len(tool_schema.encode("utf-8"))
    )
    assert input_bytes(request) == expected


def test_a_files_bytes_are_not_counted_as_text():
    request = GenerateRequest(
        model="anthropic/claude-sonnet-5",
        messages=[
            Message.user(
                [TextPart("look"), FilePart(data=b"\x89PNG" * 1000, media_type="image/png")]
            )
        ],
    )
    assert input_bytes(request) == len("look")


def test_the_native_transport_sends_bounds_only_on_model_calls():
    calls: list[tuple[tuple, dict]] = []

    class NativeClient:
        async def begin_activation(self, *args, **kwargs):
            calls.append((args, kwargs))
            return SimpleNamespace(
                kind="EXECUTE",
                activation_id="actv1_x",
                attempt=1,
                accepted_journal_offset=3,
                fence_token=b"fence",
                replay_output=None,
                message="",
                spend_max_output_tokens=512,
                spend_reservation_micros=7_680,
                error_code="",
                error_data=None,
            )

    transport = NativeActivationTransport(NativeClient())
    base = dict(
        project_id="p",
        run_id="r",
        parent_activation_id="",
        kind=ActivationKind.MODEL,
        stable_key="model:x:0",
        input_digest=b"\x00" * 32,
        definition_digest=b"\x00" * 32,
        recovery_policy=ActivationRecoveryPolicy.UNKNOWN_OUTCOME,
        worker_session_id="w",
        run_authority=b"r",
        lease_authority=b"l",
    )

    decision = asyncio.run(
        transport.begin(
            BeginActivationRequest(
                **base,
                model_bounds=ModelCallBounds(
                    provider="anthropic",
                    model="anthropic/claude-sonnet-5",
                    max_output_tokens=2000,
                    input_bytes=15,
                ),
            )
        )
    )
    asyncio.run(transport.begin(BeginActivationRequest(**{**base, "kind": ActivationKind.STEP})))

    assert calls[0][1] == {
        "model_bounds": ("anthropic", "anthropic/claude-sonnet-5", 2000, 15)
    }
    assert calls[1][1] == {}, "a step's begin is unchanged"
    assert decision.spend == ActivationSpendReceipt(
        max_output_tokens=512, reservation_micros=7_680
    )


# The receipt's output limit


@pytest.mark.asyncio
async def test_the_receipts_max_tokens_is_what_the_provider_is_sent():
    transport = SpendTransport(
        spend=ActivationSpendReceipt(max_output_tokens=512, reservation_micros=7_680)
    )
    request = GenerateRequest(model="openai/gpt-5", messages=[Message.user("hello")])

    response, rust = await generate(transport, request, provider="openai")

    assert response.text == "answer"
    assert rust.generate.await_args.kwargs["max_tokens"] == 512
    # The call's identity is the request the developer made.
    assert request.config.max_tokens is None
    assert len(transport.complete_requests) == 1


@pytest.mark.asyncio
async def test_without_a_receipt_the_call_goes_as_it_did():
    transport = SpendTransport()
    unset = GenerateRequest(model="openai/gpt-5", messages=[Message.user("hello")])
    _, rust = await generate(transport, unset, provider="openai")
    assert "max_tokens" not in rust.generate.await_args.kwargs

    capped = GenerateRequest(
        model="openai/gpt-5",
        messages=[Message.user("hello")],
        config=GenerationConfig(max_tokens=300),
    )
    _, rust = await generate(SpendTransport(), capped, provider="openai")
    assert rust.generate.await_args.kwargs["max_tokens"] == 300


@pytest.mark.asyncio
async def test_a_streamed_call_sends_its_bounds_and_keeps_to_its_receipt():
    transport = SpendTransport(
        spend=ActivationSpendReceipt(max_output_tokens=256, reservation_micros=3_840)
    )
    usage = MagicMock(prompt_tokens=3, completion_tokens=2, total_tokens=5, cached_tokens=0)
    completed = SimpleNamespace(
        chunk_type="completed",
        text="done",
        block_type=None,
        index=0,
        model="mock",
        finish_reason="stop",
        usage=usage,
        tool_calls=None,
    )

    async def chunks():
        yield completed

    ctx = durable_context(transport)
    token = set_current_context(ctx)
    try:
        with patch("agnt5.lm.client.RustLanguageModel") as rust_class:
            rust = MagicMock()
            rust.stream_iter = MagicMock(return_value=chunks())
            rust_class.return_value = rust
            client = LMClient(provider="anthropic")
            request = GenerateRequest(
                model="anthropic/claude-sonnet-5", messages=[Message.user("hi")]
            )
            events = [event async for event in client.stream(request)]
    finally:
        token.var.reset(token)

    assert events[-1].event_type == "lm.completed"
    bounds = transport.begin_requests[0].model_bounds
    assert bounds.provider == "anthropic"
    assert bounds.input_bytes == 2
    assert bounds.max_output_tokens == 16_384
    assert rust.stream_iter.call_args.kwargs["max_tokens"] == 256


# A refused call


@pytest.mark.asyncio
async def test_a_refused_call_raises_run_cost_cap_error_with_its_numbers():
    transport = SpendTransport(refusal=("run_cost_cap", json.dumps(REFUSAL).encode()))
    request = GenerateRequest(model="openai/gpt-5", messages=[Message.user("hello")])

    error, rust = await generate(transport, request, provider="openai")

    assert isinstance(error, RunCostCapError)
    assert error.cap_micros == 1_000_000
    assert error.spent_micros == 50_000
    assert error.reservation_micros == 960_000
    assert error.code == "run_cost_cap"
    assert error.retryable is False
    assert "$1.00" in str(error)
    assert "$0.05" in str(error)
    assert "$0.96" in str(error)
    rust.generate.assert_not_called()
    assert transport.complete_requests == [] and transport.fail_requests == []


@pytest.mark.asyncio
async def test_a_retry_of_the_step_gets_the_same_error():
    data = json.dumps(REFUSAL).encode()
    request = GenerateRequest(model="openai/gpt-5", messages=[Message.user("hello")])

    first, _ = await generate(
        SpendTransport(refusal=("run_cost_cap", data)), request, provider="openai"
    )
    second, _ = await generate(
        SpendTransport(refusal=("run_cost_cap", data)), request, provider="openai"
    )

    assert type(first) is type(second) is RunCostCapError
    assert str(first) == str(second)
    assert (first.cap_micros, first.spent_micros, first.reservation_micros) == (
        second.cap_micros,
        second.spent_micros,
        second.reservation_micros,
    )


@pytest.mark.asyncio
async def test_another_unknown_outcome_keeps_todays_error():
    transport = SpendTransport(refusal=("lease_lost", b'{"provider":"acme"}'))
    request = GenerateRequest(model="openai/gpt-5", messages=[Message.user("hello")])

    error, _ = await generate(transport, request, provider="openai")

    assert type(error) is ActivationError
    assert error.code is ActivationErrorCode.UNKNOWN_OUTCOME
    assert "lease_lost" in str(error)


# A model the runtime can't price

UNPRICED = {"provider": "acme", "model": "acme/frontier-1"}


@pytest.mark.asyncio
async def test_an_unpriced_model_raises_unpriced_model_error_with_its_names():
    transport = SpendTransport(refusal=("unpriced_model", json.dumps(UNPRICED).encode()))
    request = GenerateRequest(model="acme/frontier-1", messages=[Message.user("hello")])

    error, rust = await generate(transport, request, provider="acme")

    assert isinstance(error, UnpricedModelError)
    assert error.provider == "acme"
    assert error.model == "acme/frontier-1"
    assert error.code == "unpriced_model"
    assert error.retryable is False
    assert "'acme'" in str(error)
    assert "'acme/frontier-1'" in str(error)
    assert "cost cap" in str(error)
    rust.generate.assert_not_called()
    assert transport.complete_requests == [] and transport.fail_requests == []


@pytest.mark.asyncio
async def test_a_streamed_call_to_an_unpriced_model_raises_the_same_error():
    transport = SpendTransport(refusal=("unpriced_model", json.dumps(UNPRICED).encode()))
    ctx = durable_context(transport)
    token = set_current_context(ctx)
    try:
        with patch("agnt5.lm.client.RustLanguageModel") as rust_class:
            rust = MagicMock()
            rust_class.return_value = rust
            client = LMClient(provider="acme")
            request = GenerateRequest(model="acme/frontier-1", messages=[Message.user("hi")])
            with pytest.raises(UnpricedModelError) as raised:
                [event async for event in client.stream(request)]
    finally:
        token.var.reset(token)

    assert (raised.value.provider, raised.value.model) == ("acme", "acme/frontier-1")
    rust.stream_iter.assert_not_called()
    assert transport.fail_requests == []


@pytest.mark.asyncio
async def test_an_unpriced_model_inside_a_step_fails_it_without_a_retry():
    transport = SpendTransport()
    client = ActivationClient(transport)
    request = BeginActivationRequest(
        project_id="p",
        run_id="r",
        parent_activation_id="",
        kind=ActivationKind.STEP,
        stable_key="step:research:0",
        input_digest=b"\x00" * 32,
        definition_digest=b"\x00" * 32,
        recovery_policy=ActivationRecoveryPolicy.IDEMPOTENT_RETRY,
        worker_session_id="w",
        run_authority=b"r",
        lease_authority=b"l",
    )

    async def step():
        raise UnpricedModelError(**UNPRICED)

    with pytest.raises(UnpricedModelError):
        await client.run(
            request,
            step,
            encode_output=lambda value: b"",
            decode_output=lambda value: None,
            latency_ms=lambda: 0,
            failure_retryable=True,
            max_attempts=3,
        )
    assert len(transport.fail_requests) == 1
    assert transport.fail_requests[0]["retryable"] is False


@pytest.mark.asyncio
async def test_a_workflow_function_does_not_retry_an_unpriced_model():
    from agnt5._workflow_function import call_workflow_function
    from agnt5.types import BackoffPolicy, RetryPolicy

    calls = 0

    async def handler(ctx):
        nonlocal calls
        calls += 1
        raise UnpricedModelError(**UNPRICED)

    config = SimpleNamespace(
        retries=RetryPolicy(max_attempts=3),
        backoff=BackoffPolicy(),
        handler=handler,
        needs_context=True,
    )
    with pytest.raises(UnpricedModelError):
        await call_workflow_function(
            SimpleNamespace(_activation_client=None),
            config,
            SimpleNamespace(),
            "research",
            (),
            {},
        )
    assert calls == 1


@pytest.mark.asyncio
async def test_a_refusal_inside_a_step_fails_it_without_a_retry():
    transport = SpendTransport()
    client = ActivationClient(transport)
    request = BeginActivationRequest(
        project_id="p",
        run_id="r",
        parent_activation_id="",
        kind=ActivationKind.STEP,
        stable_key="step:research:0",
        input_digest=b"\x00" * 32,
        definition_digest=b"\x00" * 32,
        recovery_policy=ActivationRecoveryPolicy.IDEMPOTENT_RETRY,
        worker_session_id="w",
        run_authority=b"r",
        lease_authority=b"l",
    )

    async def step():
        raise RunCostCapError(**REFUSAL)

    with pytest.raises(RunCostCapError):
        await client.run(
            request,
            step,
            encode_output=lambda value: b"",
            decode_output=lambda value: None,
            latency_ms=lambda: 0,
            failure_retryable=True,
            max_attempts=3,
        )
    assert len(transport.fail_requests) == 1
    assert transport.fail_requests[0]["retryable"] is False


def test_run_cost_cap_error_is_exported():
    assert "RunCostCapError" in agnt5.__all__
    assert issubclass(RunCostCapError, agnt5.AGNT5Error)


def test_unpriced_model_error_is_exported():
    assert "UnpricedModelError" in agnt5.__all__
    assert issubclass(UnpricedModelError, agnt5.AGNT5Error)



# Usage on a failed model call


class BilledProviderError(Exception):
    """A provider error that carries the usage the provider billed."""

    def __init__(self, message: str, usage: object) -> None:
        super().__init__(message)
        self.usage = usage


async def generate_failing(
    transport: SpendTransport, error: Exception
) -> tuple[Exception | object, MagicMock]:
    """A durable model call whose provider raises ``error``."""
    ctx = durable_context(transport)
    token = set_current_context(ctx)
    try:
        with patch("agnt5.lm.client.RustLanguageModel") as rust_class:
            rust = MagicMock()
            rust.generate = AsyncMock(side_effect=error)
            rust_class.return_value = rust
            client = LMClient(provider="anthropic")
            request = GenerateRequest(
                model="anthropic/claude-sonnet-5", messages=[Message.user("hello")]
            )
            try:
                return await client.generate(request), rust
            except Exception as raised:
                return raised, rust
    finally:
        token.var.reset(token)


@pytest.mark.asyncio
async def test_a_failed_call_sends_the_usage_its_provider_error_carries():
    transport = SpendTransport()
    billed = BilledProviderError(
        "provider failed after billing",
        TokenUsage(prompt_tokens=120, completion_tokens=40, total_tokens=160, cached_tokens=16),
    )

    error, _ = await generate_failing(transport, billed)

    assert error is billed
    assert transport.complete_requests == []
    usage = transport.fail_requests[0]["usage"]
    assert (usage.tokens_in, usage.tokens_out, usage.cached_tokens) == (120, 40, 16)
    assert (usage.provider, usage.model) == ("anthropic", "anthropic/claude-sonnet-5")
    assert usage.latency_ms == transport.fail_requests[0]["latency_ms"]


@pytest.mark.asyncio
async def test_a_failed_call_without_reported_usage_sends_none():
    transport = SpendTransport()

    error, _ = await generate_failing(transport, ValueError("connection reset"))

    assert isinstance(error, ValueError)
    assert transport.fail_requests[0]["usage"] is None


@pytest.mark.asyncio
async def test_usage_of_zero_tokens_is_not_sent():
    transport = SpendTransport()
    error = BilledProviderError("nothing billed", TokenUsage(0, 0, 0))

    await generate_failing(transport, error)

    assert transport.fail_requests[0]["usage"] is None


def stream_chunk(chunk_type: str, **fields) -> SimpleNamespace:
    defaults = dict(
        text="",
        block_type="text",
        index=0,
        model="anthropic/claude-sonnet-5",
        finish_reason=None,
        usage=None,
        tool_calls=None,
    )
    return SimpleNamespace(chunk_type=chunk_type, **{**defaults, **fields})


async def stream_failing(transport: SpendTransport, chunks) -> Exception:
    """A durable streamed model call whose provider stream raises."""
    ctx = durable_context(transport)
    token = set_current_context(ctx)
    try:
        with patch("agnt5.lm.client.RustLanguageModel") as rust_class:
            rust = MagicMock()
            rust.stream_iter = MagicMock(return_value=chunks())
            rust_class.return_value = rust
            client = LMClient(provider="anthropic")
            request = GenerateRequest(
                model="anthropic/claude-sonnet-5", messages=[Message.user("hi")]
            )
            with pytest.raises(Exception) as raised:
                [event async for event in client.stream(request)]
            return raised.value
    finally:
        token.var.reset(token)


@pytest.mark.asyncio
async def test_a_stream_that_breaks_after_its_usage_sends_that_usage():
    transport = SpendTransport()
    usage = MagicMock(prompt_tokens=30, completion_tokens=12, total_tokens=42, cached_tokens=4)

    async def chunks():
        yield stream_chunk("delta", text="partial")
        yield stream_chunk("completed", text="partial", finish_reason="stop", usage=usage)
        raise ConnectionError("stream reset")

    error = await stream_failing(transport, chunks)

    assert isinstance(error, ConnectionError)
    assert transport.complete_requests == []
    failure = transport.fail_requests[0]
    assert failure["error_code"] == "MODEL_STREAM_INTERRUPTED"
    sent = failure["usage"]
    assert (sent.tokens_in, sent.tokens_out, sent.cached_tokens) == (30, 12, 4)
    assert (sent.provider, sent.model) == ("anthropic", "anthropic/claude-sonnet-5")
    assert sent.latency_ms == failure["latency_ms"]


@pytest.mark.asyncio
async def test_a_stream_error_that_carries_usage_sends_it():
    transport = SpendTransport()

    async def chunks():
        yield stream_chunk("delta", text="partial")
        raise BilledProviderError(
            "overloaded", TokenUsage(prompt_tokens=9, completion_tokens=3, total_tokens=12)
        )

    await stream_failing(transport, chunks)

    sent = transport.fail_requests[0]["usage"]
    assert (sent.tokens_in, sent.tokens_out) == (9, 3)


@pytest.mark.asyncio
async def test_a_stream_that_breaks_before_any_usage_sends_none():
    transport = SpendTransport()

    async def chunks():
        yield stream_chunk("delta", text="partial")
        raise ConnectionError("stream reset")

    await stream_failing(transport, chunks)

    assert transport.fail_requests[0]["usage"] is None


def test_the_native_transport_sends_usage_only_on_a_failure_that_has_it():
    calls: list[tuple[tuple, dict]] = []

    class NativeClient:
        async def fail_activation(self, *args, **kwargs):
            calls.append((args, kwargs))
            return SimpleNamespace(
                activation_id="actv1_x",
                attempt=1,
                accepted_journal_offset=4,
                status="FAILED",
                replayed=False,
            )

    transport = NativeActivationTransport(NativeClient())
    base = dict(
        project_id="p",
        run_id="r",
        activation_id="actv1_x",
        attempt=1,
        fence_token=b"fence",
        error_code="MODEL_FAILED",
        error_data=b"{}",
        retryable=False,
        external_outcome_certainty="UNKNOWN",
        evidence=(),
        latency_ms=900,
    )

    asyncio.run(
        transport.fail(
            **base,
            usage=ActivationUsage(
                tokens_in=120,
                tokens_out=40,
                latency_ms=900,
                provider="anthropic",
                model="anthropic/claude-sonnet-5",
                cached_tokens=16,
                web_search_requests=3,
            ),
        )
    )
    asyncio.run(transport.fail(**base))

    assert calls[0][1] == {
        "usage": (120, 40, 0.0, 900, "anthropic", "anthropic/claude-sonnet-5", 16, 3)
    }
    assert calls[1][1] == {}, "a failure without usage is unchanged"


# The registered output limit


@pytest.fixture
def isolated_registry(monkeypatch):
    monkeypatch.delenv("AGNT5_WORKER_MODE", raising=False)
    AgentRegistry.clear()
    yield
    AgentRegistry.clear()


def registered_config(agent: Agent) -> dict[str, str]:
    worker = Worker(service_name="assistants", agents=[agent])
    return next(
        dict(component.config)
        for component in worker._discover_components()
        if component.component_type == "agent" and component.name == agent.name
    )


def test_an_agent_registers_its_max_tokens(isolated_registry):
    config = registered_config(
        Agent(name="support", model="openai/gpt-5", instructions="Help", max_tokens=64_000)
    )
    assert config["max_output_tokens"] == "64000"


def test_an_agent_without_max_tokens_registers_sdk_cores_default(isolated_registry):
    config = registered_config(
        Agent(name="support", model="anthropic/claude-opus-5", instructions="Help")
    )
    assert config["max_output_tokens"] == "16384"


def test_no_max_output_tokens_is_registered_when_none_is_known(isolated_registry):
    config = registered_config(Agent(name="support", model="openai/gpt-5", instructions="Help"))
    assert "max_output_tokens" not in config
    assert config["model"] == "openai/gpt-5"
