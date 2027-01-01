"""Rust-backed language model client implementation."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, AsyncGenerator, Awaitable, Callable, Dict, List, Optional

import httpx

from .._ids import generate_cid
from .._serialization import deserialize, serialize
from .._step_state import changes_of_step
from ..activation import (
    ActivationDecision,
    ActivationDecisionKind,
    ActivationEvidence,
    ActivationKind,
    ActivationRecoveryPolicy,
    ActivationUsage,
    _reset_current_activation,
    _set_current_activation,
    activation_request_from_context,
    current_activation,
    failure_error_data,
)
from ..context import get_current_context
from ..events import Event
from ..exceptions import _ModelInputError, _reads_lost_state
from ..prompt_manifest import resolve_prompt_from_manifest
from ._bounds import model_call_bounds
from ._content import canonical_content, content_to_wire, display_content
from .base import LanguageModel
from .events import (
    LMCompleted,
    LMContentBlockCompleted,
    LMContentBlockDelta,
    LMContentBlockStarted,
    LMFailed,
    LMStarted,
)
from .types import (
    Citation,
    GenerateRequest,
    GenerateResponse,
    Message,
    TokenUsage,
    citations_from_dicts,
)

logger = logging.getLogger(__name__)
_model_activation_execute: ContextVar[bool] = ContextVar(
    "agnt5_model_activation_execute",
    default=False,
)
_model_stream_activation_execute: ContextVar[bool] = ContextVar(
    "agnt5_model_stream_activation_execute",
    default=False,
)


@dataclass
class _ModelCallHook:
    """What an agent's model callbacks decided for one model call.

    The agent sets it around a durable model call. The call's MODEL
    activation applies it while it executes: ``override`` answers instead of
    the provider, and ``after`` replaces the response. The activation then
    records the response the agent will use, so a replay returns it without
    asking the provider or running the callbacks again.
    """

    override: Optional["GenerateResponse"] = None
    after: Optional[Callable[["GenerateResponse"], Awaitable["GenerateResponse"]]] = None


_model_call_hook: ContextVar[Optional[_ModelCallHook]] = ContextVar(
    "agnt5_model_call_hook",
    default=None,
)


def _model_call_is_durable(*, stream: bool) -> bool:
    """Whether a model call made now runs as its own MODEL activation.

    The one rule for both: ``generate`` and ``stream`` route by it, and an
    agent uses it to know whether the call will apply its model callbacks.
    A call made while a MODEL activation of the same kind executes is that
    activation's own provider call.
    """
    from ..context import get_current_context

    current_ctx = get_current_context()
    executing = _model_stream_activation_execute if stream else _model_activation_execute
    return (
        bool(current_ctx)
        and not executing.get()
        and (getattr(current_ctx, "_trace_metadata", None) or {}).get("durable_activation_v1")
        == "true"
    )


def _completed_event(
    response: "GenerateResponse",
    *,
    model: str,
    provider: str,
    correlation_id: str,
    parent_correlation_id: str,
    duration_ms: int = 0,
    replayed: bool = False,
) -> LMCompleted:
    """The completion event for a response the stream did not get from the
    provider as is: a replayed one, or one an agent's callback gave."""
    usage = response.usage
    output_data: Dict[str, Any] = {
        "text": response.text,
        "tool_calls": response.tool_calls,
        "citations": [citation.to_dict() for citation in response.citations],
        "model": model,
    }
    if replayed:
        output_data["replayed"] = True
    return LMCompleted(
        name=model,
        correlation_id=correlation_id,
        parent_correlation_id=parent_correlation_id,
        model=model,
        provider=provider,
        input_tokens=usage.prompt_tokens if usage else 0,
        output_tokens=usage.completion_tokens if usage else 0,
        total_tokens=usage.total_tokens if usage else 0,
        cached_tokens=usage.cached_tokens if usage else 0,
        web_search_requests=usage.web_search_requests if usage else 0,
        finish_reason=response.finish_reason,
        output_data=output_data,
        duration_ms=duration_ms,
    )

try:
    from .._core import LanguageModel as RustLanguageModel
    from .._core import LanguageModelConfig as RustLanguageModelConfig
    from .._core import Response as RustResponse
    from .._core import check_prompt as _rust_check_prompt

    _RUST_AVAILABLE = True
except ImportError:
    _RUST_AVAILABLE = False
    RustLanguageModel = None  # type: ignore
    RustLanguageModelConfig = None  # type: ignore
    RustResponse = None  # type: ignore
    _rust_check_prompt = None  # type: ignore


def _citation_dicts(citations: Any) -> List[Dict[str, Any]]:
    """Journal form of citations from a GenerateResponse or a native chunk."""
    return [
        citation.to_dict() if isinstance(citation, Citation) else dict(citation)
        for citation in citations or []
    ]


def _model_recovery_policy(value: str | None) -> ActivationRecoveryPolicy:
    normalized = (value or "unknown_outcome").strip().lower()
    mapping = {
        "idempotent_retry": ActivationRecoveryPolicy.IDEMPOTENT_RETRY,
        "durable_steps": ActivationRecoveryPolicy.DURABLE_STEPS,
        "unknown_outcome": ActivationRecoveryPolicy.UNKNOWN_OUTCOME,
        "compensate": ActivationRecoveryPolicy.COMPENSATE,
        "fail": ActivationRecoveryPolicy.FAIL,
    }
    try:
        return mapping[normalized]
    except KeyError as error:
        from ..exceptions import ActivationError, ActivationErrorCode

        raise ActivationError(
            ActivationErrorCode.INVALID_ARGUMENT,
            f"Unsupported model recovery policy: {value!r}",
        ) from error


def _model_activation_input(request: GenerateRequest) -> Dict[str, Any]:
    cache = request.config.cache
    return {
        "model": request.model,
        "system_prompt": request.system_prompt,
        "messages": [
            {
                "role": message.role.value,
                "content": canonical_content(message.content),
                "tool_calls": message.tool_calls,
                "tool_call_id": message.tool_call_id,
            }
            for message in request.messages
        ],
        "tools": [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }
            for tool in request.tools
        ],
        "tool_choice": request.tool_choice.value if request.tool_choice else None,
        "config": {
            "temperature": request.config.temperature,
            "max_tokens": request.config.max_tokens,
            "top_p": request.config.top_p,
            "cache": (
                {
                    "enabled": cache.enabled,
                    "ttl": cache.ttl,
                    "key": cache.key,
                    "retention": cache.retention,
                    "resource": cache.resource,
                }
                if cache
                else None
            ),
            "built_in_tools": [tool.value for tool in request.config.built_in_tools],
            "reasoning_effort": (
                request.config.reasoning_effort.value
                if request.config.reasoning_effort
                else None
            ),
            "modalities": [value.value for value in request.config.modalities or []],
            "store": request.config.store,
            "previous_response_id": request.config.previous_response_id,
        },
        "response_schema": request.response_schema,
    }


def _shown_tool_calls(tool_calls: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
    """Tool calls as a trace shows them, without the provider's own state.

    That state, such as encrypted reasoning, says nothing to a reader and can
    push the record past its size limit.
    """
    if not tool_calls:
        return tool_calls
    return [
        {key: value for key, value in call.items() if key != "provider_data"}
        for call in tool_calls
    ]


def _serialize_request_message(message: Message) -> Dict[str, Any]:
    # Include tool_calls and tool_call_id so the trace shows the
    # OpenAI/Anthropic protocol shape the Rust LM client actually sends: tool
    # result messages render as role:"tool" with tool_call_id, and assistant
    # turns that requested tools include the tool_calls block. The Rust
    # ApiMessage builder in sdk-core/src/lm/openai_common.rs:179 routes by
    # presence of tool_call_id; mirror that here for display fidelity.
    role = "tool" if message.tool_call_id else message.role.value
    out: Dict[str, Any] = {"role": role, "content": display_content(message.content)}
    if message.tool_call_id:
        out["tool_call_id"] = message.tool_call_id
    if message.tool_calls:
        out["tool_calls"] = _shown_tool_calls(message.tool_calls)
    return out


def _model_started_input(request: GenerateRequest) -> Dict[str, Any]:
    """The display payload shared by lm.started and the MODEL activation record."""

    return {
        "system_prompt": request.system_prompt,
        "messages": [_serialize_request_message(m) for m in request.messages],
        "temperature": request.config.temperature,
        "max_tokens": request.config.max_tokens,
        "tools_count": len(request.tools) if request.tools else 0,
    }


def _within_reservation(request: GenerateRequest, decision: ActivationDecision) -> GenerateRequest:
    """The request as the provider gets it under an EXECUTE decision.

    On a run with a cost cap the runtime reserved the call for the output
    limit in its spend receipt, so that limit is what the provider is sent,
    and the call can't spend more than was reserved. Without a receipt the
    request goes as it is.
    """
    spend = decision.spend
    if spend is None or spend.max_output_tokens <= 0:
        return request
    if request.config.max_tokens == spend.max_output_tokens:
        return request
    return replace(request, config=replace(request.config, max_tokens=spend.max_output_tokens))


def _usage_tokens(usage: Any, name: str) -> int:
    try:
        return max(int(getattr(usage, name, 0) or 0), 0)
    except (TypeError, ValueError):
        return 0


def _failed_call_usage(
    *reported: Any, provider: str, model: str
) -> Optional[ActivationUsage]:
    """What a failed model call billed, from the first usage the provider
    reported for it, or None when it reported none.

    A provider bills a call that fails after it reported usage, such as a
    stream that breaks after its final usage arrived, so the failure carries
    that usage and the run's cost cap counts it. Only reported token counts
    are sent: a call with none reported sends no usage, never a guess.
    """
    for usage in reported:
        if usage is None:
            continue
        tokens_in = _usage_tokens(usage, "prompt_tokens")
        tokens_out = _usage_tokens(usage, "completion_tokens")
        cached_tokens = _usage_tokens(usage, "cached_tokens")
        web_search_requests = _usage_tokens(usage, "web_search_requests")
        if tokens_in or tokens_out or cached_tokens or web_search_requests:
            return ActivationUsage(
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cached_tokens=cached_tokens,
                web_search_requests=web_search_requests,
                provider=provider,
                model=model,
            )
    return None


def _keep_billed_usage(
    response: GenerateResponse, billed: Optional[TokenUsage]
) -> GenerateResponse:
    """The after-model callback's reply, carrying the usage the provider billed.

    A callback that replaces the reply usually builds one without usage. The
    provider still billed the call, so the reply keeps that usage and the
    agent's token totals count it. A reply that sets its own usage keeps it.
    """
    if billed is None or response.usage is not None:
        return response
    return replace(response, usage=billed)


def _billed_activation_usage(
    billed: Optional[TokenUsage], *, latency_ms: int, provider: str, model: str
) -> ActivationUsage:
    """A model call's record usage: what the provider billed, or no tokens when
    no provider was called, such as for a reply before_model gave."""
    return ActivationUsage(
        tokens_in=_usage_tokens(billed, "prompt_tokens"),
        tokens_out=_usage_tokens(billed, "completion_tokens"),
        cached_tokens=_usage_tokens(billed, "cached_tokens"),
        web_search_requests=_usage_tokens(billed, "web_search_requests"),
        latency_ms=latency_ms,
        provider=provider,
        model=model,
    )


def _model_terminal_evidence(response: GenerateResponse) -> tuple[ActivationEvidence, ...]:
    payload = json.dumps(
        {
            "schema": "agnt5.model_provider_terminal.v1",
            "classification": "accepted_final",
            "finish_reason": response.finish_reason,
            "response_id": response.response_id,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return (ActivationEvidence.inline("model_provider_terminal_v1", payload),)


class LMClient(LanguageModel):
    """Language Model client using Rust SDK core."""

    _STREAMING_TOOL_PROVIDERS = frozenset({"openai"})

    def __init__(
        self,
        provider: Optional[str] = None,
        default_model: Optional[str] = None,
    ):
        if not _RUST_AVAILABLE:
            raise ImportError(
                "Rust extension not available. Rebuild with: maturin develop"
            )

        self._provider = provider
        self._default_model = default_model

        assert RustLanguageModelConfig is not None
        assert RustLanguageModel is not None
        config = RustLanguageModelConfig(
            default_model=default_model,
            default_provider=provider,
        )
        self._rust_lm = RustLanguageModel(config=config)

    @classmethod
    def supports_streaming_tools_for_provider(cls, provider: Optional[str]) -> bool:
        """Return whether the Rust provider preserves tool calls while streaming."""
        return bool(provider and provider.lower() in cls._STREAMING_TOOL_PROVIDERS)

    @property
    def supports_streaming_tools(self) -> bool:
        return self.supports_streaming_tools_for_provider(self._provider)

    def _call_provider(self, model: str) -> str:
        """The provider a call goes to, as its usage is reported."""
        return model.split("/", 1)[0] if "/" in model else (self._provider or "")

    def _prepare_model_name(self, model: str) -> str:
        """Add provider prefix if needed."""
        if "/" in model:
            return model
        if self._provider:
            return f"{self._provider}/{model}"
        return model

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        """Generate completion from LLM."""
        response = await self._generate(request)
        if request.response_schema is not None or request._response_format is not None:
            # Bound after every path (provider call, memo cache hit, durable
            # replay) so structured_output never depends on a provider-parsed
            # object surviving serialization.
            response._bind_structured_output(request._response_format)
        return response

    async def _generate(self, request: GenerateRequest) -> GenerateResponse:
        if request.prompt_ref is not None:
            return await self._run_managed_prompt(request)

        current_ctx = get_current_context()
        durable_execute = _model_activation_execute.get()
        if _model_call_is_durable(stream=False):
            return await self._generate_durable(request, current_ctx)
        step_key = None
        content_hash = None

        # Check memoization cache
        if (
            not durable_execute
            and current_ctx
            and hasattr(current_ctx, "_memo")
            and current_ctx._memo
        ):
            memo = current_ctx._memo
            memo_config = {
                "temperature": request.config.temperature,
                "max_tokens": request.config.max_tokens,
            }
            # Effort and modalities change the response, so a change must not
            # replay the old one. Added only when set, so existing keys are
            # unchanged.
            if request.config.reasoning_effort is not None:
                memo_config["reasoning_effort"] = request.config.reasoning_effort.value
            if request.config.modalities is not None:
                memo_config["modalities"] = [m.value for m in request.config.modalities]
            step_key, content_hash = memo.lm_call_key(
                model=request.model,
                messages=request.messages,
                config=memo_config,
            )
            cached = await memo.get_cached_lm_result(step_key, content_hash)
            if cached:
                logger.debug(f"LLM call {step_key} served from cache")
                return cached

        prompt = self._build_prompt_messages(request)
        model = self._prepare_model_name(request.model)
        kwargs = self._build_kwargs(request, model)

        # Pass runtime_context for trace linking
        if (
            current_ctx
            and hasattr(current_ctx, "_runtime_context")
            and current_ctx._runtime_context
        ):
            kwargs["runtime_context"] = current_ctx._runtime_context

        start_time_ns = time.time_ns()
        # Under a MODEL activation EXECUTE the runtime journals lm.* from the
        # activation RPCs, so the SDK emits no lifecycle events of its own.
        emit_lifecycle = bool(current_ctx) and not durable_execute
        correlation_id = generate_cid()

        if emit_lifecycle:
            await self._emit_started(current_ctx, model, request, start_time_ns, correlation_id)

        try:
            rust_response = await self._rust_lm.generate(prompt=prompt, **kwargs)
            response = self._convert_response(rust_response)

            end_time_ns = time.time_ns()
            latency_ms = (end_time_ns - start_time_ns) // 1_000_000

            if emit_lifecycle:
                await self._emit_completed(
                    current_ctx, model, response, latency_ms, end_time_ns, correlation_id
                )

            # Cache result
            if (
                not durable_execute
                and current_ctx
                and current_ctx._memo
                and step_key
                and content_hash
            ):
                await current_ctx._memo.cache_lm_result(step_key, content_hash, response)

            return response

        except Exception as e:
            end_time_ns = time.time_ns()
            latency_ms = (end_time_ns - start_time_ns) // 1_000_000
            if emit_lifecycle:
                await self._emit_failed(current_ctx, model, e, latency_ms, end_time_ns, correlation_id)
            raise

    async def _generate_durable(self, request: GenerateRequest, context: Any) -> GenerateResponse:
        activation_client = getattr(context, "_activation_client", None)
        if activation_client is None:
            from ..exceptions import ActivationError, ActivationErrorCode

            raise ActivationError(
                ActivationErrorCode.DURABILITY_UNAVAILABLE,
                "runtime negotiated durable_activation_v1 but no activation client is available",
            )
        self._check_parts(request)
        # Taken here, so the provider call inside the activation, and any model
        # call a callback makes, don't apply it again.
        hook = _model_call_hook.get()
        _model_call_hook.set(None)
        policy = _model_recovery_policy(request.config.recovery_policy)
        stable_key = context.allocate_activation_key("model", request.model)
        activation_request = activation_request_from_context(
            context,
            kind=ActivationKind.MODEL,
            stable_key=stable_key,
            input_value=_model_activation_input(request),
            recovery_policy=policy,
            display_name=request.model,
            input_data=self._model_activation_display_input(request),
            model_bounds=model_call_bounds(request, self._call_provider(request.model)),
        )
        admitted: ActivationDecision | None = None
        # What the provider billed, once it answered: none for a reply
        # before_model gave. The provider bills the call even if the
        # after-model callback then fails it.
        billed: TokenUsage | None = None
        started = time.monotonic()

        def on_admitted(decision: ActivationDecision) -> None:
            nonlocal admitted
            admitted = decision

        async def execute() -> GenerateResponse:
            nonlocal billed
            billed = None
            if admitted is None:
                from ..exceptions import ActivationError, ActivationErrorCode

                raise ActivationError(
                    ActivationErrorCode.UNKNOWN_OUTCOME,
                    "model activation executed without admitted authority",
                )
            activation_token = _set_current_activation(admitted)
            try:
                execute_token = _model_activation_execute.set(True)
                try:
                    if hook is not None and hook.override is not None:
                        response = hook.override
                    else:
                        response = await self.generate(_within_reservation(request, admitted))
                        billed = response.usage
                finally:
                    _model_activation_execute.reset(execute_token)
                # The callback runs while this call's activation is current,
                # as on the stream path: a durable call it makes is keyed
                # under this call, so a replay, which runs no callback, keys
                # the run's later calls as the first attempt did.
                if hook is not None and hook.after is not None:
                    response = _keep_billed_usage(await hook.after(response), billed)
                return response
            finally:
                _reset_current_activation(activation_token)

        result, _receipt = await activation_client.run(
            activation_request,
            execute,
            encode_output=lambda response: serialize(response.to_dict()),
            decode_output=lambda value: GenerateResponse.from_dict(deserialize(value)),
            latency_ms=lambda: int((time.monotonic() - started) * 1000),
            on_admitted=on_admitted,
            failure_error_code="MODEL_FAILED",
            failure_retryable=policy
            in {
                ActivationRecoveryPolicy.IDEMPOTENT_RETRY,
                ActivationRecoveryPolicy.DURABLE_STEPS,
            },
            failure_external_outcome_certainty="UNKNOWN",
            # What the provider billed, not the usage of a reply a callback
            # gave or replaced.
            completion_usage=lambda response: _billed_activation_usage(
                billed,
                latency_ms=0,
                provider=self._call_provider(request.model),
                model=request.model,
            ),
            completion_evidence=_model_terminal_evidence,
            # A provider error that carries the usage it billed, the same
            # usage a completed call would have reported, or the reply of a
            # call the after-model callback failed.
            failure_usage=lambda error: _failed_call_usage(
                getattr(error, "usage", None),
                billed,
                provider=self._call_provider(request.model),
                model=request.model,
            ),
        )
        return result

    async def _run_managed_prompt(self, request: GenerateRequest) -> GenerateResponse:
        manifest_request = resolve_prompt_from_manifest(request)
        if manifest_request is not None:
            return await self.generate(manifest_request)

        prompt_ref = request.prompt_ref
        assert prompt_ref is not None
        project_id = (
            prompt_ref.project_id
            or os.environ.get("AGNT5_PROJECT_ID")
            or os.environ.get("AGNT5_PROJECT_REF")
        )
        if not project_id:
            raise ValueError(
                "Managed prompts require a project context. Set project_id on the call "
                "or AGNT5_PROJECT_ID in the environment."
            )

        platform_url = (
            prompt_ref.platform_url
            or os.environ.get("AGNT5_PLATFORM_URL")
            or os.environ.get("AGNT5_CONTROL_PLANE_URL")
            or "https://api.agnt5.com"
        ).rstrip("/")
        body: Dict[str, Any] = {"variables": prompt_ref.variables}
        if prompt_ref.version:
            body["version_id"] = prompt_ref.version
        if prompt_ref.model:
            body["model"] = prompt_ref.model
        if request.config.temperature is not None:
            body["temperature"] = request.config.temperature
        if request.config.max_tokens is not None:
            body["max_tokens"] = request.config.max_tokens

        headers = {"Content-Type": "application/json"}
        api_key = prompt_ref.api_key or os.environ.get("AGNT5_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
            headers["X-API-KEY"] = api_key

        url = f"{platform_url}/api/v1/projects/{project_id}/prompts/{prompt_ref.id}/run"
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(url, json=body, headers=headers)
            resp.raise_for_status()
            payload = resp.json()

        data = payload.get("data", payload)
        usage = None
        if data.get("total_tokens") is not None:
            usage = TokenUsage(
                prompt_tokens=int(data.get("prompt_tokens", 0)),
                completion_tokens=int(data.get("completion_tokens", 0)),
                total_tokens=int(data.get("total_tokens", 0)),
            )
        return GenerateResponse(
            text=data.get("content", ""),
            usage=usage,
            finish_reason=data.get("finish_reason"),
        )

    async def stream(self, request: GenerateRequest) -> AsyncGenerator[Event, None]:
        """Stream completion from LLM as Event objects."""
        current_ctx = get_current_context()
        if _model_call_is_durable(stream=True):
            async for event in self._stream_durable(request, current_ctx):
                yield event
            return

        prompt = self._build_prompt_messages(request)
        model = self._prepare_model_name(request.model)
        kwargs = self._build_kwargs(request, model)

        block_types: Dict[int, str] = {}
        start_time_ns = time.time_ns()
        # Under a MODEL activation EXECUTE the activation is the lm.* record:
        # deltas carry its id and the runtime journals the lifecycle itself.
        stream_activation = (
            current_activation() if _model_stream_activation_execute.get() else None
        )
        emit_lifecycle = bool(current_ctx) and stream_activation is None
        correlation_id = (
            stream_activation.activation_id if stream_activation is not None else generate_cid()
        )
        parent_correlation_id = current_ctx.correlation_id if current_ctx else ""

        if emit_lifecycle:
            await self._emit_started(current_ctx, model, request, start_time_ns, correlation_id)

        try:
            async for chunk in self._rust_lm.stream_iter(prompt=prompt, **kwargs):
                chunk_type = chunk.chunk_type
                block_type = chunk.block_type
                index = chunk.index if chunk.index is not None else 0

                if chunk_type == "content_block_start":
                    block_types[index] = block_type or "text"
                    yield LMContentBlockStarted(
                        name=model,
                        correlation_id=correlation_id,
                        parent_correlation_id=parent_correlation_id,
                        block_type=block_type or "text",
                        index=index,
                    )

                elif chunk_type == "delta":
                    yield LMContentBlockDelta(
                        name=model,
                        correlation_id=correlation_id,
                        parent_correlation_id=parent_correlation_id,
                        content=chunk.text,
                        block_type=block_type or "text",
                        index=index,
                    )

                elif chunk_type == "content_block_stop":
                    tracked_type = block_types.get(index, "text")
                    yield LMContentBlockCompleted(
                        name=model,
                        correlation_id=correlation_id,
                        parent_correlation_id=parent_correlation_id,
                        block_type=tracked_type,
                        index=index,
                    )

                elif chunk_type == "completed":
                    end_time_ns = time.time_ns()
                    latency_ms = (end_time_ns - start_time_ns) // 1_000_000
                    usage = chunk.usage
                    tool_calls = getattr(chunk, "tool_calls", None)
                    citations = list(getattr(chunk, "citations", None) or [])
                    if emit_lifecycle:
                        await self._emit_completed(
                            current_ctx, model, chunk, latency_ms, end_time_ns, correlation_id
                        )
                    yield LMCompleted(
                        name=model,
                        correlation_id=correlation_id,
                        parent_correlation_id=parent_correlation_id,
                        model=chunk.model or model,
                        provider=self._provider or "unknown",
                        input_tokens=usage.prompt_tokens if usage else 0,
                        output_tokens=usage.completion_tokens if usage else 0,
                        total_tokens=usage.total_tokens if usage else 0,
                        cached_tokens=_usage_tokens(usage, "cached_tokens"),
                        web_search_requests=_usage_tokens(usage, "web_search_requests"),
                        finish_reason=chunk.finish_reason,
                        output_data={
                            "text": chunk.text,
                            "tool_calls": tool_calls,
                            "citations": citations,
                            "model": chunk.model,
                            "timestamp": time.time_ns() // 1_000_000,
                        },
                        duration_ms=latency_ms,
                    )

        except Exception as e:
            if emit_lifecycle:
                end_time_ns = time.time_ns()
                latency_ms = (end_time_ns - start_time_ns) // 1_000_000
                await self._emit_failed(current_ctx, model, e, latency_ms, end_time_ns, correlation_id)

            yield LMFailed(
                name=model,
                correlation_id=correlation_id,
                parent_correlation_id=parent_correlation_id,
                model=model,
                provider=self._provider or "unknown",
                error_code=type(e).__name__,
                error_message=str(e),
            )
            raise

    async def _stream_durable(
        self,
        request: GenerateRequest,
        context: Any,
    ) -> AsyncGenerator[Event, None]:
        activation_client = getattr(context, "_activation_client", None)
        if activation_client is None:
            from ..exceptions import ActivationError, ActivationErrorCode

            raise ActivationError(
                ActivationErrorCode.DURABILITY_UNAVAILABLE,
                "runtime negotiated durable_activation_v1 but no activation client is available",
            )
        self._check_parts(request)
        hook = _model_call_hook.get()
        _model_call_hook.set(None)
        policy = _model_recovery_policy(request.config.recovery_policy)
        model = self._prepare_model_name(request.model)
        activation_request = activation_request_from_context(
            context,
            kind=ActivationKind.MODEL,
            stable_key=context.allocate_activation_key("model", model),
            input_value=_model_activation_input(request),
            recovery_policy=policy,
            display_name=request.model,
            input_data=self._model_activation_display_input(request),
            model_bounds=model_call_bounds(request, self._call_provider(model)),
        )
        # The stream counts as in flight only until its outcome is recorded: its
        # last event waits on the consumer, which may pause while handling it.
        frame = activation_client.open_frame(context.run_id)
        changes = changes_of_step(context.run_id, activation_request.stable_key)
        if changes is not None:
            changes.begins()

        def settled(ended_at: int = 0) -> None:
            frame.close()
            if changes is not None:
                changes.ends(ended_at)

        try:
            if changes is not None:
                changes.asking()
            decision = await activation_client.begin(activation_request)
            if changes is not None and decision.kind is ActivationDecisionKind.UNKNOWN_OUTCOME:
                changes.replay(decision.replay_evidence, decision.accepted_journal_offset)
        except BaseException:
            settled()
            raise
        if decision.kind is not ActivationDecisionKind.EXECUTE:
            settled(decision.accepted_journal_offset)
        if decision.kind is ActivationDecisionKind.REPLAY:
            if decision.replay_output is None:
                from ..exceptions import ActivationError, ActivationErrorCode

                raise ActivationError(
                    ActivationErrorCode.UNKNOWN_OUTCOME,
                    "REPLAY receipt is missing its canonical output",
                    activation_id=decision.activation_id,
                    attempt=decision.attempt,
                )
            # A REPLAY appends nothing to the journal; the in-memory stream is
            # rebuilt for the consumer under the activation's id.
            replayed = GenerateResponse.from_dict(deserialize(decision.replay_output))
            correlation_id = decision.activation_id
            parent_correlation_id = context.correlation_id
            yield LMContentBlockStarted(
                name=model,
                correlation_id=correlation_id,
                parent_correlation_id=parent_correlation_id,
                block_type="text",
                index=0,
            )
            if replayed.text:
                yield LMContentBlockDelta(
                    name=model,
                    correlation_id=correlation_id,
                    parent_correlation_id=parent_correlation_id,
                    content=replayed.text,
                    block_type="text",
                    index=0,
                )
            yield LMContentBlockCompleted(
                name=model,
                correlation_id=correlation_id,
                parent_correlation_id=parent_correlation_id,
                block_type="text",
                index=0,
            )
            completed_event = _completed_event(
                replayed,
                model=model,
                provider=self._provider or "unknown",
                correlation_id=correlation_id,
                parent_correlation_id=parent_correlation_id,
                replayed=True,
            )
            if changes is not None:
                # Only now, as the after-model callback made them once the
                # content was read. The code that reads the stream has just run
                # again, and what it changed came before them.
                changes.asking()
                changes.replay(decision.replay_evidence, decision.accepted_journal_offset)
            yield completed_event
            return
        if decision.kind is not ActivationDecisionKind.EXECUTE:
            from ..activation import _decision_error

            raise _decision_error(decision)

        activation_token = _set_current_activation(decision)
        execute_token = _model_stream_activation_execute.set(True)
        started = time.monotonic()
        partial_hash = hashlib.sha256()
        partial_chunks = 0
        partial_bytes = 0
        terminal: LMCompleted | None = None
        terminal_response: GenerateResponse | None = None
        failure_event: LMFailed | None = None
        provider_error: Exception | None = None
        try:
            try:
                events = (
                    self._override_events(hook.override, model, decision.activation_id, context)
                    if hook is not None and hook.override is not None
                    else self.stream(_within_reservation(request, decision))
                )
                async for event in events:
                    if isinstance(event, LMContentBlockDelta) and event.content:
                        encoded = str(event.content).encode("utf-8")
                        partial_hash.update(encoded)
                        partial_chunks += 1
                        partial_bytes += len(encoded)
                    if isinstance(event, LMCompleted):
                        terminal = event
                        output = event.output_data if isinstance(event.output_data, dict) else {}
                        terminal_response = GenerateResponse(
                            text=str(output.get("text") or ""),
                            usage=TokenUsage(
                                prompt_tokens=event.input_tokens,
                                completion_tokens=event.output_tokens,
                                total_tokens=event.total_tokens,
                                cached_tokens=event.cached_tokens,
                                web_search_requests=event.web_search_requests,
                            ),
                            finish_reason=event.finish_reason,
                            tool_calls=output.get("tool_calls") or None,
                            citations=citations_from_dicts(output.get("citations")),
                        )
                        continue
                    if isinstance(event, LMFailed):
                        failure_event = event
                        continue
                    yield event
            except Exception as error:
                provider_error = error

            if provider_error is not None or terminal_response is None or terminal is None:
                from ..exceptions import ActivationError, ActivationErrorCode

                error = provider_error or ActivationError(
                    ActivationErrorCode.UNKNOWN_OUTCOME,
                    "model stream ended without a terminal provider response",
                    activation_id=decision.activation_id,
                    attempt=decision.attempt,
                )
                evidence_payload = json.dumps(
                    {
                        "schema": "agnt5.model_stream_interruption.v1",
                        "attempt": decision.attempt,
                        "partial_chunks": partial_chunks,
                        "partial_utf8_bytes": partial_bytes,
                        "partial_sha256": partial_hash.hexdigest(),
                        "classification": "provider_interrupted",
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                error_data = json.dumps(
                    failure_error_data(error),
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
                failed_latency_ms = int((time.monotonic() - started) * 1000)
                # The provider reports a stream's usage with its final
                # response; a stream that breaks after that has been billed
                # for it. Failing that, the provider's error may carry usage.
                failed_usage = _failed_call_usage(
                    terminal_response.usage if terminal_response is not None else None,
                    getattr(provider_error, "usage", None),
                    provider=self._call_provider(model),
                    model=model,
                )
                await activation_client.fail(
                    activation_request,
                    decision,
                    error_code="MODEL_STREAM_INTERRUPTED",
                    error_data=error_data,
                    # Content the core refused before any provider call fails
                    # the same way on every attempt.
                    retryable=not isinstance(error, _ModelInputError)
                    and policy
                    in {
                        ActivationRecoveryPolicy.IDEMPOTENT_RETRY,
                        ActivationRecoveryPolicy.DURABLE_STEPS,
                    },
                    external_outcome_certainty="UNKNOWN",
                    evidence=(
                        ActivationEvidence.inline(
                            "model_stream_interruption_v1",
                            evidence_payload,
                        ),
                    ),
                    latency_ms=failed_latency_ms,
                    usage=(
                        replace(failed_usage, latency_ms=failed_latency_ms)
                        if failed_usage is not None
                        else None
                    ),
                )
                settled()
                if failure_event is not None:
                    yield failure_event
                raise error

            # What the provider billed: none for a reply before_model gave.
            billed_usage = (
                terminal_response.usage if hook is None or hook.override is None else None
            )
            if hook is not None and hook.after is not None:
                # The streamed deltas showed the provider's reply; the
                # completion event and the record carry what the agent uses.
                try:
                    # The callback can change the workflow's state, and doesn't
                    # run again once the call is recorded.
                    if changes is not None:
                        changes.follows_its_reader()
                    with changes.running() if changes is not None else nullcontext():
                        terminal_response = _keep_billed_usage(
                            await hook.after(terminal_response), billed_usage
                        )
                except Exception as error:
                    # The callback failed the call, so the call's record
                    # says so, as it does when generate runs it: otherwise
                    # the call stays open and the next attempt waits on it.
                    # A reply the provider gave was billed, so the failure
                    # carries its usage for the run's cost cap.
                    failed_latency_ms = int((time.monotonic() - started) * 1000)
                    failed_usage = _failed_call_usage(
                        billed_usage, provider=self._call_provider(model), model=model
                    )
                    await activation_client.fail(
                        activation_request,
                        decision,
                        error_code="MODEL_FAILED",
                        error_data=json.dumps(
                            failure_error_data(error),
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ).encode("utf-8"),
                        retryable=not _reads_lost_state(error)
                        and policy
                        in {
                            ActivationRecoveryPolicy.IDEMPOTENT_RETRY,
                            ActivationRecoveryPolicy.DURABLE_STEPS,
                        },
                        external_outcome_certainty="UNKNOWN",
                        evidence=changes.recorded_with(()) if changes is not None else (),
                        latency_ms=failed_latency_ms,
                        usage=(
                            replace(failed_usage, latency_ms=failed_latency_ms)
                            if failed_usage is not None
                            else None
                        ),
                    )
                    settled()
                    raise
                terminal = _completed_event(
                    terminal_response,
                    model=terminal.model or model,
                    provider=terminal.provider,
                    correlation_id=terminal.correlation_id,
                    parent_correlation_id=terminal.parent_correlation_id,
                    duration_ms=terminal.duration_ms or 0,
                )
            evidence = _model_terminal_evidence(terminal_response)
            if changes is not None:
                evidence = changes.recorded_with(evidence)
            await activation_client.complete(
                activation_request,
                decision,
                output=serialize(terminal_response.to_dict()),
                usage=_billed_activation_usage(
                    billed_usage,
                    latency_ms=int((time.monotonic() - started) * 1000),
                    provider=self._provider or "",
                    model=model,
                ),
                evidence=evidence,
            )
            settled()
            yield terminal
        finally:
            settled()
            _model_stream_activation_execute.reset(execute_token)
            _reset_current_activation(activation_token)

    async def _override_events(
        self,
        response: GenerateResponse,
        model: str,
        correlation_id: str,
        context: Any,
    ) -> AsyncGenerator[Event, None]:
        """A stream of a response an agent's before-model callback gave
        instead of asking the provider."""
        parent_correlation_id = context.correlation_id
        yield LMContentBlockStarted(
            name=model,
            correlation_id=correlation_id,
            parent_correlation_id=parent_correlation_id,
            block_type="text",
            index=0,
        )
        if response.text:
            yield LMContentBlockDelta(
                name=model,
                correlation_id=correlation_id,
                parent_correlation_id=parent_correlation_id,
                content=response.text,
                block_type="text",
                index=0,
            )
        yield LMContentBlockCompleted(
            name=model,
            correlation_id=correlation_id,
            parent_correlation_id=parent_correlation_id,
            block_type="text",
            index=0,
        )
        yield _completed_event(
            response,
            model=model,
            provider=self._provider or "unknown",
            correlation_id=correlation_id,
            parent_correlation_id=parent_correlation_id,
        )

    def _model_activation_display_input(self, request: GenerateRequest) -> Dict[str, Any]:
        payload = _model_started_input(request)
        payload["model"] = request.model
        payload["provider"] = (
            request.model.split("/", 1)[0] if "/" in request.model else (self._provider or "")
        )
        return payload

    def _build_kwargs(self, request: GenerateRequest, model: str) -> Dict[str, Any]:
        """Build kwargs dict for Rust call."""
        kwargs: Dict[str, Any] = {"model": model}

        if self._provider:
            kwargs["provider"] = self._provider
        if request.system_prompt:
            kwargs["system_prompt"] = request.system_prompt
        if request.config.temperature is not None:
            kwargs["temperature"] = request.config.temperature
        if request.config.max_tokens is not None:
            kwargs["max_tokens"] = request.config.max_tokens
        if request.config.top_p is not None:
            kwargs["top_p"] = request.config.top_p
        if request.config.cache is not None:
            kwargs["prompt_cache"] = json.dumps(
                {
                    "enabled": request.config.cache.enabled,
                    "ttl": request.config.cache.ttl,
                    "key": request.config.cache.key,
                    "retention": request.config.cache.retention,
                    "resource": request.config.cache.resource,
                }
            )
        if request.config.cache_control:
            kwargs["cache_control"] = request.config.cache_control
        if request.config.cache_ttl is not None:
            kwargs["cache_ttl"] = request.config.cache_ttl
        if request.config.google_cached_content is not None:
            kwargs["google_cached_content"] = request.config.google_cached_content
        if request.response_schema is not None:
            kwargs["response_schema_kw"] = request.response_schema
        if request.prompt_ref is not None:
            kwargs["prompt_ref"] = json.dumps(
                {
                    "id": request.prompt_ref.id,
                    "project_id": request.prompt_ref.project_id,
                    "version": request.prompt_ref.version,
                    "environment_id": request.prompt_ref.environment_id,
                    "environment_ref": request.prompt_ref.environment_ref,
                    "platform_url": request.prompt_ref.platform_url,
                    "variables": request.prompt_ref.variables,
                }
            )

        # Responses API parameters
        if request.config.built_in_tools:
            kwargs["built_in_tools"] = json.dumps([t.value for t in request.config.built_in_tools])
        if request.config.reasoning_effort is not None:
            kwargs["reasoning_effort"] = request.config.reasoning_effort.value
        if request.config.modalities is not None:
            kwargs["modalities"] = json.dumps([m.value for m in request.config.modalities])
        if request.config.store is not None:
            kwargs["store"] = request.config.store
        if request.config.previous_response_id is not None:
            kwargs["previous_response_id"] = request.config.previous_response_id

        # Tools
        if request.tools:
            tools_list = [
                {"name": t.name, "description": t.description, "parameters": t.parameters}
                for t in request.tools
            ]
            kwargs["tools"] = json.dumps(tools_list)
        if request.tool_choice:
            kwargs["tool_choice"] = json.dumps(request.tool_choice.value)

        return kwargs

    async def create_cache(
        self,
        *,
        model: str,
        contents: List[str],
        system_prompt: Optional[str] = None,
        ttl_seconds: Optional[int] = None,
    ) -> str:
        """Create a Gemini explicit context cache and return its resource name."""
        contents_json = json.dumps(contents)
        return await self._rust_lm.create_cache(
            model=model,
            contents=contents_json,
            system_prompt=system_prompt,
            ttl_seconds=ttl_seconds,
            provider=self._provider,
        )

    async def delete_cache(self, name: str) -> None:
        """Delete a Gemini explicit context cache by resource name."""
        await self._rust_lm.delete_cache(name=name, provider=self._provider)

    def _check_parts(self, request: GenerateRequest) -> None:
        """Reads a request's parts as the model call will, so unreadable
        content raises before a durable activation begins rather than
        failing a started one. String-only requests skip it."""
        if _rust_check_prompt is None or all(
            isinstance(message.content, str) for message in request.messages
        ):
            return
        _rust_check_prompt(self._build_prompt_messages(request))

    def _build_prompt_messages(self, request: GenerateRequest) -> List[Dict[str, Any]]:
        """Build message list for Rust."""
        messages = []
        for msg in request.messages:
            msg_dict: Dict[str, Any] = {
                "role": msg.role.value,
                "content": content_to_wire(msg.content),
            }
            if msg.tool_calls:
                msg_dict["tool_calls"] = msg.tool_calls
            if msg.tool_call_id:
                msg_dict["tool_call_id"] = msg.tool_call_id
            messages.append(msg_dict)

        if not messages and not request.system_prompt:
            messages.append({"role": "user", "content": ""})

        return messages

    def _convert_response(self, rust_response: Any) -> GenerateResponse:
        """Convert Rust response to Python response."""
        usage = None
        if rust_response.usage:
            ru = rust_response.usage
            usage = TokenUsage(
                prompt_tokens=ru.prompt_tokens,
                completion_tokens=ru.completion_tokens,
                total_tokens=ru.total_tokens,
                cached_tokens=getattr(ru, "cached_tokens", None) or 0,
                cache_creation_tokens=getattr(ru, "cache_creation_tokens", None) or 0,
                web_search_requests=_usage_tokens(ru, "web_search_requests"),
            )

        tool_calls = None
        if hasattr(rust_response, "tool_calls") and rust_response.tool_calls:
            tool_calls = rust_response.tool_calls

        response_id = None
        if hasattr(rust_response, "id") and rust_response.id:
            response_id = rust_response.id

        # Surface the provider's stop reason so a max_tokens stop is visible
        # (AGNT5-1403); it used to be hard-coded to None.
        finish_reason = getattr(rust_response, "finish_reason", None)
        if not isinstance(finish_reason, str):
            finish_reason = None

        return GenerateResponse(
            text=rust_response.content,
            usage=usage,
            finish_reason=finish_reason,
            tool_calls=tool_calls,
            response_id=response_id,
            citations=citations_from_dicts(getattr(rust_response, "citations", None)),
            _rust_response=rust_response,
        )

    async def _emit_started(
        self,
        ctx: Any,
        model: str,
        request: GenerateRequest,
        timestamp_ns: int,
        correlation_id: str,
    ) -> None:
        started_event = LMStarted(
            name=model,
            correlation_id=correlation_id,
            parent_correlation_id=ctx.correlation_id,
            model=model,
            provider=self._provider or "unknown",
            input_data=_model_started_input(request),
            metadata={"name": model},
        )
        await ctx._emit_checkpoint_async(started_event)

    async def _emit_completed(
        self,
        ctx: Any,
        model: str,
        response: Any,  # Can be GenerateResponse or chunk
        latency_ms: int,
        timestamp_ns: int,
        correlation_id: str,
    ) -> None:
        # Handle both GenerateResponse and streaming chunk
        if hasattr(response, "text"):
            output_text = response.text
        else:
            output_text = getattr(response, "content", str(response))

        usage = getattr(response, "usage", None)
        completed_event = LMCompleted(
            name=model,
            correlation_id=correlation_id,
            parent_correlation_id=ctx.correlation_id,
            model=model,
            provider=self._provider or "unknown",
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
            cached_tokens=_usage_tokens(usage, "cached_tokens"),
            web_search_requests=_usage_tokens(usage, "web_search_requests"),
            finish_reason=getattr(response, "finish_reason", None),
            output_data={
                "output": output_text,
                "tool_calls": _shown_tool_calls(getattr(response, "tool_calls", None)),
                "citations": _citation_dicts(getattr(response, "citations", None)),
            },
            duration_ms=latency_ms,
            metadata={
                "name": model,
                "model": model,
                "provider": self._provider or "unknown",
                "duration_ms": str(latency_ms),
                "input_tokens": str(usage.prompt_tokens if usage else 0),
                "output_tokens": str(usage.completion_tokens if usage else 0),
                "total_tokens": str(usage.total_tokens if usage else 0),
                "cached_tokens": str(_usage_tokens(usage, "cached_tokens")),
                "web_search_requests": str(_usage_tokens(usage, "web_search_requests")),
            },
        )
        await ctx._emit_checkpoint_async(completed_event)

    async def _emit_failed(
        self,
        ctx: Any,
        model: str,
        error: Exception,
        latency_ms: int,
        timestamp_ns: int,
        correlation_id: str,
    ) -> None:
        failed_event = LMFailed(
            name=model,
            correlation_id=correlation_id,
            parent_correlation_id=ctx.correlation_id,
            model=model,
            provider=self._provider or "unknown",
            error_code=type(error).__name__,
            error_message=str(error),
            duration_ms=latency_ms,
            metadata={"name": model},
        )
        await ctx._emit_checkpoint_async(failed_event)
