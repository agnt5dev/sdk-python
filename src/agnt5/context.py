"""Context implementation for AGNT5 SDK."""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import (
    TYPE_CHECKING,
    Any,
    Generator,
    Optional,
)

from ._capture import SpanPayloadPolicy
from ._run_clock import NOW_KIND, NOW_NAME, instant, run_clock_for
from ._serialization import deserialize, serialize
from ._telemetry import ContextLogger, get_execution_logger
from .events import Event, EventEmitter, EventEnvelope, is_terminal_event
from .progress import current_execution, drain, progress_payload, reporter_for

if TYPE_CHECKING:
    from ._connected_accounts import BrokerClient
    from .activation import ActivationClient, StepWrites
    from .memoization import MemoizationManager
    from .sandbox import Sandbox


# Task-local storage (NOT global) - each asyncio task gets its own copy
_current_context: contextvars.ContextVar[Optional["Context"]] = contextvars.ContextVar(
    "_current_context", default=None
)
_current_memo_namespace: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "_current_memo_namespace", default=None
)


def _memo_namespace_part(value: str) -> str:
    """Return a compact, stable namespace segment for memo step keys."""
    safe = []
    for char in str(value):
        if char.isalnum() or char in ("_", "-"):
            safe.append(char)
        else:
            safe.append("_")
    return "".join(safe).strip("_")[:80] or "scope"


class _CorrelationFilter(logging.Filter):
    """Inject correlation IDs (run_id, trace_id, span_id) into log records."""

    def __init__(self, runtime_context: Any) -> None:
        super().__init__()
        self.runtime_context = runtime_context

    def filter(self, record: logging.LogRecord) -> bool:
        record.run_id = self.runtime_context.run_id
        if self.runtime_context.trace_id:
            record.trace_id = self.runtime_context.trace_id
        if self.runtime_context.span_id:
            record.span_id = self.runtime_context.span_id
        return True


@dataclass
class LLMRuntimeOptions:
    """Request-scoped LLM execution overrides supplied by the runtime."""

    model: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None

    def has_values(self) -> bool:
        return any(
            value is not None
            for value in (self.model, self.temperature, self.max_tokens, self.top_p)
        )


@dataclass
class RuntimeContext:
    """Runtime-provided execution options available to user code."""

    llm: LLMRuntimeOptions = field(default_factory=LLMRuntimeOptions)
    prompts: dict[str, LLMRuntimeOptions] = field(default_factory=dict)


@dataclass(frozen=True)
class Caller:
    """Who called this run through a hosted MCP server.

    ``ctx.caller`` is set when a tool call on a hosted MCP server started the
    run, and ``None`` otherwise. AGNT5 verifies the caller before the run
    starts; no token or credential is ever exposed here.
    """

    server: str
    """The hosted MCP server that took the call."""
    tool: str
    """The tool that was called."""
    subject: str
    """The verified caller: an AGNT5 user id for OAuth, ``service_key:{id}`` for an API key."""
    auth_method: str
    """How the caller authenticated: ``"oauth"`` or ``"api_key"``."""
    client: str
    """The MCP client: its OAuth client id, or its User-Agent."""


def caller_from_metadata(metadata: Optional[dict[str, Any]]) -> Optional[Caller]:
    """Read the MCP caller from a run's dispatch metadata.

    The runtime stamps ``trigger_type=mcp`` and the ``mcp.*`` keys on a run a
    hosted MCP server starts, and rejects ``mcp.*`` keys from anyone else, so
    a run without ``mcp.server`` has no MCP caller.
    """
    if not metadata or metadata.get("trigger_type") != "mcp":
        return None
    server = metadata.get("mcp.server")
    if not server:
        return None
    return Caller(
        server=str(server),
        tool=str(metadata.get("mcp.tool") or ""),
        subject=str(metadata.get("mcp.subject") or ""),
        auth_method=str(metadata.get("mcp.auth_method") or ""),
        client=str(metadata.get("mcp.client") or ""),
    )


def _parse_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _llm_options_from_mapping(data: dict[str, Any]) -> LLMRuntimeOptions:
    return LLMRuntimeOptions(
        model=str(data["model"]).strip() if data.get("model") else None,
        temperature=_parse_float(data.get("temperature")),
        max_tokens=_parse_int(
            data.get("max_tokens")
            if data.get("max_tokens") is not None
            else data.get("max_output_tokens")
        ),
        top_p=_parse_float(data.get("top_p")),
    )


def runtime_context_from_metadata(metadata: Optional[dict[str, Any]]) -> RuntimeContext:
    """Build public runtime options from dispatch metadata."""
    runtime = RuntimeContext()
    if not metadata:
        return runtime

    llm_data: dict[str, Any] = {}
    raw_llm = metadata.get("agnt5.llm")
    if isinstance(raw_llm, str) and raw_llm.strip():
        try:
            parsed = json.loads(raw_llm)
            if isinstance(parsed, dict):
                llm_data.update(parsed)
        except json.JSONDecodeError:
            pass
    elif isinstance(raw_llm, dict):
        llm_data.update(raw_llm)

    flat_keys = {
        "model": "agnt5.llm.model",
        "temperature": "agnt5.llm.temperature",
        "max_tokens": "agnt5.llm.max_tokens",
        "max_output_tokens": "agnt5.llm.max_output_tokens",
        "top_p": "agnt5.llm.top_p",
    }
    for target, key in flat_keys.items():
        if key in metadata:
            llm_data[target] = metadata[key]

    runtime.llm = _llm_options_from_mapping(llm_data)

    raw_prompts = metadata.get("agnt5.prompts")
    prompts_data: dict[str, Any] = {}
    if isinstance(raw_prompts, str) and raw_prompts.strip():
        try:
            parsed = json.loads(raw_prompts)
            if isinstance(parsed, dict):
                prompts_data.update(parsed)
        except json.JSONDecodeError:
            pass
    elif isinstance(raw_prompts, dict):
        prompts_data.update(raw_prompts)

    for prompt_id, prompt_data in prompts_data.items():
        if not isinstance(prompt_data, dict):
            continue
        llm_override = prompt_data.get("llm", prompt_data)
        if isinstance(llm_override, dict):
            runtime.prompts[str(prompt_id)] = _llm_options_from_mapping(llm_override)
    return runtime


class Context:
    """Base context providing logging, event emission, and execution metadata.

    Extended by FunctionContext, WorkflowContext, and AgentContext.
    """

    def __init__(
        self,
        run_id: str,
        correlation_id: str,
        parent_correlation_id: str,
        attempt: int = 0,
        runtime_context: Optional[Any] = None,
        session_id: Optional[str] = None,
        enable_memoization: bool = False,
        is_streaming: bool = False,
        worker: Optional[Any] = None,
        trace_metadata: Optional[dict[str, str]] = None,
        memo_namespace: Optional[str] = None,
    ) -> None:
        self._run_id = run_id
        self._attempt = attempt
        self._runtime_context = runtime_context
        self._session_id = session_id
        self._is_streaming = is_streaming
        self._worker = worker
        self._trace_metadata = trace_metadata
        parent = _current_context.get()
        self._span_payload_policy = (
            getattr(parent, "_span_payload_policy", None) or SpanPayloadPolicy()
        )
        self.runtime = runtime_context_from_metadata(trace_metadata)

        # Correlation tracking for event hierarchy (required, never null)
        self._correlation_id: str = correlation_id
        self._parent_correlation_id: str = parent_correlation_id
        self._component_name: Optional[str] = None
        self._memo_namespace = memo_namespace or ""
        self._memo_child_sequences: dict[str, int] = {}
        self._activation_sequences: dict[tuple[str, str], int] = {}

        self._emitter: Optional[EventEmitter] = None
        self._sandbox: Optional["Sandbox"] = None
        # ctx.progress sends from the loop the run executes on, also when a
        # sync handler reports from its worker thread.
        try:
            self._progress_loop: Optional[asyncio.AbstractEventLoop] = asyncio.get_running_loop()
        except RuntimeError:
            self._progress_loop = None
        # The dispatch this context belongs to: its contexts share a
        # reporter, which closes for good when the dispatch ends.
        self._progress_execution = current_execution()
        self._run_clock = run_clock_for(run_id, trace_metadata, parent)

        if enable_memoization:
            from .memoization import MemoizationManager

            self._memo: Optional["MemoizationManager"] = MemoizationManager(self)
        else:
            self._memo = None

        base_logger = get_execution_logger()
        logger_extra: dict[str, Any] = {
            "run_id": run_id,
            "_agnt5_context_ref": weakref.ref(self),
        }
        if runtime_context:
            if runtime_context.trace_id:
                logger_extra["trace_id"] = runtime_context.trace_id
            if runtime_context.span_id:
                logger_extra["span_id"] = runtime_context.span_id
        self._logger = ContextLogger(base_logger, logger_extra)

    @property
    def run_id(self) -> str:
        """Unique execution identifier."""
        return self._run_id

    @property
    def attempt(self) -> int:
        """Current retry attempt (0-indexed)."""
        return self._attempt

    @property
    def metadata(self) -> dict[str, str]:
        """Runtime dispatch metadata for this invocation."""
        return dict(self._trace_metadata or {})

    @property
    def caller(self) -> Optional[Caller]:
        """Who called this run through a hosted MCP server, or ``None`` when
        the run wasn't started by an MCP tool call."""
        return caller_from_metadata(self._trace_metadata)

    def progress(
        self,
        progress: float,
        total: Optional[float] = None,
        message: Optional[str] = None,
    ) -> None:
        """Report how far this run has got.

        ``progress`` is how far, out of ``total`` when you know it (a
        positive number); ``message`` says what is happening now::

            for i, doc in enumerate(docs, start=1):
                await embed(doc)
                ctx.progress(i, total=len(docs), message=f"Embedded {doc.name}")

        Studio and ``get_run`` show the latest report, the AGNT5 run card
        draws a bar when ``total`` is known, and an MCP client that asked
        for progress on the tool call hears each report as
        ``notifications/progress``.

        Call it as often as you like: it never blocks, and each run writes
        at most one report a second, always the latest, however many
        contexts (workflow, ``ctx.step`` children, agents) report for it.
        When the run completes or fails, the latest report is written before
        the record that ends it; a cancelled execution writes nothing more. Progress never goes backwards, as
        MCP requires: a report below the last one is dropped, and one with
        the same figure is sent only when its message or total changed. The
        SDK applies that within one execution; across executions of the same
        run (a retry, a resumed workflow) the MCP edge and ``get_run`` ignore
        a report below the run's last figure. Reports never feed back into
        the run, so replaying a workflow can't change what it does. Locally,
        without a worker, a report goes nowhere.

        Raises ``TypeError`` for a ``progress`` or ``total`` that isn't a
        number or a ``message`` that isn't a string, and ``ValueError`` for
        a value that isn't finite or a ``total`` that isn't positive.
        """
        payload = progress_payload(progress, total, message)
        if self._worker is None:
            return
        reporter = reporter_for(
            self._run_id, _send_progress, self._progress_loop, self._progress_execution
        )
        # Where the report sits in the event tree, as of this call.
        source = (
            self,
            # An agent context names its agent only in _agent_name.
            self._component_name or getattr(self, "_agent_name", None) or "",
            self._correlation_id,
            self._parent_correlation_id,
        )
        reporter.report(payload, source)

    async def now(self) -> datetime:
        """The run's current time, in UTC to the millisecond.

        The read is recorded like a step, so a retry or a replay of the run
        returns the same time instead of a new one::

            opened_at = await ctx.now()
            due_at = opened_at + timedelta(days=1)

        Within a run it never returns a time earlier than one it returned
        before. ``datetime.now()`` reads the machine's clock and isn't
        recorded.

        Like an unnamed step, a read is known by its position in the run:
        call this before starting parallel branches, not inside them.

        In code run without a worker, such as a unit test, it is the
        machine's time and isn't recorded.

        Raises ``ActivationError`` when the time can't be recorded.
        """
        if self._run_clock.caller is not None:
            return await self._run_clock.caller.now()
        client = getattr(self, "_activation_client", None)
        if client is None:
            from .activation import refuse_unrecorded_steps

            refuse_unrecorded_steps(self._trace_metadata)
            if (self._trace_metadata or {}).get("durable_activation_v1") == "true":
                from .exceptions import ActivationError, ActivationErrorCode

                raise ActivationError(
                    ActivationErrorCode.DURABILITY_UNAVAILABLE,
                    "runtime negotiated durable_activation_v1 but no activation client is available",
                )
            return instant(self._run_clock.read())
        return instant(await self._recorded_now(client))

    async def _recorded_now(self, client: "ActivationClient") -> int:
        from .activation import (
            ActivationKind,
            ActivationRecoveryPolicy,
            activation_request_from_context,
            next_activation_ordinal,
        )

        clock = self._run_clock
        namespace = f"{NOW_KIND}:{NOW_NAME}"
        # Inside a step the count is the step attempt's own: a retried step
        # reads its first times again, and a replayed one, which skips its
        # body, doesn't shift the reads after it.
        ordinal = next_activation_ordinal(namespace)
        if ordinal is None:
            ordinal = clock.next_ordinal()
        request = activation_request_from_context(
            self,
            kind=ActivationKind.STEP,
            stable_key=f"{namespace}:{ordinal}",
            input_value=None,
            recovery_policy=ActivationRecoveryPolicy.DURABLE_STEPS,
            display_name=NOW_KIND,
        )

        async def read() -> str:
            # Text, because nanoseconds don't fit every language's number.
            return str(clock.read())

        recorded, _receipt = await client.run(
            request,
            read,
            encode_output=serialize,
            decode_output=deserialize,
            latency_ms=lambda: 0,
            step_writes=self._now_step_writes(),
        )
        ns = int(recorded)
        clock.observe(ns)
        return ns

    def _now_step_writes(self) -> Optional["StepWrites"]:
        """Step-write bookkeeping for a read, on contexts whose steps have it."""
        return None

    async def _end_progress(self, event: Event) -> None:
        """Write the waiting report, and keep the run's reads of durable
        state, before the record that finishes the run."""
        if is_terminal_event(event.event_type):
            await drain(self._run_id, self._progress_execution)
            from .state import keep_pending_reads

            await keep_pending_reads(self._run_id)

    @property
    def activation(self):
        """Current durable activation, including its downstream idempotency key."""

        from .activation import current_activation

        return current_activation()

    def allocate_activation_key(self, kind: str, name: str) -> str:
        """Allocate a deterministic sequential key for compatibility call paths."""

        from ._questions import note_call
        from .activation import next_activation_ordinal
        from .step import in_declared_step

        namespace = f"{kind}:{name}"
        scoped_ordinal = next_activation_ordinal(namespace) if in_declared_step() else None
        if scoped_ordinal is not None:
            return f"{namespace}:{scoped_ordinal}"
        active = self.activation
        parent_id = (
            active.activation_id
            if active is not None
            else (self._trace_metadata or {}).get("parent_activation_id", "")
        )
        # Replayed durable parents skip their children, so their allocations must
        # not shift keys under another parent. Keep the wire key unchanged.
        counter_key = (parent_id, namespace)
        ordinal = self._activation_sequences.get(counter_key, 0)
        self._activation_sequences[counter_key] = ordinal + 1
        if active is not None and kind in ("model", "tool", "child"):
            note_call(f"{parent_id}/{namespace}", ordinal)
        return f"{namespace}:{ordinal}"

    @property
    def logger(self) -> ContextLogger:
        """Logger with correlation IDs. Supports keyword args as log attributes."""
        return self._logger

    def http(self, label: str) -> "BrokerClient":
        """(Preview) A client for a connected account the running tool names.

        The request goes through AGNT5's credential broker, which adds the
        account's key, so the worker never holds it.

        Args:
            label: The account's label, declared in the agent's ``accounts``
                and the tool's.

        Raises:
            ConfigurationError: No agent declares the label, the worker doesn't
                list the agent that does, the running tool doesn't name the
                label, or no tool is running.

        Example:
            ```python
            @tool(accounts=["whatsapp"])
            async def send(ctx: Context, to: str, text: str) -> dict:
                response = await ctx.http("whatsapp").post("/v21.0/1055/messages", json={...})
                return response.json()
            ```
        """
        from ._connected_accounts import client_for

        return client_for(label, self._run_id)

    @property
    def sandbox(self) -> Optional["Sandbox"]:
        """Sandbox for code execution and workspace file operations.

        Available when a sandbox is configured on the worker or passed explicitly.
        Returns None if no sandbox is configured.
        """
        return self._sandbox

    @sandbox.setter
    def sandbox(self, value: Optional["Sandbox"]) -> None:
        self._sandbox = value

    @property
    def session_id(self) -> Optional[str]:
        """Session identifier for multi-turn conversations."""
        return self._session_id

    @property
    def correlation_id(self) -> str:
        """Current correlation ID for event hierarchy."""
        return self._correlation_id

    @correlation_id.setter
    def correlation_id(self, value: str) -> None:
        """Set the current correlation ID."""
        self._correlation_id = value

    @property
    def parent_correlation_id(self) -> str:
        """Parent correlation ID for event hierarchy."""
        return self._parent_correlation_id

    @parent_correlation_id.setter
    def parent_correlation_id(self, value: str) -> None:
        """Set the parent correlation ID."""
        self._parent_correlation_id = value

    @property
    def component_name(self) -> Optional[str]:
        """Component name for events."""
        return self._component_name

    @component_name.setter
    def component_name(self, value: str) -> None:
        """Set the component name."""
        self._component_name = value

    def _get_emitter(self) -> EventEmitter:
        """Get or create the event emitter (lazy initialization)."""
        if self._emitter is None:
            # Pass trace metadata, execution authority, and project/deployment
            # IDs as base_metadata so every checkpoint event carries them back
            # to the engine. The runtime validates the lease fields before it
            # accepts worker-authored lifecycle mutations.
            # The current engine cache key is still (tenant_id, run_id), where
            # tenant_id is a legacy alias for project identity on worker/runtime
            # paths. Events must therefore preserve the same value stamped on
            # run.queued during the migration window.
            trace_base = {}
            if self._trace_metadata:
                for key in (
                    "traceparent",
                    "tracestate",
                    "experiment_id",
                    "tenant_id",
                    "deployment_id",
                    "attempt",
                    "max_attempts",
                    "component_name",
                    "component_type",
                    "dispatch_mode",
                    "worker_id",
                    "worker_session_id",
                    "lease_id",
                    "lease_attempt",
                    "assignment_commit_offset",
                ):
                    if key in self._trace_metadata:
                        trace_base[key] = self._trace_metadata[key]
            # The runtime stamps pull_completion_lifecycle_v1 on a dispatch
            # whose lifecycle records may ride inside CompleteJob. Streaming
            # runs keep per-event delivery so SSE viewers see boundaries live.
            defer_lifecycle = (
                not self._is_streaming
                and bool(self._trace_metadata)
                and self._trace_metadata.get("pull_completion_lifecycle_v1") == "true"
            )
            self._emitter = EventEmitter(
                run_id=self._run_id,
                base_metadata=trace_base or None,
                defer_lifecycle=defer_lifecycle,
                execution=self._progress_execution,
            )
            if self._worker is not None:
                self._emitter.set_worker(self._worker)
                logging.getLogger(__name__).debug(
                    f"[Context._get_emitter] EventEmitter created with worker for run_id={self._run_id}"
                )
            else:
                logging.getLogger(__name__).warning(
                    f"[Context._get_emitter] EventEmitter created WITHOUT worker for run_id={self._run_id}"
                )
        return self._emitter

    def emit(self, event: Event) -> EventEnvelope:
        """Emit a typed event.

        The event already contains correlation_id and parent_correlation_id.
        """
        emitter = self._get_emitter()
        return emitter.emit(event)

    def emit_observed(self, event: Event) -> EventEnvelope:
        """Queue a best-effort observational event without a durability wait."""
        emitter = self._get_emitter()
        emit_observed = getattr(emitter, "emit_observed", None)
        if emit_observed is not None:
            return emit_observed(event)
        return emitter.emit(event)

    async def emit_async(self, event: Event) -> EventEnvelope:
        """Emit a typed event asynchronously.

        Checkpoint gRPC runs on the tokio runtime natively, avoiding thread pool overhead.
        """
        await self._end_progress(event)
        emitter = self._get_emitter()
        return await emitter.emit_async(event)

    async def _emit_checkpoint_async(self, event: Event) -> EventEnvelope:
        """Await a required checkpoint without blocking the event-loop thread."""
        await self._end_progress(event)
        return await self._get_emitter()._emit_checkpoint_async(event)

    async def emit_observed_async(self, event: Event) -> EventEnvelope:
        """Async-callable best-effort observational emission."""
        emitter = self._get_emitter()
        emit_observed_async = getattr(emitter, "emit_observed_async", None)
        if emit_observed_async is not None:
            return await emit_observed_async(event)
        return await emitter.emit_async(event)

    async def emit_batch_async(self, events: list) -> None:
        """Emit multiple events in a single AppendBatch RPC.

        Reduces gRPC overhead by batching non-terminal events (e.g., started events).
        """
        emitter = self._get_emitter()
        await emitter.emit_batch_async(events)

    @contextmanager
    def as_parent(self) -> Generator[None, None, None]:
        """Set this context's correlation_id as parent for nested component events."""
        old_parent = self._parent_correlation_id
        self._parent_correlation_id = self._correlation_id
        try:
            yield
        finally:
            self._parent_correlation_id = old_parent

    def current_memo_namespace(self) -> str:
        """Return the active memo namespace for this task."""
        override = _current_memo_namespace.get()
        if override and (
            not self._memo_namespace
            or override == self._memo_namespace
            or override.startswith(f"{self._memo_namespace}.")
        ):
            return override
        return self._memo_namespace or override or ""

    def allocate_memo_child_scope(self, kind: str, name: str) -> str:
        """
        Allocate a deterministic child namespace below the current memo scope.

        The sequence number keeps repeated sibling calls from sharing keys
        while remaining stable for a replay that follows the same execution
        order.
        """
        base = self.current_memo_namespace()
        kind_part = _memo_namespace_part(kind)
        name_part = _memo_namespace_part(name)
        counter_key = f"{base}\0{kind_part}\0{name_part}"
        seq = self._memo_child_sequences.get(counter_key, 0)
        self._memo_child_sequences[counter_key] = seq + 1
        child = f"{kind_part}.{name_part}.{seq}"
        return f"{base}.{child}" if base else child

    @contextmanager
    def memo_child_scope(self, kind: str, name: str) -> Generator[str, None, None]:
        """Temporarily set a deterministic child memo namespace for this task."""
        namespace = self.allocate_memo_child_scope(kind, name)
        token = _current_memo_namespace.set(namespace)
        try:
            yield namespace
        finally:
            _current_memo_namespace.reset(token)

    def get_event_context(self) -> dict[str, str]:
        """Get correlation_id and parent_correlation_id for event hierarchy."""
        return {
            "correlation_id": self._correlation_id,
            "parent_correlation_id": self._parent_correlation_id,
        }

    def get_event_metadata(self) -> dict[str, str]:
        """Get metadata fields for events. Subclasses can override."""
        meta: dict[str, str] = {}
        if self._component_name:
            meta["name"] = self._component_name
        return meta

    def set_as_parent(self, correlation_id: str) -> str:
        """Set correlation_id as parent. Returns previous parent for restoration."""
        original_parent = self._parent_correlation_id
        self._correlation_id = correlation_id
        self._parent_correlation_id = correlation_id
        return original_parent

    def restore_parent(self, original_parent: str) -> None:
        """Restore the parent correlation ID to a previous value."""
        self._parent_correlation_id = original_parent


async def _send_progress(payload: dict[str, Any], source: Any) -> None:
    from .events import ProgressUpdate

    ctx, name, correlation_id, parent_correlation_id = source
    event = ProgressUpdate(
        name=name,
        correlation_id=correlation_id,
        parent_correlation_id=parent_correlation_id,
        progress=payload["progress"],
        total=payload.get("total"),
        message=payload.get("message"),
    )
    await ctx._get_emitter().emit_now_async(event)


def get_current_context() -> Optional[Context]:
    """Get the current execution context from task-local storage."""
    return _current_context.get()


def set_current_context(ctx: Context) -> contextvars.Token:
    """Set the current context. Returns token for reset via _current_context.reset(token)."""
    return _current_context.set(ctx)
