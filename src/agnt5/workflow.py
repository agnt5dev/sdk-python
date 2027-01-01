"""Workflow component implementation for AGNT5 SDK."""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import sys
import time
import uuid
import warnings
from contextlib import nullcontext
from contextvars import ContextVar
from datetime import datetime
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Dict,
    Iterator,
    List,
    NoReturn,
    Optional,
    Sequence,
    TypeVar,
    Union,
    cast,
)

from ._capture import SpanPayloadPolicy
from ._ids import generate_cid
from ._questions import Questions, inside
from ._run_clock import NOW_KIND, NOW_NAME, instant
from ._schema_utils import extract_function_metadata, extract_function_schemas
from ._serialization import serialize_to_str
from ._state_adapter import StateInterface, _get_state_adapter
from ._step_identity import SavedSteps, StepCall
from ._step_numbers import (
    INNER_STEPS,
    STEP_NUMBERING,
    StepNumbers,
    StepPlace,
    inner_sleep_name,
    inner_step_key,
)
from ._step_state import THROUGH
from ._telemetry import setup_module_logger
from ._threads import run_in_thread
from .activation import RESUME_STATE_BY_REFERENCE_V1
from .context import Context, get_current_context, set_current_context
from .function import FunctionContext
from .types import HandlerFunc, TriggerSpec, WorkflowConfig

if TYPE_CHECKING:
    from ._step_state import StepStateLog
    from .activation import Enclosing, StepWrites

logger = setup_module_logger(__name__)

T = TypeVar("T")
_STEP_ARGUMENT_UNSET = object()

# A dispatch carrying one of these continues a paused run: an answer, a signal
# or approval resume, or a fired durable timer.
_RESUME_DISPATCH_KEYS = ("user_response", "agnt5_resume_source_id", "timer_key")


def resume_state_by_reference(metadata: Optional[Dict[str, str]]) -> bool:
    """Whether a dispatch's session negotiated resume state by reference."""
    return (metadata or {}).get(RESUME_STATE_BY_REFERENCE_V1) == "true"


def is_resume_dispatch(metadata: Optional[Dict[str, str]]) -> bool:
    """Whether a dispatch continues a paused run rather than starting one."""
    return any(key in (metadata or {}) for key in _RESUME_DISPATCH_KEYS)


def _removed_batch_method(name: str) -> AttributeError:
    return AttributeError(
        f"WorkflowContext.{name}() was removed: ctx.{name}() never worked. "
        "Run each item as its own step with a stable key and await them together: "
        'results = await asyncio.gather(*(ctx.step(fn, **item, key=f"item-{i}") '
        "for i, item in enumerate(items))), or pass the same steps to ctx.parallel(...)."
    )


class _TaskLocalStepEventStack:
    """Copy-on-write step hierarchy isolated by the current async context."""

    def __init__(self) -> None:
        self._values: ContextVar[tuple[str, ...]] = ContextVar(
            f"agnt5_step_event_stack_{id(self)}", default=()
        )

    def append(self, event_id: str) -> None:
        self._values.set((*self._values.get(), event_id))

    def pop(self) -> str:
        values = self._values.get()
        if not values:
            raise IndexError("pop from empty step event stack")
        self._values.set(values[:-1])
        return values[-1]

    def __bool__(self) -> bool:
        return bool(self._values.get())

    def __getitem__(self, index: int) -> str:
        return self._values.get()[index]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values.get())

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _TaskLocalStepEventStack):
            return self._values.get() == other._values.get()
        if isinstance(other, (list, tuple)):
            return self._values.get() == tuple(other)
        return False


# Global workflow registry
_WORKFLOW_REGISTRY: Dict[str, WorkflowConfig] = {}


class WorkflowContext(Context):
    """
    Context for durable workflows.

    Extends base Context with:
    - State management via WorkflowEntity.state
    - Step tracking and replay
    - Orchestration (task, parallel, gather)
    - Checkpointing (step)
    - Memory scoping (session_id, user_id for multi-level memory)

    WorkflowContext delegates state to the underlying WorkflowEntity,
    which provides durability and state change tracking for AI workflows.

    Memory Scoping:
    - run_id: Unique workflow run identifier
    - session_id: For multi-turn conversations (optional)
    - user_id: For user-scoped long-term memory (optional)
    These identifiers enable agents to automatically select the appropriate
    memory scope (run/session/user) via context propagation.
    """

    def __init__(
        self,
        workflow_entity: "WorkflowEntity",  # Forward reference
        run_id: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        attempt: int = 0,
        runtime_context: Optional[Any] = None,
        checkpoint_client: Optional[Any] = None,
        activation_client: Optional[Any] = None,
        is_streaming: bool = False,
        worker: Optional[Any] = None,
        correlation_id: Optional[str] = None,
        parent_correlation_id: Optional[str] = None,
        trace_metadata: Optional[dict[str, str]] = None,
        span_payload_policy: Optional[SpanPayloadPolicy] = None,
    ) -> None:
        """
        Initialize workflow context.

        Args:
            workflow_entity: WorkflowEntity instance managing workflow state
            run_id: Unique workflow run identifier
            session_id: Session identifier for multi-turn conversations (default: run_id)
            user_id: User identifier for user-scoped memory (optional)
            attempt: Retry attempt number (0-indexed)
            runtime_context: RuntimeContext for trace correlation
            checkpoint_client: Optional CheckpointClient for legacy platform-side memoization
            activation_client: Optional durable-activation client negotiated by the worker
            is_streaming: Whether this is a streaming request (for real-time SSE log delivery)
            worker: PyWorker instance for event queueing
            correlation_id: Unique identifier for this workflow execution
            parent_correlation_id: Parent's correlation ID for event hierarchy
        """
        super().__init__(
            run_id=run_id,
            correlation_id=correlation_id or generate_cid(),
            parent_correlation_id=parent_correlation_id or "",
            attempt=attempt,
            runtime_context=runtime_context,
            session_id=session_id,
            is_streaming=is_streaming,
            worker=worker,
            trace_metadata=trace_metadata,
        )
        self._is_streaming = is_streaming
        self._span_payload_policy = span_payload_policy or self._span_payload_policy
        self._workflow_entity = workflow_entity
        self._saved_steps = SavedSteps(
            lambda: workflow_entity._completed_steps,
            lambda key, value: workflow_entity.record_step_completion(
                key, "checkpoint", None, value
            ),
        )
        # Whether the first pause of a name was saved by a version that knew a
        # pause by its name alone. A second one waits for the answer.
        self._old_pauses: Dict[str, asyncio.Future[bool]] = {}
        self._step_counter: int = 0  # The workflow's own steps and pauses
        # The same with the steps inside others, as earlier versions counted.
        self._old_step_counter: int = 0
        self._step_numbers = StepNumbers(trace_metadata)
        self._questions = Questions(
            workflow_entity,
            trace_metadata,
            self._step_numbers,
            durable=activation_client is not None,
        )
        self._sequence_number: int = 0  # Global sequence for checkpoints
        self._checkpoint_client = checkpoint_client
        self._activation_client = activation_client
        # Which steps this invocation recorded with one write each, when its
        # dispatch may: set on the first such step.
        self._step_writes: Optional[Any] = None
        self._delta_sequence: int = (
            0  # Sequence for delta events (separate from checkpoint sequence)
        )

        # Memory scoping identifiers (use private attrs since properties are read-only)
        self._session_id = session_id or run_id  # Default: session = run (ephemeral)
        self._user_id = user_id  # Optional: user-scoped memory

        # Step hierarchy tracking - for nested step visualization
        # Stack of event IDs for currently executing steps
        self._step_event_stack = _TaskLocalStepEventStack()

        # Workflow-specific metadata for events (set by worker during execution)
        self._workflow_name: Optional[str] = None
        self._is_replay: bool = False

    @property
    def _resume_state_by_reference(self) -> bool:
        """Whether this run's session negotiated resume state by reference."""
        return resume_state_by_reference(self._trace_metadata)

    async def now(self) -> datetime:
        durable = (self._trace_metadata or {}).get("durable_activation_v1") == "true"
        in_worker = self._worker is not None or self._checkpoint_client is not None
        if durable or self._activation_client is not None or not in_worker:
            return await super().now()
        from .activation import refuse_unrecorded_steps

        refuse_unrecorded_steps(self._trace_metadata)
        # A runtime without durable activations records steps by name, so the
        # name says which read this is and which step it is inside.
        scope = self.current_memo_namespace()
        name = f"{NOW_KIND}:{NOW_NAME}:{self._run_clock.next_ordinal(scope)}"
        name = f"{scope}/{name}" if scope else name

        async def read() -> str:
            return str(self._run_clock.read())

        ns = int(await self._checkpoint_under_key(name, StepCall(name, 0), name, read))
        self._run_clock.observe(ns)
        return instant(ns)

    now.__doc__ = Context.now.__doc__

    def _now_step_writes(self) -> Optional["StepWrites"]:
        from .workflow_activation import _step_writes

        return _step_writes(self)

    def _next_step_ordinal(self, *, parent_scoped: bool = False) -> int:
        from .activation import next_activation_ordinal
        from .step import in_declared_step

        nested = next_activation_ordinal("workflow.step") if parent_scoped or in_declared_step() else None
        if nested is not None:
            return nested
        ordinal = self._step_counter
        self._step_counter += 1
        self._old_step_counter += 1
        return ordinal

    def _enclosing_step(self) -> Optional["Enclosing"]:
        """What a step called now is inside, or None for the workflow's own."""
        from .activation import current_enclosing

        return current_enclosing() if self._activation_client is not None else None

    def _place_declared_step(self, name: str, key: Optional[str] = None) -> StepPlace:
        """Number a ``@step``, or any step inside one: within the step it is in."""
        from .activation import stable_step_key

        ordinal = self._next_step_ordinal(parent_scoped=True)
        outer = self._enclosing_step()
        if outer is None:
            return self._place_own_step(name, key, ordinal)
        return StepPlace(
            name, stable_step_key(name, ordinal, key), ordinal, outer, outer.activation_id
        )

    def _place_step(self, name: str, key: Optional[str] = None) -> StepPlace:
        """Number a step that isn't declared with ``@step``."""
        from .activation import next_activation_ordinal, stable_step_key
        from .step import in_declared_step

        if in_declared_step():
            return self._place_declared_step(name, key)
        outer = self._enclosing_step()
        if outer is None:
            return self._place_own_step(name, key, self._next_step_ordinal())
        old_ordinal = self._old_step_counter
        self._old_step_counter += 1
        # By name, so that a step of another name that is tried again and
        # finishes this time doesn't move it.
        ordinal = next_activation_ordinal(f"{INNER_STEPS}:{name}") or 0
        if key is not None:
            # A key was never a number, so it stays what it was: one step in
            # the whole run.
            return StepPlace(name, stable_step_key(name, ordinal, key), ordinal, outer)
        return StepPlace(
            name,
            inner_step_key(name, outer.identity, ordinal),
            ordinal,
            outer,
            outer.identity,
            old_ordinal=old_ordinal,
        )

    def _place_own_step(self, name: str, key: Optional[str], ordinal: int) -> StepPlace:
        """Number one of the workflow's own steps."""
        from .activation import stable_step_key

        numbers = self._step_numbers
        step_key = stable_step_key(name, ordinal, key)
        if step_key in numbers.reused:
            # The result under this key is an inner step's.
            numbers.stop(name)
        return StepPlace(name, step_key, ordinal, may_have_moved=key is None)

    def _unnamed_sleep(self) -> str:
        """Name a pause without a name by its place."""
        from .activation import next_activation_ordinal

        outer = self._enclosing_step()
        if outer is None:
            return f"sleep_{self._next_step_ordinal()}"
        old_name = f"sleep_{self._old_step_counter}"
        self._old_step_counter += 1
        if self._step_numbers.old_run and (
            (self._trace_metadata or {}).get("timer_key") == f"sleep:{old_name}"
            or self._workflow_entity.has_completed_step(f"sleep:{old_name}")
        ):
            return old_name
        return inner_sleep_name(outer.identity, next_activation_ordinal(INNER_STEPS) or 0)

    def get_event_metadata(self) -> Dict[str, str]:
        """Get workflow-specific metadata for events.

        Extends base Context metadata with:
        - workflow_name: Name of the workflow being executed
        - session_id: Session identifier for multi-turn conversations
        - is_replay: Whether this is a replay from cached steps
        """
        meta = super().get_event_metadata()
        if self._workflow_name:
            meta["workflow_name"] = self._workflow_name
        if self._session_id:
            meta["session_id"] = self._session_id
        meta["is_replay"] = str(self._is_replay).lower()
        return meta

    # === State Management ===

    async def _forward_delta(
        self,
        event_type: str,
        output_data: str,
        content_index: int = 0,
        source_timestamp_ns: int = 0,
    ) -> None:
        """
        Forward a streaming delta event from a nested component.

        Used by step executors to forward events from streaming agents/functions
        to the client via the unified event queue.

        Args:
            event_type: Event type (e.g., "agent.started", "lm.message.delta")
            output_data: JSON-serialized event data
            content_index: Content index for parallel events (default: 0)
            source_timestamp_ns: Nanosecond timestamp when event was created (default: 0, will be generated if not provided)
        """
        import json

        from .events import ComponentType, Delta, OperationType

        try:
            # Parse output_data if it's a JSON string
            data = json.loads(output_data) if isinstance(output_data, str) else output_data
        except json.JSONDecodeError:
            data = {"raw": output_data}

        # Create Delta event for forwarding
        delta_event = Delta(
            name=self._workflow_name or "workflow",
            correlation_id=self._correlation_id,
            parent_correlation_id=self._parent_correlation_id,
            component_type=ComponentType.WORKFLOW,
            operation=OperationType.OUTPUT,
            content=data,
            index=content_index,
        )
        # Preserve original event_type from nested component
        object.__setattr__(delta_event, "event_type", event_type)
        await self._emit_checkpoint_async(delta_event)
        self._delta_sequence += 1

    async def _consume_streaming_result(self, async_gen: Any, step_name: str) -> Any:
        """
        Consume an async generator while forwarding streaming events to the client.

        This method handles streaming from nested agents and functions within
        workflow steps. Events are forwarded via the delta queue while the
        final result is collected and returned for the next step.

        For agents, the final output is extracted from the agent.completed event.
        For functions, the last yielded value (or collected output) is returned.

        Args:
            async_gen: Async generator yielding Event objects or raw values
            step_name: Name of the current step (for logging)

        Returns:
            The final result to pass to the next step:
            - For agents: The output from agent.completed event
            - For functions: The last yielded value or collected output
        """
        from .agent.events import (
            AgentCompleted,
            AgentFailed,
            AgentStarted,
            ToolCallCompleted,
            ToolCallFailed,
            ToolCallStarted,
        )
        from .events import Event
        from .lm.events import LMFailed

        final_result = None
        collected_output = []  # For streaming functions that yield chunks

        async for item in async_gen:
            if isinstance(item, Event):
                if isinstance(item, AgentCompleted):
                    output_data_dict = item.output_data or {}
                    final_result = output_data_dict.get("output", "")
                    logger.debug(f"Step '{step_name}': Captured agent output from agent.completed")

                # Agent._run_core() already persists agent/tool lifecycle and
                # LM failure events. Agent.stream() also yields them for local
                # consumers, so forwarding those copies would duplicate journal
                # records. Content-block events are yield-only and must be
                # forwarded here.
                if isinstance(
                    item,
                    (
                        AgentStarted,
                        AgentCompleted,
                        AgentFailed,
                        ToolCallStarted,
                        ToolCallCompleted,
                        ToolCallFailed,
                        LMFailed,
                    ),
                ):
                    continue

                await self._emit_checkpoint_async(item)

            else:
                # Raw value (non-Event) - streaming function output
                # Forward as output.delta and collect for final result
                try:
                    chunk_json = serialize_to_str(item)
                except (TypeError, ValueError):
                    chunk_json = str(item)

                await self._forward_delta(
                    event_type="output.delta",
                    output_data=chunk_json,
                    source_timestamp_ns=time.time_ns(),
                )
                collected_output.append(item)

        # Determine final result
        if final_result is not None:
            # Agent result was captured from agent.completed event
            return final_result
        elif collected_output:
            # Streaming function - return collected chunks
            # If single item, return it directly; otherwise return list
            if len(collected_output) == 1:
                return collected_output[0]
            return collected_output
        else:
            # Empty generator
            return None

    @property
    def state(self):
        """
        Delegate to WorkflowEntity.state for durable state management.

        Returns:
            WorkflowState instance from the workflow entity

        Example:
            ctx.state.set("status", "processing")
            status = ctx.state.get("status")
        """
        state = self._workflow_entity.state
        # Pass checkpoint callback to state for real-time streaming
        if hasattr(state, "_set_emitter"):
            state._set_emitter(self.emit, self.emit_async)
        return state

    def _get_or_create_state_adapter(self):
        """Get the worker-bound state adapter, falling back to standalone mode."""
        if not hasattr(self, "_state_adapter"):
            try:
                self._state_adapter = _get_state_adapter()
            except RuntimeError:
                from ._state_adapter import StateAdapter

                self._state_adapter = StateAdapter()
        return self._state_adapter

    @property
    def session(self):
        """
        Get session context with state property.

        Session-scoped state persists across runs that share the same session_id.

        Example:
            await ctx.session.state.set("topic", "AI")
            topic = await ctx.session.state.get("topic")
        """
        from .state import SessionContext

        if not hasattr(self, "_session_context"):
            self._session_context = SessionContext(
                state_adapter=self._get_or_create_state_adapter(),
                session_id=self._session_id,
            )
        return self._session_context

    @property
    def user(self):
        """
        Get user context with state property.

        Returns None when this workflow was not started with a user_id.
        """
        if not self._user_id:
            return None

        from .state import UserContext

        if not hasattr(self, "_user_context"):
            self._user_context = UserContext(
                state_adapter=self._get_or_create_state_adapter(),
                user_id=self._user_id,
            )
        return self._user_context

    @property
    def memory(self):
        """
        Get unified memory accessor.

        Provides:
        - KV memory: ctx.memory.get/set/delete (session-scoped by default)
        - Scoped KV: ctx.memory.user(), ctx.memory.run(), ctx.memory.global_()
        - Working memory: ctx.memory.working
        - Semantic memory: ctx.memory.semantic (if configured at worker level)

        Returns:
            MemoryAccessor instance

        Example:
            await ctx.memory.set("theme", "dark")
            theme = await ctx.memory.get("theme", "light")
            wm = await ctx.memory.working.get()
        """
        from .memory import MemoryAccessor

        if not hasattr(self, "_memory_accessor"):
            # Get state adapter from worker context
            try:
                adapter = _get_state_adapter()
            except RuntimeError:
                from ._state_adapter import StateAdapter

                adapter = StateAdapter()

            self._memory_accessor = MemoryAccessor(
                state_adapter=adapter,
                session_id=self._session_id,
                user_id=self._user_id,
                run_id=self._run_id,
                semantic_provider=getattr(self, "_semantic_provider", None),
                tenant_id=(self._trace_metadata or {}).get("tenant_id"),
                deployment_id=(self._trace_metadata or {}).get("deployment_id"),
            )

        return self._memory_accessor

    @property
    def conversation(self):
        """
        Get conversation memory for this session.

        Provides message history management:
        - ctx.conversation.add(role, content) — record a message
        - ctx.conversation.get_messages(limit) — load history
        - ctx.conversation.get_as_lm_messages(limit) — history as LM Messages
        - ctx.conversation.clear() — wipe history

        Returns:
            ConversationAccessor instance

        Example:
            await ctx.conversation.add("user", user_input)
            history = await ctx.conversation.get_as_lm_messages(limit=20)
        """
        from .memory import ConversationAccessor

        if not hasattr(self, "_conversation_accessor"):
            try:
                adapter = _get_state_adapter()
            except RuntimeError:
                from ._state_adapter import StateAdapter

                adapter = StateAdapter()

            self._conversation_accessor = ConversationAccessor(
                state_adapter=adapter,
                session_id=self._session_id,
                component_name=self._workflow_entity.key if self._workflow_entity else "",
            )

        return self._conversation_accessor

    # === Orchestration ===

    async def step(
        self,
        name_or_handler: Union[str, Callable, Awaitable[T]],
        func_or_awaitable: Union[Callable[..., Awaitable[T]], Awaitable[T], Any] = _STEP_ARGUMENT_UNSET,
        *args: Any,
        key: Optional[str] = None,
        **kwargs: Any,
    ) -> T:
        """
        Execute a durable step with automatic checkpointing.

        Steps are the primary building block for durable workflows. Results are
        automatically persisted, so if the workflow crashes and restarts, completed
        steps return their cached result without re-executing.

        Pass an ``@step`` handler for one activation with acknowledged admission
        and completion, without additional function lifecycle checkpoints.
        ``@step`` requires runtime durable activation support. Existing
        ``@function`` handlers retain their function checkpoints.

        **Recommended Pattern** - Pass @function directly for clean, type-safe syntax:
        ```python
        result = await ctx.step(process_data, arg1, arg2, kwarg=value)
        ```

        Supports multiple calling patterns:

        1. **Call a @function (recommended - cleanest syntax)**:
           ```python
           result = await ctx.step(process_data, arg1, arg2, kwarg=value)
           ```
           Auto-generates step name from function. Full IDE support, type safety.

        2. **Checkpoint an awaitable with explicit name**:
           ```python
           result = await ctx.step("load_data", fetch_expensive_data())
           ```
           For arbitrary async operations that aren't @functions.

        3. **Checkpoint a callable with explicit name**:
           ```python
           result = await ctx.step("compute", my_function, arg1, arg2)
           ```

        4. **Legacy string-based @function call**:
           ```python
           result = await ctx.step("function_name", input=data)
           ```

        Args:
            name_or_handler: Step name (str), @function reference, or awaitable
            func_or_awaitable: Function/awaitable when name is provided, or first arg
            *args: Additional arguments for the function
            key: Stable key required for reordered, repeated, or concurrent step work
            **kwargs: Keyword arguments for the function

        Returns:
            The step result (cached on replay)

        Example (@function call):
            ```python
            @function
            async def process_data(ctx: FunctionContext, data: list, multiplier: int = 2):
                return [x * multiplier for x in data]

            @workflow
            async def my_workflow(ctx: WorkflowContext):
                result = await ctx.step(process_data, [1, 2, 3], multiplier=3)
                return result
            ```

        Example (checkpoint awaitable):
            ```python
            @workflow
            async def my_workflow(ctx: WorkflowContext):
                # Checkpoint expensive external call
                data = await ctx.step("fetch_api", fetch_from_external_api())
                return data
            ```
        """
        import inspect

        from .step import StepConfig, run_declared_step

        declared = getattr(name_or_handler, "_agnt5_step_config", None)
        if isinstance(declared, StepConfig):
            step_args = (
                args if func_or_awaitable is _STEP_ARGUMENT_UNSET else (func_or_awaitable, *args)
            )
            return await run_declared_step(self, declared, step_args, kwargs, key)

        # Preserve the legacy calling forms, including their optional first arg.
        if func_or_awaitable is _STEP_ARGUMENT_UNSET:
            func_or_awaitable = None

        # Determine which calling pattern is being used
        if callable(name_or_handler) and hasattr(name_or_handler, "_agnt5_config"):
            # Pattern 1: step(handler, *args, **kwargs) - @function call
            return await self._step_function(
                name_or_handler, func_or_awaitable, *args, activation_key=key, **kwargs
            )
        elif isinstance(name_or_handler, str):
            # Check if it's a registered function name (legacy pattern)
            from .function import FunctionRegistry

            if FunctionRegistry.get(name_or_handler) is not None:
                # Pattern 4: Legacy string-based function call
                return await self._step_function(
                    name_or_handler, func_or_awaitable, *args, activation_key=key, **kwargs
                )
            elif func_or_awaitable is not None:
                # Pattern 2/3: step("name", awaitable) or step("name", callable, *args)
                return await self._step_checkpoint(
                    name_or_handler, func_or_awaitable, *args, activation_key=key, **kwargs
                )
            else:
                # String without second arg and not a registered function
                raise ValueError(
                    f"Function '{name_or_handler}' not found in registry. "
                    f"Either register it with @function decorator, or use "
                    f"ctx.step('{name_or_handler}', awaitable) to checkpoint an arbitrary operation."
                )
        elif inspect.iscoroutine(name_or_handler) or inspect.isawaitable(name_or_handler):
            # Awaitable passed directly - auto-generate name
            coro_name = getattr(name_or_handler, "__name__", "awaitable")
            return await self._step_checkpoint(coro_name, name_or_handler, activation_key=key)
        elif callable(name_or_handler):
            # Callable without @function decorator
            raise ValueError(
                f"Function '{name_or_handler.__name__}' is not a registered @function. "
                f"Did you forget to add the @function decorator? "
                f"Or use ctx.step('name', callable) for non-decorated functions."
            )
        else:
            raise ValueError(
                f"step() first argument must be a @function, string name, or awaitable. "
                f"Got: {type(name_or_handler)}"
            )

    async def _step_function(
        self,
        handler: Union[str, Callable],
        first_arg: Any = None,
        *args: Any,
        activation_key: Optional[str] = None,
        **kwargs: Any,
    ) -> Any:
        """
        Internal: Execute a @function as a durable step.

        This handles both function references and legacy string-based calls.
        """
        from .function import FunctionRegistry

        # Reconstruct args tuple (first_arg may have been split out by step())
        if first_arg is not None:
            args = (first_arg,) + args

        # Extract handler name from function reference or use string
        if callable(handler):
            if not hasattr(handler, "_agnt5_config"):
                raise ValueError(
                    f"Function '{handler.__name__}' is not a registered @function. "
                    f"Did you forget to add the @function decorator?"
                )
            # Use registered name (supports @function(name="custom"))
            handler_name = handler._agnt5_config.name
        else:
            handler_name = handler

        # Generate unique step name for lifecycle display and a stable activation key.
        from .activation import refuse_unrecorded_steps

        place = self._place_step(handler_name, activation_key)
        step_name = f"{handler_name}_{place.ordinal}"
        step_key = place.key

        if self._activation_client is not None:
            from .workflow_activation import execute_function_callable, run_durable_step

            input_value = {"args": list(args), "kwargs": kwargs}
            return await run_durable_step(
                self,
                name=step_name,
                step_key=step_key,
                place=place,
                handler_name=handler_name,
                input_value=input_value,
                execute=lambda step_correlation_id: execute_function_callable(
                    self,
                    handler_name,
                    step_name,
                    step_key,
                    step_correlation_id,
                    args,
                    kwargs,
                ),
            )

        refuse_unrecorded_steps(self._trace_metadata)

        # Generate unique event_id for this step (for hierarchy tracking)
        step_event_id = str(uuid.uuid4())

        # An explicit key finds the step wherever it moved to. The versions
        # before ignored it and saved the step under its position.
        saved_name = step_name
        if activation_key is not None:
            by_key = self._saved_steps.saved_with_key(handler_name, activation_key)
            if self._workflow_entity.has_completed_step(
                by_key
            ) or not self._workflow_entity.has_completed_step(step_name):
                saved_name = by_key

        # Its position in the run can't name the questions inside it: that
        # shifts when a step with others inside is skipped.
        work = (
            ("function", self._questions.called(f"function:{handler_name}"))
            if activation_key is None
            else ("function", handler_name, activation_key)
        )

        unkeyed = f"function:{handler_name}" if activation_key is None else ""

        # Check if step already completed (for replay)
        if self._workflow_entity.has_completed_step(saved_name):
            self._questions.skipped(saved_name, unkeyed=unkeyed)
            result = self._workflow_entity.get_completed_step(saved_name)
            self._logger.info(f"🔄 Replaying cached step: {step_name}")
            # Emit a step.completed event with cache_hit metadata so tests can
            # prove replay happened (vs re-execution which emits started+completed)
            from .events import Completed, ComponentType, OperationType

            replay_event = Completed(
                name=step_name,
                correlation_id=generate_cid(),
                parent_correlation_id=self._correlation_id,
                component_type=ComponentType.WORKFLOW,
                operation=OperationType.STEP,
                output_data=result,
                metadata={"cache_hit": "true"},
            )
            await self.emit_async(replay_event)
            return result

        # Use step_event_id as correlation_id for pairing started ↔ completed
        step_correlation_id = generate_cid()

        # Emit workflow.step.started checkpoint
        from .events import ComponentType, OperationType, Started

        step_started = Started(
            name=step_name,
            correlation_id=step_correlation_id,
            parent_correlation_id=self._step_event_stack[-1]
            if self._step_event_stack
            else self._correlation_id,
            component_type=ComponentType.WORKFLOW,
            operation=OperationType.STEP,
            input_data={
                "step_name": step_name,
                "handler_name": handler_name,
                "input": args or kwargs,
            },
            metadata={"name": step_name},
        )
        await self.emit_async(step_started)

        # Push this step's event_id onto the stack for nested calls
        self._step_event_stack.append(step_event_id)

        # Execute function with OpenTelemetry span
        self._logger.info(f"▶️  Executing new step: {step_name}")
        func_config = FunctionRegistry.get(handler_name)
        if func_config is None:
            raise ValueError(f"Function '{handler_name}' not found in registry")

        # Import span creation utility (uses contextvar for async-safe parent-child linking)
        from .tracing import create_span

        # Create span for task execution (contextvar handles parent-child linking)
        with create_span(
            f"workflow.task.{handler_name}",
            "function",
            self._runtime_context,
            {
                "step_name": step_name,
                "handler_name": handler_name,
                "run_id": self.run_id,
                **self._span_payload_policy.attributes("input", {"args": args, "kwargs": kwargs}),
            },
        ) as span:
            # Create FunctionContext for the function execution
            # Use step_correlation_id as parent so function events are nested under the step
            # The correlation_id uniquely identifies this function execution
            func_correlation_id = generate_cid()
            step_memo_namespace = self.allocate_memo_child_scope("step", step_name)
            func_ctx = FunctionContext(
                run_id=self.run_id,  # Pure run ID - correlation_id handles unique identification
                correlation_id=func_correlation_id,
                parent_correlation_id=step_correlation_id,
                runtime_context=self._runtime_context,
                worker=self._worker,
                trace_metadata=self._trace_metadata,
                memo_namespace=step_memo_namespace,
            )
            func_ctx._span_payload_policy = self._span_payload_policy
            # Named like its function.started event (ctx.progress reports too).
            func_ctx._component_name = handler_name

            # Emit function.started event
            # Normalize input for event data
            if len(args) == 1 and isinstance(args[0], dict):
                func_input_data = args[0]
            elif kwargs.get("input") and isinstance(kwargs.get("input"), dict):
                func_input_data = kwargs["input"]
            elif kwargs:
                func_input_data = dict(kwargs)
            else:
                func_input_data = {"args": list(args)} if args else {}
            func_started = Started(
                name=handler_name,
                correlation_id=func_correlation_id,
                parent_correlation_id=step_correlation_id,
                component_type=ComponentType.FUNCTION,
                input_data=func_input_data,
                attempt=0,
            )
            await self.emit_async(func_started)
            func_start_time = time.time_ns()

            context_token = set_current_context(func_ctx)
            try:
                try:
                    from ._workflow_function import call_workflow_function

                    retries = func_config.retries
                    retried = retries is not None and retries.max_attempts > 1
                    with inside(*work, retried=retried, unkeyed=unkeyed):
                        result = await call_workflow_function(
                            self, func_config, func_ctx, step_name, args, kwargs
                        )
                finally:
                    from .context import _current_context

                    _current_context.reset(context_token)

                for key, value in self._span_payload_policy.attributes("output", result).items():
                    span.set_attribute(key, value)

                # Record step completion in WorkflowEntity
                self._workflow_entity.record_step_completion(
                    saved_name, handler_name, args or kwargs, result
                )

                # Emit function.completed event (before workflow.step.completed)
                from .events import Completed

                func_duration_ms = (time.time_ns() - func_start_time) // 1_000_000
                func_completed = Completed(
                    name=handler_name,
                    correlation_id=func_correlation_id,
                    parent_correlation_id=step_correlation_id,
                    component_type=ComponentType.FUNCTION,
                    output_data=result if isinstance(result, dict) else {"result": result},
                    duration_ms=func_duration_ms,
                )
                await self.emit_async(func_completed)

                # Pop this step's event_id from the stack (execution complete)
                if self._step_event_stack:
                    popped_id = self._step_event_stack.pop()
                    if popped_id != step_event_id:
                        self._logger.warning(
                            f"Step event stack mismatch in step(): expected {step_event_id}, got {popped_id}"
                        )

                # Emit workflow.step.completed checkpoint
                step_completed = Completed(
                    name=step_name,
                    correlation_id=step_correlation_id,
                    parent_correlation_id=self._step_event_stack[-1]
                    if self._step_event_stack
                    else self._correlation_id,
                    component_type=ComponentType.WORKFLOW,
                    operation=OperationType.STEP,
                    output_data={
                        "step_name": step_name,
                        "handler_name": handler_name,
                        "result": result,
                    },
                    metadata={"name": step_name},
                )
                await self.emit_async(step_completed)

                return result

            except Exception as e:
                # Emit function.failed event (before workflow.step.failed)
                from .events import Failed

                func_duration_ms = (time.time_ns() - func_start_time) // 1_000_000
                func_failed = Failed(
                    name=handler_name,
                    correlation_id=func_correlation_id,
                    parent_correlation_id=step_correlation_id,
                    component_type=ComponentType.FUNCTION,
                    error_code=type(e).__name__,
                    error_message=str(e),
                    duration_ms=func_duration_ms,
                )
                await self.emit_async(func_failed)

                # Pop this step's event_id from the stack (execution failed)
                if self._step_event_stack:
                    popped_id = self._step_event_stack.pop()
                    if popped_id != step_event_id:
                        self._logger.warning(
                            f"Step event stack mismatch in step() error path: expected {step_event_id}, got {popped_id}"
                        )

                # Emit workflow.step.failed checkpoint
                step_failed = Failed(
                    name=step_name,
                    correlation_id=step_correlation_id,
                    parent_correlation_id=self._step_event_stack[-1]
                    if self._step_event_stack
                    else self._correlation_id,
                    component_type=ComponentType.WORKFLOW,
                    operation=OperationType.STEP,
                    error_code=type(e).__name__,
                    error_message=str(e),
                    metadata={"name": step_name},
                )
                await self.emit_async(step_failed)

                # Record error in span
                span.set_attribute("error", "true")
                span.set_attribute("error.message", str(e))
                span.set_attribute("error.type", type(e).__name__)

                # Re-raise to propagate failure
                raise

    async def parallel(self, *tasks: Awaitable[T]) -> List[T]:
        """
        Run multiple tasks in parallel.

        Args:
            *tasks: Async tasks to run in parallel

        Returns:
            List of results in the same order as tasks

        Example:
            result1, result2 = await ctx.parallel(
                fetch_data(source1),
                fetch_data(source2)
            )
        """
        import asyncio

        return list(await asyncio.gather(*tasks))

    async def gather(self, **tasks: Awaitable[T]) -> Dict[str, T]:
        """
        Run tasks in parallel with named results.

        Args:
            **tasks: Named async tasks to run in parallel

        Returns:
            Dictionary mapping names to results

        Example:
            results = await ctx.gather(
                db=query_database(),
                api=fetch_api()
            )
        """
        import asyncio

        keys = list(tasks.keys())
        values = list(tasks.values())
        results = await asyncio.gather(*values)
        return dict(zip(keys, results))

    # batch() and map() were removed because they never worked. They stay as
    # methods that raise, so a call names the replacement rather than failing
    # with a bare "no attribute" error.
    def batch(self, *args: Any, **kwargs: Any) -> NoReturn:
        """Removed. Run each item with ``ctx.step`` and gather the steps."""
        raise _removed_batch_method("batch")

    def map(self, *args: Any, **kwargs: Any) -> NoReturn:
        """Removed. Run each item with ``ctx.step`` and gather the steps."""
        raise _removed_batch_method("map")

    async def _step_checkpoint(
        self,
        name: str,
        func_or_awaitable: Union[Callable[..., Awaitable[T]], Awaitable[T]],
        *args: Any,
        activation_key: Optional[str] = None,
        **kwargs: Any,
    ) -> T:
        """
        Internal: Checkpoint an arbitrary awaitable or callable for durability.

        If workflow crashes, won't re-execute this step on retry.
        The step result is persisted to the platform for crash recovery.

        When a CheckpointClient is available, this method uses platform-side
        memoization via gRPC. The platform stores step results in the run_steps
        table, enabling replay even after worker crashes.

        Args:
            name: Unique name for this checkpoint (used as step_key for memoization)
            func_or_awaitable: Either an async function or awaitable
            *args: Arguments to pass if func_or_awaitable is callable
            **kwargs: Keyword arguments to pass if func_or_awaitable is callable

        Returns:
            The result of the function/awaitable
        """
        # Generate step key for platform memoization
        place = self._place_step(name, activation_key)
        if self._activation_client is not None:
            # The runtime finds the step by its key. Counting it here would also
            # count it as a pause, when it has a pause's name.
            call = StepCall(name, 0)
        else:
            call = self._saved_steps.next(name, activation_key)
        return await self._checkpoint_under_key(
            name, call, place.key, func_or_awaitable, args, kwargs, place
        )

    async def _checkpoint_under_key(
        self,
        name: str,
        call: StepCall,
        step_key: str,
        func_or_awaitable: Union[Callable[..., Awaitable[T]], Awaitable[T]],
        args: tuple[Any, ...] = (),
        kwargs: Optional[dict[str, Any]] = None,
        place: Optional[StepPlace] = None,
    ) -> T:
        """Checkpoint under a finished key. ``call`` finds the result in the
        steps a pause carries. The callable's own arguments are passed whole,
        so none of their names can clash with these."""
        import inspect
        import json
        import time

        kwargs = kwargs or {}

        if self._activation_client is not None:
            from .workflow_activation import execute_checkpoint_callable, run_durable_step

            input_value = (
                {"args": list(args), "kwargs": kwargs} if callable(func_or_awaitable) else None
            )
            return await run_durable_step(
                self,
                name=name,
                step_key=step_key,
                place=place,
                handler_name="checkpoint",
                input_value=input_value,
                execute=lambda _step_correlation_id: execute_checkpoint_callable(
                    self, name, step_key, func_or_awaitable, args, kwargs
                ),
            )

        from .activation import refuse_unrecorded_steps

        refuse_unrecorded_steps(self._trace_metadata)

        # Generate identifiers for this step and its event correlation.
        step_event_id = str(uuid.uuid4())
        step_correlation_id = generate_cid()
        unkeyed = "" if call.number == "key" else f"step:{name}"

        # Check platform-side memoization first
        if self._checkpoint_client:
            try:
                # Engine cache key is still (tenant_id, run_id). On worker
                # paths that tenant_id is a legacy alias for project identity,
                # so prefer project_id when present and fall back to tenant_id.
                project_or_tenant_id = (self._trace_metadata or {}).get("project_id", "") or (
                    self._trace_metadata or {}
                ).get("tenant_id", "")
                result = await self._checkpoint_client.step_started(
                    project_or_tenant_id,
                    self.run_id,
                    step_key,
                    name,
                    "checkpoint",
                )
                if result.memoized and result.cached_output:
                    # Deserialize cached output
                    cached_value = json.loads(result.cached_output.decode("utf-8"))
                    self._logger.info(f"🔄 Replaying memoized step from platform: {name}")
                    self._questions.skipped(self._saved_steps.key_of(call), unkeyed=unkeyed)
                    # Also record locally for consistency
                    self._saved_steps.save(call, cached_value)
                    return cached_value
            except Exception as e:
                self._logger.warning(
                    f"Platform memoization check failed, falling back to local: {e}"
                )

        # Fall back to local memoization (for backward compatibility)
        try:
            saved, result = self._saved_steps.result(call)
        except Exception:
            # The step failed before, and does so again without running.
            self._questions.skipped()
            raise
        if saved:
            self._questions.skipped(self._saved_steps.key_of(call), unkeyed=unkeyed)
            self._logger.info(f"🔄 Replaying checkpoint from local cache: {name}")
            return result

        # Emit workflow.step.started checkpoint for observability
        from .events import ComponentType, OperationType, Started

        step_started = Started(
            name=name,
            correlation_id=step_correlation_id,
            parent_correlation_id=self._step_event_stack[-1]
            if self._step_event_stack
            else self._correlation_id,
            component_type=ComponentType.WORKFLOW,
            operation=OperationType.STEP,
            input_data={"step_name": name, "handler_name": "checkpoint"},
            metadata={"name": name},
        )
        await self.emit_async(step_started)

        # Push this step's event_id onto the stack for nested calls
        self._step_event_stack.append(step_event_id)

        start_time = time.time()
        try:
            # Execute and checkpoint
            with (
                self.memo_child_scope("step", step_key),
                call.running(),
                inside("step", call.label, unkeyed=unkeyed),
            ):
                if inspect.isasyncgen(func_or_awaitable):
                    # Direct async generator - consume while forwarding events
                    result = await self._consume_streaming_result(func_or_awaitable, name)
                elif inspect.iscoroutine(func_or_awaitable) or inspect.isawaitable(
                    func_or_awaitable
                ):
                    result = await func_or_awaitable
                elif callable(func_or_awaitable):
                    # Call with args/kwargs if provided
                    call_result = func_or_awaitable(*args, **kwargs)
                    if inspect.isasyncgen(call_result):
                        # Callable returned async generator - consume while forwarding events
                        result = await self._consume_streaming_result(call_result, name)
                    elif inspect.iscoroutine(call_result) or inspect.isawaitable(call_result):
                        result = await call_result
                    else:
                        result = call_result
                else:
                    raise ValueError(
                        f"step() second argument must be awaitable or callable, got {type(func_or_awaitable)}"
                    )

            latency_ms = int((time.time() - start_time) * 1000)

            # Record step completion locally for in-memory replay
            self._saved_steps.save(call, result)

            # Record to platform for persistent memoization
            if self._checkpoint_client:
                try:
                    output_bytes = serialize_to_str(result).encode("utf-8")
                    project_or_tenant_id = (self._trace_metadata or {}).get("project_id", "") or (
                        self._trace_metadata or {}
                    ).get("tenant_id", "")
                    await self._checkpoint_client.step_completed(
                        project_or_tenant_id,
                        self.run_id,
                        step_key,
                        name,
                        "checkpoint",
                        output_bytes,
                        latency_ms,
                    )
                except Exception as e:
                    self._logger.warning(f"Failed to record step completion to platform: {e}")

            # Pop this step's event_id from the stack (execution complete)
            if self._step_event_stack:
                popped_id = self._step_event_stack.pop()
                if popped_id != step_event_id:
                    self._logger.warning(
                        f"Step event stack mismatch in step(): expected {step_event_id}, got {popped_id}"
                    )

            # Emit workflow.step.completed checkpoint to journal for crash recovery
            from .events import Completed

            step_completed = Completed(
                name=name,
                correlation_id=step_correlation_id,
                parent_correlation_id=self._step_event_stack[-1]
                if self._step_event_stack
                else self._correlation_id,
                component_type=ComponentType.WORKFLOW,
                operation=OperationType.STEP,
                output_data={"step_name": name, "handler_name": "checkpoint", "result": result},
                duration_ms=latency_ms,
                metadata={"name": name},
            )
            await self.emit_async(step_completed)

            self._logger.info(f"✅ Checkpoint completed: {name} ({latency_ms}ms)")
            return result

        except Exception as e:
            self._saved_steps.fail(call, e)

            # Pop this step's event_id from the stack (execution failed)
            if self._step_event_stack:
                popped_id = self._step_event_stack.pop()
                if popped_id != step_event_id:
                    self._logger.warning(
                        f"Step event stack mismatch in step() error path: expected {step_event_id}, got {popped_id}"
                    )

            # Record failure to platform
            if self._checkpoint_client:
                try:
                    project_or_tenant_id = (self._trace_metadata or {}).get("project_id", "") or (
                        self._trace_metadata or {}
                    ).get("tenant_id", "")
                    await self._checkpoint_client.step_failed(
                        project_or_tenant_id,
                        self.run_id,
                        step_key,
                        name,
                        "checkpoint",
                        str(e),
                        type(e).__name__,
                    )
                except Exception as cp_err:
                    self._logger.warning(f"Failed to record step failure to platform: {cp_err}")

            # Emit workflow.step.failed checkpoint
            from .events import Failed

            step_failed = Failed(
                name=name,
                correlation_id=step_correlation_id,
                parent_correlation_id=self._step_event_stack[-1]
                if self._step_event_stack
                else self._correlation_id,
                component_type=ComponentType.WORKFLOW,
                operation=OperationType.STEP,
                error_code=type(e).__name__,
                error_message=str(e),
                metadata={"name": name},
            )
            await self.emit_async(step_failed)
            raise

    async def sleep(self, seconds: float, name: Optional[str] = None) -> None:
        """
        Durable sleep that survives workflow restarts.

        Unlike regular `asyncio.sleep()`, this sleep is checkpointed. If the
        workflow crashes and restarts, it will only sleep for the remaining
        duration (or skip entirely if the sleep period has already elapsed).

        Args:
            seconds: Duration to sleep in seconds
            name: Optional name for the sleep checkpoint (auto-generated if not provided)

        Example:
            ```python
            @workflow
            async def delayed_notification(ctx: WorkflowContext, user_id: str):
                # Send immediate acknowledgment
                await ctx.step(send_ack, user_id)

                # Wait 24 hours (survives restarts!)
                await ctx.sleep(24 * 60 * 60, name="wait_24h")

                # Send follow-up
                await ctx.step(send_followup, user_id)
            ```
        """
        import math
        import time

        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            raise ValueError("sleep duration must be a finite number")
        if not math.isfinite(seconds):
            raise ValueError("sleep duration must be finite")
        if seconds < 0:
            raise ValueError("sleep duration cannot be negative")
        if seconds == 0:
            return

        from .step import assert_workflow_wait_boundary

        assert_workflow_wait_boundary()

        # Generate unique step name for this sleep
        numbered = self._unnamed_sleep()
        sleep_name = name or numbered
        step_key = f"sleep:{sleep_name}"

        if (self._trace_metadata or {}).get("durable_suspension_v1") == "true":
            if self._activation_client is None:
                from .exceptions import ActivationError, ActivationErrorCode

                raise ActivationError(
                    ActivationErrorCode.DURABILITY_UNAVAILABLE,
                    "runtime negotiated durable_suspension_v1 but no activation client is available",
                )
            from .workflow_activation import run_durable_sleep, run_named_sleep

            delay_ms = max(1, math.ceil(seconds * 1000))
            if name:
                await run_named_sleep(self, step_key, delay_ms)
            else:
                await run_durable_sleep(self, timer_key=step_key, delay_ms=delay_ms)
            return

        from .activation import refuse_unrecorded_steps

        refuse_unrecorded_steps(self._trace_metadata)

        # Check if sleep was already started (replay scenario)
        call = self._saved_steps.next(step_key)
        saved, sleep_record = self._saved_steps.result(call)
        if saved:
            start_time = sleep_record.get("start_time", 0)
            duration = sleep_record.get("duration", seconds)
            elapsed = time.time() - start_time

            if elapsed >= duration:
                # Sleep period already elapsed
                self._logger.info(
                    f"🔄 Sleep '{sleep_name}' already completed (elapsed: {elapsed:.1f}s)"
                )
                return

            # Sleep for remaining duration
            remaining = duration - elapsed
            self._logger.info(f"⏰ Resuming sleep '{sleep_name}': {remaining:.1f}s remaining")
            await asyncio.sleep(remaining)
            return

        # Record sleep start time for replay
        sleep_record = {
            "start_time": time.time(),
            "duration": seconds,
        }
        self._saved_steps.save(call, sleep_record)

        # Emit checkpoint for observability
        step_correlation_id = generate_cid()

        from .events import Completed, ComponentType, OperationType, Started

        step_started = Started(
            name=sleep_name,
            correlation_id=step_correlation_id,
            parent_correlation_id=self._step_event_stack[-1]
            if self._step_event_stack
            else self._correlation_id,
            component_type=ComponentType.WORKFLOW,
            operation=OperationType.STEP,
            input_data={
                "step_name": sleep_name,
                "handler_name": "sleep",
                "duration_seconds": seconds,
            },
            metadata={"name": sleep_name},
        )
        await self.emit_async(step_started)

        self._logger.info(f"💤 Starting durable sleep '{sleep_name}': {seconds}s")
        await asyncio.sleep(seconds)

        # Emit completion checkpoint
        duration_ms = int(seconds * 1000)
        step_completed = Completed(
            name=sleep_name,
            correlation_id=step_correlation_id,
            parent_correlation_id=self._step_event_stack[-1]
            if self._step_event_stack
            else self._correlation_id,
            component_type=ComponentType.WORKFLOW,
            operation=OperationType.STEP,
            output_data={
                "step_name": sleep_name,
                "handler_name": "sleep",
                "duration_seconds": seconds,
            },
            duration_ms=duration_ms,
            metadata={"name": sleep_name},
        )
        await self.emit_async(step_completed)
        self._logger.info(f"⏰ Sleep '{sleep_name}' completed")

    async def wait_for_user(
        self,
        question: str,
        input_type: str = "text",
        options: Optional[List[Dict]] = None,
        allow_custom: bool = False,
        skippable: bool = False,
    ) -> Optional[str]:
        """
        Pause workflow execution and wait for user input.

        On replay (even after worker crash), resumes from this point
        with the user's response. This method enables human-in-the-loop
        workflows by pausing execution and waiting for user interaction.

        Args:
            question: Question to ask the user
            input_type: Type of input - "text", "approval", "select", or "multiselect".
                Legacy aliases: "choice" → "multiselect", "selection" → "select"
            options: For approval/select/multiselect, list of option dicts with 'id' and 'label'
            allow_custom: If True, adds a free-text "Something else" option to select/multiselect
            skippable: If True, adds a "Skip" button. Returns None when skipped.

        Returns:
            User's response string, or None if skipped

        Raises:
            WaitingForUserInputException: When no cached response exists (first call)

        Example (text input):
            ```python
            city = await ctx.wait_for_user("Which city?")
            ```

        Example (approval):
            ```python
            decision = await ctx.wait_for_user(
                "Approve this action?",
                input_type="approval",
                options=[
                    {"id": "approve", "label": "Approve"},
                    {"id": "reject", "label": "Reject"}
                ]
            )
            ```

        Example (select — single choice):
            ```python
            model = await ctx.wait_for_user(
                "Which model?",
                input_type="select",
                options=[
                    {"id": "gpt4", "label": "GPT-4"},
                    {"id": "claude", "label": "Claude"}
                ]
            )
            ```

        Example (multiselect — multiple choices):
            ```python
            topics = await ctx.wait_for_user(
                "Which topics?",
                input_type="multiselect",
                options=[
                    {"id": "ai", "label": "AI"},
                    {"id": "web", "label": "Web"},
                    {"id": "data", "label": "Data"}
                ]
            )
            ```

        Example (skippable with custom option):
            ```python
            preference = await ctx.wait_for_user(
                "Pick a theme:",
                input_type="select",
                options=[{"id": "dark", "label": "Dark"}, {"id": "light", "label": "Light"}],
                allow_custom=True,
                skippable=True,
            )
            if preference is None:
                # User skipped
                ...
            ```
        """
        import warnings

        from .step import assert_workflow_wait_boundary

        assert_workflow_wait_boundary()

        # Normalize legacy type aliases
        if input_type == "choice":
            warnings.warn(
                'input_type="choice" is deprecated, use "multiselect" instead',
                DeprecationWarning,
                stacklevel=2,
            )
            input_type = "multiselect"
        elif input_type == "selection":
            warnings.warn(
                'input_type="selection" is deprecated, use "select" instead',
                DeprecationWarning,
                stacklevel=2,
            )
            input_type = "select"
        from .events import Completed, ComponentType, OperationType, Resumed

        pause_index = self._questions.next(question, input_type, options)
        response_key = f"user_response:{self.run_id}:{pause_index}"
        step_name = f"wait_for_user_{pause_index}"

        parent_correlation_id = (
            self._step_event_stack[-1] if self._step_event_stack else self._correlation_id
        )

        # IMPORTANT: Check for cached response FIRST (before emitting step.started)
        # On resume, we need to emit: workflow.resumed -> workflow.step.completed (with original ID)
        # NOT: workflow.step.started -> workflow.resumed -> workflow.step.completed
        if self._workflow_entity.has_completed_step(response_key):
            response = self._workflow_entity.get_completed_step(response_key)
            self._logger.debug(f"Replaying user response from checkpoint (pause {pause_index})")

            # Use the ORIGINAL step correlation ID from the pause, not a new one
            # This ensures step.started and step.completed have matching correlation IDs.
            # Only the pause this resume answered has them; earlier pauses replay
            # first and would otherwise report their answers under its name.
            # Only the pause this resume answered reports its answer. Earlier
            # pauses reported theirs on the resume that answered them, so
            # emitting again would repeat the same events on every resume.
            is_resumed_pause = pause_index == self._workflow_entity._resumed_pause_index
            if is_resumed_pause:
                self._step_numbers.past_pause = True
                # Use the ORIGINAL step correlation ID from the pause, so the
                # step's started and completed events pair up.
                original_step_correlation_id = (
                    self._workflow_entity._resumed_step_correlation_id or generate_cid()
                )
                original_step_name = self._workflow_entity._resumed_step_name or step_name

                # workflow.resumed first: the workflow continues after the pause.
                workflow_resumed = Resumed(
                    name=self._workflow_name or "workflow",
                    correlation_id=self._correlation_id,
                    parent_correlation_id=self.run_id[:8],
                    component_type=ComponentType.WORKFLOW,
                    resume_data={"response": response, "pause_index": pause_index},
                )
                await self.emit_async(workflow_resumed)

                # Then complete the same step that paused.
                step_completed = Completed(
                    name=original_step_name,
                    correlation_id=original_step_correlation_id,
                    parent_correlation_id=parent_correlation_id,
                    component_type=ComponentType.WORKFLOW,
                    operation=OperationType.STEP,
                    output_data={
                        "step_name": original_step_name,
                        "handler_name": "wait_for_user",
                        "result": response,
                    },
                    metadata={"name": original_step_name},
                )
                await self.emit_async(step_completed)

                self._workflow_entity._resumed_step_correlation_id = None
                self._workflow_entity._resumed_step_name = None

            return _decode_user_response(response, input_type)

        step_state = self._workflow_entity._step_state
        with step_state.waits() if step_state is not None else nullcontext():
            await self._pause_for_user(
                question,
                input_type,
                options,
                allow_custom,
                skippable,
                pause_index=pause_index,
                step_name=step_name,
                parent_correlation_id=parent_correlation_id,
            )

    async def _pause_for_user(
        self,
        question: str,
        input_type: str,
        options: Optional[List[Dict]],
        allow_custom: bool,
        skippable: bool,
        *,
        pause_index: int,
        step_name: str,
        parent_correlation_id: str,
    ) -> NoReturn:
        """Ask the question, and pause the run until it is answered."""
        from .events import ComponentType, OperationType, Paused, Started
        from .exceptions import WaitingForUserInputException

        # Pausing releases the run lease and a person may take days to answer,
        # so let other steps finish first: under a released lease they never can.
        # This comes before the checkpoint below, so it holds what they changed,
        # and before the question is announced, so nobody answers a pause that
        # hasn't happened.
        if self._activation_client is not None:
            await self._activation_client.drain(self.run_id)
        else:
            self._saved_steps.asked()

        # No cached response - this is a fresh execution, emit step.started
        step_correlation_id = generate_cid()

        # Emit workflow.step.started - this step is entering
        step_started = Started(
            name=step_name,
            correlation_id=step_correlation_id,
            parent_correlation_id=parent_correlation_id,
            component_type=ComponentType.WORKFLOW,
            operation=OperationType.STEP,
            input_data={
                "step_name": step_name,
                "handler_name": "wait_for_user",
                "input": {"question": question, "input_type": input_type, "options": options},
            },
            metadata={"name": step_name, "type": "user_input"},
        )
        await self.emit_async(step_started)

        # No response yet - pause execution
        # Collect current workflow state for checkpoint
        checkpoint_state = {}
        if hasattr(self._workflow_entity, "_state") and self._workflow_entity._state is not None:
            checkpoint_state = self._workflow_entity._state.get_state_snapshot()

        self._logger.info(f"⏸️  Pausing workflow for user input: {question}")

        # Emit approval.requested - explicit HITL event for UI to catch
        from .events import ApprovalRequested

        approval_requested = ApprovalRequested(
            name=step_name,
            correlation_id=step_correlation_id,
            parent_correlation_id=parent_correlation_id,
            question=question,
            input_type=input_type,
            options=options or [],
            step_key=step_name,
            allow_custom=allow_custom,
            skippable=skippable,
        )
        await self.emit_async(approval_requested)

        # Emit workflow.step.paused - step is pausing for user input
        # This should arrive AFTER approval.requested in the event stream
        step_paused = Paused(
            name=step_name,
            correlation_id=step_correlation_id,
            parent_correlation_id=parent_correlation_id,
            component_type=ComponentType.WORKFLOW,
            operation=OperationType.STEP,
            reason="user_input_required",
            pause_data={
                "question": question,
                "input_type": input_type,
                "options": options,
                "pause_index": pause_index,
                "allow_custom": allow_custom,
                "skippable": skippable,
            },
        )
        await self.emit_async(step_paused)

        # Emit workflow.paused - workflow is pausing for user input
        # This should arrive AFTER workflow.step.paused in the event stream
        # Include checkpoint metadata so the EE can store it in run.Metadata
        # for proper resume (step replay, state restoration)
        import json as _json

        checkpoint_metadata: dict[str, str] = {
            "question": question,
            "input_type": input_type,
            "pause_reason": "user_input_required",
            "pause_index": str(pause_index),
            "step_name": step_name,
            "step_correlation_id": step_correlation_id,
            "workflow_correlation_id": self._correlation_id,
            "allow_custom": str(allow_custom),
            "skippable": str(skippable),
        }
        marker = self._step_numbers.marker(f"pause:{step_correlation_id}")
        if marker is not None:
            checkpoint_metadata[STEP_NUMBERING] = marker
        if options:
            checkpoint_metadata["options"] = _json.dumps(options)
        # Send only what resume reads. The runtime counts pause metadata several
        # times against its record size limit, so anything extra here makes
        # long workflows fail at the pause after their work is done.
        resume_step_events = self._workflow_entity.resume_step_events(
            by_reference=self._resume_state_by_reference
        )
        if resume_step_events:
            checkpoint_metadata["step_events"] = _json.dumps(resume_step_events)
        # Send the state whenever the run has used it, not only when this attempt
        # changed it: a resumed run that pauses again would otherwise lose it.
        # An empty one too, or the state it had before would come back.
        # Snapshot now, after running steps drained, not at the top of the pause.
        if self._workflow_entity._state is not None:
            checkpoint_metadata["workflow_state"] = _json.dumps(
                self._workflow_entity._state.get_state_snapshot()
            )
            if self._workflow_entity._step_state is not None:
                checkpoint_metadata[THROUGH] = _json.dumps(
                    self._workflow_entity._step_state.through(), separators=(",", ":")
                )

        workflow_paused = Paused(
            name=self._workflow_name or "workflow",
            correlation_id=self._correlation_id,
            parent_correlation_id=self.run_id[:8],
            component_type=ComponentType.WORKFLOW,
            reason="user_input_required",
            pause_data={
                "question": question,
                "input_type": input_type,
                "options": options,
                "pause_index": pause_index,
                "step_name": step_name,
                "step_correlation_id": step_correlation_id,
                "allow_custom": allow_custom,
                "skippable": skippable,
            },
            metadata=checkpoint_metadata,
        )
        if (self._trace_metadata or {}).get("dispatch_mode") != "pull":
            await self.emit_async(workflow_paused)

        raise WaitingForUserInputException(
            question=question,
            input_type=input_type,
            options=options,
            checkpoint_state=checkpoint_state,
            pause_index=pause_index,  # Pass the pause index for multi-step HITL
            step_name=step_name,  # Pass step info for proper event completion on resume
            step_correlation_id=step_correlation_id,
            allow_custom=allow_custom,
            skippable=skippable,
            checkpoint_metadata=checkpoint_metadata,
        )


# ============================================================================
# Helper functions for workflow execution
# ============================================================================


_CUSTOM_ANSWER_PREFIX = "__custom__:"
# Question types answered with a JSON array of ticked options. "choice" is the
# deprecated alias of "multiselect"; "pick_many" is the name the playground uses.
_MULTISELECT_INPUT_TYPES = frozenset({"multiselect", "choice", "pick_many"})


def _decode_user_response(response: Any, input_type: str | None = None) -> Any:
    """Decode the format a paused workflow is answered in.

    ``"__skipped__"`` (or ``"__skip__"``) means the person skipped it, so it
    returns ``None``. A typed answer, ``"__custom__:<text>"``, returns its text.
    For a multiselect question the answer is a JSON-array string; text typed
    beside the ticked options is an entry of its own, ``"__custom__:<text>"``,
    and becomes that text, so ``'["ai","__custom__:Rust"]'`` returns
    ``'["ai","Rust"]'``. Anything else returns unchanged: an array without
    such an entry, and an array answering any other kind of question, or one
    whose kind is unknown, which is literal text the person typed.
    """
    if not isinstance(response, str):
        return response
    if response in {"__skipped__", "__skip__"}:
        return None
    if response.startswith(_CUSTOM_ANSWER_PREFIX):
        return response[len(_CUSTOM_ANSWER_PREFIX) :]
    if (
        input_type in _MULTISELECT_INPUT_TYPES
        and response.startswith("[")
        and _CUSTOM_ANSWER_PREFIX in response
    ):
        try:
            entries = json.loads(response)
        except ValueError:
            return response
        if isinstance(entries, list) and any(
            isinstance(entry, str) and entry.startswith(_CUSTOM_ANSWER_PREFIX) for entry in entries
        ):
            return json.dumps(
                [
                    entry[len(_CUSTOM_ANSWER_PREFIX) :]
                    if isinstance(entry, str) and entry.startswith(_CUSTOM_ANSWER_PREFIX)
                    else entry
                    for entry in entries
                ],
                ensure_ascii=False,
                separators=(",", ":"),
            )
    return response


def _sanitize_for_json(obj: Any) -> Any:
    """
    Sanitize data for JSON serialization by removing or converting non-serializable objects.

    Specifically handles:
    - WorkflowContext objects (replaced with placeholder)
    - Nested structures (recursively sanitized)

    Args:
        obj: Object to sanitize

    Returns:
        JSON-serializable version of the object
    """
    # Handle None, primitives
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj

    # Handle WorkflowContext - replace with placeholder
    if isinstance(obj, WorkflowContext):
        return "<WorkflowContext>"

    # Handle tuples/lists - recursively sanitize
    if isinstance(obj, (tuple, list)):
        sanitized = [_sanitize_for_json(item) for item in obj]
        return sanitized if isinstance(obj, list) else tuple(sanitized)

    # Handle dicts - recursively sanitize values
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}

    # For other objects, try to serialize or convert to string
    try:
        import json

        json.dumps(obj)
        return obj
    except (TypeError, ValueError):
        # Not JSON serializable, use string representation
        return repr(obj)


# ============================================================================
# WorkflowEntity: Standalone workflow state management
# ============================================================================


class WorkflowEntity:
    """
    Workflow execution state management.

    Provides workflow-specific capabilities:
    - Step tracking for replay and crash recovery
    - State change tracking for debugging and audit (AI workflows)
    - Completed step cache for efficient replay
    - Automatic state persistence after workflow execution

    Workflow state is persisted to the database after successful execution,
    enabling crash recovery, replay, and cross-invocation state management.
    The workflow decorator automatically calls _persist_state() to ensure
    durability.
    """

    def __init__(
        self,
        run_id: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        component_name: Optional[str] = None,
    ):
        """
        Initialize workflow entity with memory scope.

        Args:
            run_id: Unique workflow run identifier
            session_id: Session identifier for multi-turn conversations (optional)
            user_id: User identifier for user-scoped memory (optional)
            component_name: Workflow component name for session-scoped entities (optional)

        Memory Scope Priority:
            - user_id present → key: user:{user_id} (shared across workflows)
            - session_id present (and != run_id) → key: workflow:{component_name}:session:{session_id}
            - else → key: run:{run_id}

        Note: For session scope, component_name enables listing sessions by workflow name.
        User scope is shared across all workflows (not per-workflow).
        """
        # Determine entity key based on memory scope priority
        if user_id:
            # User scope: shared across all workflows (not per-workflow)
            entity_key = f"user:{user_id}"
            memory_scope = "user"
        elif session_id and session_id != run_id:
            # Session scope: include workflow name for queryability
            if component_name:
                entity_key = f"workflow:{component_name}:session:{session_id}"
            else:
                # Fallback for backward compatibility
                entity_key = f"session:{session_id}"
            memory_scope = "session"
        else:
            entity_key = f"run:{run_id}"
            memory_scope = "run"

        # Store key and type info (previously inherited from Entity)
        self._key = entity_key
        self._entity_type = "WorkflowEntity"
        self._state_key = (self._entity_type, entity_key)

        # State will be initialized on first access
        self._state: Optional["WorkflowState"] = None

        # Store run_id separately for tracking (even if key is session/user scoped)
        self._run_id = run_id
        self._memory_scope = memory_scope
        self._component_name = component_name
        # Store scope identifiers for proper scope-based persistence
        self._session_id = session_id
        self._user_id = user_id

        # Step tracking for replay and recovery
        self._step_events: list[Dict[str, Any]] = []
        self._completed_steps: Dict[str, Any] = {}
        # Steps the runtime recorded as activations. A resumed run asks the
        # runtime for these again, so a pause by reference leaves them out.
        self._runtime_recorded_steps: set[str] = set()

        # How many questions this attempt reached. Versions up to 0.20.1 numbered
        # them by it.
        self._pause_index: int = 0

        # Resumed step info for proper event pairing after HITL resume
        self._resumed_step_correlation_id: Optional[str] = None
        self._resumed_step_name: Optional[str] = None
        # The pause the current resume answered; only its replay reuses the
        # step name and correlation ID saved from that pause.
        self._resumed_pause_index: Optional[int] = None

        # Brings back what finished steps changed. Set for a dispatch whose
        # runtime hands their recorded changes back.
        self._step_state: Optional["StepStateLog"] = None

        # State change tracking for debugging/audit (AI workflows)
        self._state_changes: list[Dict[str, Any]] = []
        self._persisted_state_change_count: int = 0

        logger.debug(
            f"Created WorkflowEntity: run={run_id}, scope={memory_scope}, key={entity_key}, component={component_name}"
        )

    @property
    def run_id(self) -> str:
        """Get run_id for this workflow execution."""
        return self._run_id

    @property
    def key(self) -> str:
        """Get entity key for this workflow."""
        return self._key

    def record_step_completion(
        self,
        step_name: str,
        handler_name: str,
        input_data: Any,
        result: Any,
        *,
        recorded_by_runtime: bool = False,
    ) -> None:
        """
        Record completed step for replay and recovery.

        Args:
            step_name: Unique step identifier
            handler_name: Function handler name
            input_data: Input data passed to function
            result: Function result
            recorded_by_runtime: The runtime holds this result as a completed
                activation, because it ran or replayed through one.
        """
        if recorded_by_runtime:
            self._runtime_recorded_steps.add(step_name)
        else:
            self._runtime_recorded_steps.discard(step_name)
        # Sanitize input_data and result to ensure JSON serializability
        # This removes WorkflowContext objects and other non-serializable types
        sanitized_input = _sanitize_for_json(input_data)
        sanitized_result = _sanitize_for_json(result)

        event = {
            "step_name": step_name,
            "handler_name": handler_name,
            "input": sanitized_input,
            "result": sanitized_result,
        }
        self._save_step_event(event)
        self._completed_steps[step_name] = result
        logger.debug("Recorded step completion: %s", step_name)

    def _save_step_event(self, event: Dict[str, Any]) -> None:
        """Save a step for the next pause, replacing an entry with its name.

        A resumed run starts with the steps its last pause saved and then
        replays them, which records each one again. Every copy goes into the
        next pause, and enough of them push it past the runtime's record limit.
        """
        for index in range(len(self._step_events) - 1, -1, -1):
            if self._step_events[index].get("step_name") == event["step_name"]:
                self._step_events[index] = event
                return
        self._step_events.append(event)

    def resume_step_events(self, *, by_reference: bool = False) -> list[Dict[str, Any]]:
        """Recorded steps as a pause saves them: what replay needs, no inputs.

        Resume replays a step from its name and result. Inputs often repeat
        earlier results, such as a report step given the research results, so
        saving them would double the pause record for no use.

        With ``by_reference``, steps the runtime recorded are left out too: the
        resumed run gets them back from the runtime when it replays them.
        """
        return [
            {key: value for key, value in event.items() if key != "input"}
            for event in self._step_events
            if not (by_reference and event.get("step_name") in self._runtime_recorded_steps)
        ]

    def resume_completed_steps(self, *, by_reference: bool = False) -> Dict[str, Any]:
        """Completed step results as a sleep continuation saves them.

        With ``by_reference``, steps the runtime recorded are left out, as in
        ``resume_step_events``.
        """
        if not by_reference:
            return self._completed_steps
        return {
            name: result
            for name, result in self._completed_steps.items()
            if name not in self._runtime_recorded_steps
        }

    def get_completed_step(self, step_name: str) -> Optional[Any]:
        """
        Get result of completed step (for replay).

        Args:
            step_name: Step identifier

        Returns:
            Step result if completed, None otherwise
        """
        return self._completed_steps.get(step_name)

    def has_completed_step(self, step_name: str) -> bool:
        """Check if step has been completed."""
        return step_name in self._completed_steps

    def inject_user_response(self, response: str) -> None:
        """
        Inject user response as a completed step for workflow resume.

        This method is called by the worker when resuming a paused workflow
        with the user's response. It stores the response as if it was a
        completed step, allowing wait_for_user() to retrieve it on replay.

        The response is injected at the current pause_index (which should be
        restored from metadata before calling this method for multi-step HITL).
        This matches the key format used by wait_for_user().

        Args:
            response: User's response to inject

        Example:
            # Platform resumes workflow with user response
            workflow_entity.inject_user_response("yes")
            # On replay, wait_for_user() returns "yes" from cache
        """
        # Inject at current pause_index (restored from metadata for multi-step HITL)
        response_key = f"user_response:{self.run_id}:{self._pause_index}"
        self._completed_steps[response_key] = response

        # Also add to step_events so it gets serialized to metadata on next pause
        # This ensures previous user responses are preserved across resumes
        self._save_step_event(
            {
                "step_name": response_key,
                "handler_name": "user_response",
                "input": None,
                "result": response,
            }
        )

        logger.info(
            f"Injected user response for {self.run_id} at pause {self._pause_index}: {response}"
        )

    def get_agent_data(self, agent_name: str) -> Dict[str, Any]:
        """
        Get agent conversation data from workflow state.

        Args:
            agent_name: Name of the agent

        Returns:
            Dictionary containing agent conversation data (messages, metadata)
            or empty dict if agent has no data yet

        Example:
            ```python
            agent_data = workflow_entity.get_agent_data("ResearchAgent")
            messages = agent_data.get("messages", [])
            ```
        """
        return self.state.get(f"agent.{agent_name}", {})

    def get_agent_messages(self, agent_name: str) -> list[Dict[str, Any]]:
        """
        Get agent messages from workflow state.

        Args:
            agent_name: Name of the agent

        Returns:
            List of message dictionaries

        Example:
            ```python
            messages = workflow_entity.get_agent_messages("ResearchAgent")
            for msg in messages:
                print(f"{msg['role']}: {msg['content']}")
            ```
        """
        agent_data = self.get_agent_data(agent_name)
        return agent_data.get("messages", [])

    def list_agents(self) -> list[str]:
        """
        List all agents with data in this workflow.

        Returns:
            List of agent names that have stored conversation data

        Example:
            ```python
            agents = workflow_entity.list_agents()
            # ['ResearchAgent', 'AnalysisAgent', 'SynthesisAgent']
            ```
        """
        agents = []
        lost = self._step_state.lost_keys if self._step_state is not None else set()
        # An agent whose conversation is lost still had one.
        for key in [*self.state._state.keys(), *lost]:
            if key.startswith("agent."):
                agents.append(key.replace("agent.", "", 1))
        return agents

    async def _persist_state(self) -> None:
        """
        Internal method to persist workflow state to entity storage.

        This is prefixed with _ so it won't be wrapped by the entity method wrapper.
        Called after workflow execution completes to ensure state is durable.
        """
        logger.debug(f"_persist_state() called for workflow {self.run_id}")

        try:
            # Get the state adapter (must be in Worker context)
            adapter = _get_state_adapter()

            # Get current state snapshot
            state_dict = self.state.get_state_snapshot()
            logger.debug(f"State snapshot has {len(state_dict)} keys: {list(state_dict.keys())}")

            # Determine scope and scope_id based on memory scope
            scope = self._memory_scope  # "session", "user", or "run"
            scope_id = ""
            if self._memory_scope == "session" and self._session_id:
                scope_id = self._session_id
            elif self._memory_scope == "user" and self._user_id:
                scope_id = self._user_id
            elif self._memory_scope == "run":
                scope_id = self._run_id

            # Load current version (for optimistic locking) with proper scope
            _, current_version = await adapter.load_with_version(
                self._entity_type, self._key, scope=scope, scope_id=scope_id
            )

            # Save state with version check and proper scope
            new_version = await adapter.save_state(
                self._entity_type,
                self._key,
                state_dict,
                current_version,
                scope=scope,
                scope_id=scope_id,
            )

            logger.debug(
                f"Persisted WorkflowEntity state for {self.run_id} "
                f"(version {current_version} -> {new_version}, {len(state_dict)} keys)"
            )
            # Preserve the audit trail while recording the durable boundary so
            # the outer worker executor does not persist the same snapshot a
            # second time.
            self._persisted_state_change_count = len(self._state_changes)
        except Exception as e:
            logger.error(
                f"❌ ERROR: Failed to persist workflow state for {self.run_id}: {e}", exc_info=True
            )
            # Re-raise to let caller handle
            raise

    @property
    def state(self) -> "WorkflowState":
        """
        Get workflow state with change tracking.

        Returns WorkflowState which tracks all state mutations
        for debugging and replay of AI workflows.
        """
        if self._state is None:
            # Initialize with empty state dict - will be populated by entity system
            self._state = WorkflowState({}, self)
        return self._state


class WorkflowState(StateInterface):
    """
    State interface for WorkflowEntity with change tracking.

    Extends StateInterface to track all state mutations for:
    - AI workflow debugging
    - Audit trail
    - Replay capabilities
    """

    def __init__(self, state_dict: Dict[str, Any], workflow_entity: WorkflowEntity):
        """
        Initialize workflow state.

        Args:
            state_dict: Dictionary to use for state storage
            workflow_entity: Parent workflow entity for tracking
        """
        super().__init__(state_dict)
        self._workflow_entity = workflow_entity
        self._emitter: Optional[Any] = None  # EventEmitter for state change events
        self._async_emitter: Optional[Any] = None
        self._write_lock = asyncio.Lock()

    def _set_emitter(self, emitter: Any, async_emitter: Any = None) -> None:
        """
        Set the event emitter for real-time state change streaming.

        Args:
            emitter: EventEmitter instance for emitting state change events
        """
        self._emitter = emitter
        self._async_emitter = async_emitter

    async def _change_async(self, key: str, value: Any, operation: str) -> None:
        from ._ids import generate_cid
        from .events import StateChanged

        # Serialize changes to this state only, never unrelated workflows.
        async with self._write_lock:
            state_event = StateChanged(
                name=self._workflow_entity._component_name or "workflow",
                correlation_id=generate_cid(),
                parent_correlation_id="",
                key=key,
                value=value,
                operation=operation,
            )
            if self._async_emitter is not None:
                await self._async_emitter(state_event)
            elif self._emitter is not None:
                # Compatibility for custom synchronous checkpoint callbacks.
                await asyncio.to_thread(self._emitter, state_event)
            # Publish local state only after the durable acknowledgement.
            if operation == "delete":
                self._delete(key)
            else:
                self._set(key, value)
            import time

            self._workflow_entity._state_changes.append({
                "key": key, "value": value, "timestamp": time.time(),
                "deleted": operation == "delete",
            })

    def get(self, key: str, default: Any = None) -> Any:
        """Get a value from state.

        Raises:
            StateLoadError: If a finished step set the key and its value is
                lost: it was too large to record with the step, or isn't JSON,
                and the worker was lost before the run next paused.
        """
        steps = self._workflow_entity._step_state
        if steps is None:
            return super().get(key, default)
        with steps.lock:
            steps.read(key)
            return super().get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        """Return the underlying state dictionary.

        Raises:
            StateLoadError: If the value of a key is lost, as in ``get``.
        """
        steps = self._workflow_entity._step_state
        if steps is not None:
            steps.read_all()
        return super().to_dict()

    def _set(self, key: str, value: Any) -> None:
        """Change the value and note which step did."""
        steps = self._workflow_entity._step_state
        if steps is None:
            super().set(key, value)
            return
        with steps.lock:
            held = self._state.get(key)
            super().set(key, value)
            steps.changed(key, value, held=held)

    def _delete(self, key: str) -> None:
        """``_set`` for a deletion."""
        steps = self._workflow_entity._step_state
        if steps is None:
            super().delete(key)
            return
        with steps.lock:
            super().delete(key)
            steps.changed(key)

    async def set_async(self, key: str, value: Any) -> None:
        """Persist a change without blocking the event loop; await its acknowledgement.

        Use this in async workflows. The synchronous ``set`` remains available
        for synchronous callers and blocks its calling thread until acknowledged.
        """
        await self._change_async(key, value, "set")

    async def delete_async(self, key: str) -> None:
        """Persist a deletion without blocking the event loop."""
        await self._change_async(key, None, "delete")

    def set(self, key: str, value: Any) -> None:
        """Set value and track change."""
        self._set(key, value)
        # Track change for debugging/audit
        import time

        change_record = {"key": key, "value": value, "timestamp": time.time(), "deleted": False}
        self._workflow_entity._state_changes.append(change_record)

        # Emit event for real-time state streaming
        if self._emitter:
            from ._ids import generate_cid
            from .events import StateChanged

            state_event = StateChanged(
                name=self._workflow_entity._component_name or "workflow",
                correlation_id=generate_cid(),
                parent_correlation_id="",
                key=key,
                value=value,
                operation="set",
            )
            self._emitter(state_event)

    def delete(self, key: str) -> None:
        """Delete key and track change."""
        self._delete(key)
        # Track deletion
        import time

        change_record = {"key": key, "value": None, "timestamp": time.time(), "deleted": True}
        self._workflow_entity._state_changes.append(change_record)

        # Emit event for real-time state streaming
        if self._emitter:
            from ._ids import generate_cid
            from .events import StateChanged

            state_event = StateChanged(
                name=self._workflow_entity._component_name or "workflow",
                correlation_id=generate_cid(),
                parent_correlation_id="",
                key=key,
                operation="delete",
            )
            self._emitter(state_event)

    def clear(self) -> None:
        """Clear all state and track change."""
        steps = self._workflow_entity._step_state
        if steps is None:
            super().clear()
        else:
            with steps.lock:
                steps.clear()
        # Track clear operation
        import time

        change_record = {
            "key": "__clear__",
            "value": None,
            "timestamp": time.time(),
            "deleted": True,
        }
        self._workflow_entity._state_changes.append(change_record)

        # Emit event for real-time state streaming
        if self._emitter:
            from ._ids import generate_cid
            from .events import StateChanged

            state_event = StateChanged(
                name=self._workflow_entity._component_name or "workflow",
                correlation_id=generate_cid(),
                parent_correlation_id="",
                operation="clear",
            )
            self._emitter(state_event)

    def has_changes(self) -> bool:
        """Check if any state changes have been tracked."""
        return len(self._workflow_entity._state_changes) > 0

    def has_unpersisted_changes(self) -> bool:
        """Check whether tracked changes extend past the durable boundary."""
        return (
            len(self._workflow_entity._state_changes)
            > self._workflow_entity._persisted_state_change_count
        )

    def get_state_snapshot(self) -> Dict[str, Any]:
        """Get current state as a snapshot dictionary."""
        return dict(self._state)


class WorkflowRegistry:
    """Registry for workflow handlers."""

    @staticmethod
    def register(config: WorkflowConfig) -> None:
        """
        Register a workflow handler.

        Raises:
            ValueError: If a workflow with this name is already registered
        """
        for trigger in config.triggers or []:
            for field in ("filter_expression", "input_mapping", "batch_window_ms", "delay_expression"):
                value = getattr(trigger, field)
                if isinstance(value, str):
                    value = value.strip()
                if value:
                    raise ValueError(f"trigger {field} is not supported; leave it unset")
        if config.name in _WORKFLOW_REGISTRY:
            existing_workflow = _WORKFLOW_REGISTRY[config.name]
            if existing_workflow.handler is config.handler:
                return  # the same workflow, registered again
            logger.error(
                f"Workflow name collision detected: '{config.name}'\n"
                f"  First defined in:  {existing_workflow.handler.__module__}\n"
                f"  Also defined in:   {config.handler.__module__}\n"
                f"  This is a bug - workflows must have unique names."
            )
            raise ValueError(
                f"Workflow '{config.name}' is already registered. "
                f"Use @workflow(name='unique_name') to specify a different name."
            )

        _WORKFLOW_REGISTRY[config.name] = config
        logger.debug(f"Registered workflow '{config.name}'")

    @staticmethod
    def discard(name: str) -> None:
        """Forget a registration, if present."""
        _WORKFLOW_REGISTRY.pop(name, None)

    @staticmethod
    def get(name: str) -> Optional[WorkflowConfig]:
        """Get workflow configuration by name."""
        return _WORKFLOW_REGISTRY.get(name)

    @staticmethod
    def all() -> Dict[str, WorkflowConfig]:
        """Get all registered workflows."""
        return _WORKFLOW_REGISTRY.copy()

    @staticmethod
    def list_names() -> list[str]:
        """List all registered workflow names."""
        return list(_WORKFLOW_REGISTRY.keys())

    @staticmethod
    def clear() -> None:
        """Clear all registered workflows."""
        _WORKFLOW_REGISTRY.clear()


def workflow(
    _func: Optional[Callable[..., Any]] = None,
    *,
    name: Optional[str] = None,
    chat: bool = False,
    cron: Optional[str] = None,
    webhook: bool = False,
    webhook_secret: Optional[str] = None,
    triggers: Optional[Sequence[TriggerSpec]] = None,
) -> Callable[..., Any]:
    """
    Decorator to mark a function as an AGNT5 durable workflow.

    Workflows use WorkflowEntity for state management and WorkflowContext
    for orchestration. State changes are automatically tracked for replay.

    Args:
        name: Custom workflow name (default: function's __name__)
        chat: Enable chat mode for multi-turn conversation workflows (default: False)
        cron: Cron expression for scheduled execution (e.g., "0 9 * * *" for daily at 9am)
        webhook: Enable webhook triggering for this workflow (default: False)
        webhook_secret: Deprecated and ignored; emits ``FutureWarning``, which Python shows by default.
            The value is never sent to AGNT5 or served in the manifest. Store
            the signing secret on a webhook integration and subscribe with
            ``triggers=[webhook(source, event=...)]``.

            .. deprecated:: 0.17.1
                Still accepted, and ignored. A future release removes it.
        triggers: Typed trigger declarations such as event("user.created")

    Example (standard workflow):
        @workflow
        async def process_order(ctx: WorkflowContext, order_id: str) -> dict:
            # Durable state - survives crashes
            ctx.state.set("status", "processing")
            ctx.state.set("order_id", order_id)

            # Validate order
            order = await ctx.step(validate_order, input={"order_id": order_id})

            # Process payment (checkpointed - won't re-execute on crash)
            payment = await ctx.step("payment", process_payment(order["total"]))

            # Fulfill order
            await ctx.step(ship_order, input={"order_id": order_id})

            ctx.state.set("status", "completed")
            return {"status": ctx.state.get("status")}

    Example (chat workflow):
        @workflow(chat=True)
        async def customer_support(ctx: WorkflowContext, message: str) -> dict:
            # Initialize conversation state
            if not ctx.state.get("messages"):
                ctx.state.set("messages", [])

            # Add user message
            messages = ctx.state.get("messages")
            messages.append({"role": "user", "content": message})
            ctx.state.set("messages", messages)

            # Generate AI response
            response = await ctx.step(generate_response, messages=messages)

            # Add assistant response
            messages.append({"role": "assistant", "content": response})
            ctx.state.set("messages", messages)

            return {"response": response, "turn_count": len(messages) // 2}

    Example (scheduled workflow):
        @workflow(name="daily_report", cron="0 9 * * *")
        async def daily_report(ctx: WorkflowContext) -> dict:
            # Runs automatically every day at 9am
            sales = await ctx.step(get_sales_data, report_type="sales")
            report = await ctx.step(generate_pdf, input=sales)
            await ctx.step(send_email, to="team@company.com", attachment=report)
            return {"status": "sent", "report_id": report["id"]}

    Example (webhook workflow):
        # The signing secret lives on a "standard" webhook integration in
        # AGNT5; the gateway verifies each delivery before it starts a run.
        @workflow(name="on_payment", triggers=[webhook("standard", event="payment.succeeded")])
        async def on_payment(ctx: WorkflowContext, event: dict, **_) -> dict:
            # The verified delivery's raw body is at event["data"]["body"].
            payment = json.loads(event["data"]["body"])

            if payment.get("status") == "succeeded":
                await ctx.step(fulfill_order, order_id=payment["order_id"])
                await ctx.step(send_receipt, customer_email=payment["email"])
                return {"status": "processed", "order_id": payment["order_id"]}

            return {"status": "skipped", "reason": "payment not successful"}
    """
    if webhook_secret:
        # The value is dropped, never stored. FutureWarning rather than
        # DeprecationWarning: Python hides the latter outside __main__, and this
        # warning carries the advice to rotate a secret that was public, so users
        # must see it.
        # Python prints the source line a warning points at. On the user's line
        # that can be the secret itself, which then reaches the worker's logs, so
        # the warning points here and names the user's line in its text.
        caller = sys._getframe(1)
        warnings.warn(
            f"{caller.f_code.co_filename}:{caller.f_lineno}: "
            "workflow(webhook_secret=...) is deprecated and ignored: the secret is no "
            "longer sent with the workflow, because component metadata is public. "
            "Store the signing secret on a webhook integration in AGNT5 and "
            'subscribe with triggers=[webhook("<source>", event="<event>")]; the '
            "gateway verifies each delivery against the integration's secret. "
            "A future release removes webhook_secret. Rotate any secret you passed here: "
            "change it where the sender signs deliveries, then on the AGNT5 integration.",
            FutureWarning,
            stacklevel=1,
        )

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        # Get workflow name
        workflow_name = name or func.__name__

        # Validate function signature
        sig = inspect.signature(func)
        params = list(sig.parameters.values())

        if not params or params[0].name != "ctx":
            raise ValueError(
                f"Workflow '{workflow_name}' must have 'ctx: WorkflowContext' as first parameter"
            )

        # Convert sync to async if needed
        if inspect.iscoroutinefunction(func):
            handler_func = cast(HandlerFunc, func)
        else:
            # Run synchronous workflow bodies outside the shared event-loop
            # thread. run_in_thread() also propagates contextvars, so the
            # workflow context and tracing parent remain available to the
            # handler without blocking unrelated workflow coroutines.
            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                return await run_in_thread(func, *args, **kwargs)

            handler_func = cast(HandlerFunc, async_wrapper)

        # Extract schemas from type hints
        input_schema, output_schema = extract_function_schemas(func)

        # Extract metadata (description, etc.)
        metadata = extract_function_metadata(func)

        # Add chat metadata if chat mode is enabled
        if chat:
            metadata["chat"] = "true"

        # Add cron metadata if cron schedule is provided
        if cron:
            metadata["cron"] = cron

        # Add webhook metadata if webhook is enabled. The signing secret is
        # never added: component metadata is sent at registration and served
        # by the unauthenticated serverless manifest, so a secret here would be
        # public. The gateway verifies deliveries against the integration's
        # stored secret instead.
        if webhook:
            metadata["webhook"] = "true"

        # Register workflow
        config = WorkflowConfig(
            name=workflow_name,
            handler=handler_func,
            input_schema=input_schema,
            output_schema=output_schema,
            metadata=metadata,
            triggers=list(triggers or []),
        )
        WorkflowRegistry.register(config)

        # Create wrapper that provides context
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            # Create WorkflowEntity and WorkflowContext if not provided
            if not args or not isinstance(args[0], WorkflowContext):
                # Auto-create workflow entity and context for direct workflow calls
                run_id = f"workflow-{uuid.uuid4().hex[:8]}"

                # Set up standalone state adapter if not already set
                # This enables direct workflow execution without Worker
                from ._state_adapter import StateAdapter, _state_adapter_ctx

                existing_adapter = _state_adapter_ctx.get()
                state_token = None
                if existing_adapter is None:
                    standalone_adapter = StateAdapter()  # In-memory mode
                    state_token = _state_adapter_ctx.set(standalone_adapter)

                # Create WorkflowEntity to manage state
                workflow_entity = WorkflowEntity(run_id=run_id)

                # Create WorkflowContext that wraps the entity
                ctx = WorkflowContext(
                    workflow_entity=workflow_entity,
                    run_id=run_id,
                )
                ctx._run_clock.caller = get_current_context()

                # Set context in task-local storage for automatic propagation
                token = set_current_context(ctx)
                try:
                    # Execute workflow - only pass kwargs, not original args
                    # The original args would contain a non-WorkflowContext that
                    # would incorrectly map to the first positional parameter
                    result = await handler_func(ctx, **kwargs)

                    # Persist workflow state after successful execution
                    try:
                        await workflow_entity._persist_state()
                    except Exception as e:
                        logger.error(
                            f"Failed to persist workflow state (non-fatal): {e}", exc_info=True
                        )
                        # Don't fail the workflow - persistence failure shouldn't break execution

                    return result
                finally:
                    # Always reset context to prevent leakage
                    from .context import _current_context

                    _current_context.reset(token)

                    # Clean up standalone state adapter if we created one
                    if state_token is not None:
                        _state_adapter_ctx.reset(state_token)
            else:
                # WorkflowContext provided - use it and set in contextvar
                ctx = args[0]
                token = set_current_context(ctx)
                try:
                    result = await handler_func(*args, **kwargs)

                    # Persist workflow state after successful execution
                    try:
                        await ctx._workflow_entity._persist_state()
                    except Exception as e:
                        logger.error(
                            f"Failed to persist workflow state (non-fatal): {e}", exc_info=True
                        )
                        # Don't fail the workflow - persistence failure shouldn't break execution

                    return result
                finally:
                    # Always reset context to prevent leakage
                    from .context import _current_context

                    _current_context.reset(token)

        # Store config on wrapper for introspection
        wrapper._agnt5_config = config  # type: ignore
        return wrapper

    # Handle both @workflow and @workflow(...) syntax
    if _func is None:
        return decorator
    else:
        return decorator(_func)
