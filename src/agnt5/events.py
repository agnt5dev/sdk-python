"""Events module for AGNT5 SDK.

Provides typed event classes with compile-time correlation enforcement.

Usage:
    from agnt5.events import Started, Completed, Delta, ComponentType, OperationType

    # Lifecycle events
    Started(
        name="my-workflow",
        correlation_id="wf-123",
        parent_correlation_id="root",
        component_type=ComponentType.WORKFLOW,
        input_data={"query": "hello"},
    )

    # Streaming delta events
    Delta(
        name="claude-3-sonnet",
        correlation_id="lm-123",
        parent_correlation_id="agent-456",
        component_type=ComponentType.LM,
        operation=OperationType.THINKING,
        content="Let me think...",
    )
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar, Optional, Union

from edwh_uuid7 import uuid7

from agnt5._serialization import serialize
from agnt5.exceptions import _mark_checkpoint_failure

if TYPE_CHECKING:
    from .progress import Execution

logger = logging.getLogger(__name__)

# When AGNT5_SDK_FIRE_AND_FORGET=1, non-terminal checkpoint events (run.started,
# function.started, function.completed) are queued instead of awaiting a
# synchronous gRPC RPC. Terminal events (run.completed/failed/cancelled,
# workflow.completed/failed/paused) still await — the Rust pre-flush before
# a terminal event drains the journal queue first, so ordering is preserved.
_FIRE_AND_FORGET_NONTERMINAL = os.environ.get("AGNT5_SDK_FIRE_AND_FORGET", "").lower() in (
    "1", "true", "yes",
)


# =============================================================================
# Event Classification
# =============================================================================


def is_sse_only_event(event_type: str) -> bool:
    """Check if an event type is SSE-only (not persisted to journal).

    SSE-only events are streaming/progress events that don't affect replay:
    - output.* (output.start, output.delta, output.stop)
    - lm.stream.* (deprecated streaming)
    - lm.content_block.* (current content streaming)
    - lm.message.* (message deltas)
    - lm.thinking.* (thinking deltas)
    - lm.tool_call.* (tool-call argument deltas)
    - progress.* (progress updates)
    - log (log events)

    Args:
        event_type: The event type string (e.g., "output.delta", "workflow.started")

    Returns:
        True if the event is SSE-only, False if it's a checkpoint event
    """
    return (
        event_type.startswith("output.")
        or event_type.startswith("lm.stream.")
        or event_type.startswith("lm.content_block.")
        or event_type.startswith("lm.message.")
        or event_type.startswith("lm.thinking.")
        or event_type.startswith("lm.tool_call.")
        or event_type.startswith("progress.")
        or event_type.startswith("log")  # log, log.info, log.warn, log.error, etc.
    )


def is_checkpoint_event(event_type: str) -> bool:
    """Check if an event type is a checkpoint event requiring sync acknowledgement.

    Checkpoint events block until the platform acknowledges persistence.
    This ensures correct event ordering for lifecycle events that affect
    workflow state.

    Checkpoint events include:
    - *.started, *.completed, *.failed, *.paused, *.resumed
    - approval.requested, approval.resolved
    - workflow.state.changed

    This is the inverse of is_sse_only_event().

    Args:
        event_type: The event type string (e.g., "workflow.started", "output.delta")

    Returns:
        True if the event is a checkpoint event, False if it's SSE-only
    """
    return not is_sse_only_event(event_type)


# Terminal events make the gateway return to the caller; they MUST be durable
# before the worker returns to processing more work. Non-terminal checkpoints
# (*.started, function.completed, etc.) can be queued — the Rust side's
# pre-flush logic before a terminal event ensures ordering.
_TERMINAL_EVENT_TYPES = frozenset({
    "run.completed",
    "run.failed",
    "run.cancelled",
    "workflow.completed",
    "workflow.failed",
    "workflow.paused",
})

_EXECUTION_AUTHORITY_METADATA_KEYS = (
    "dispatch_mode",
    "worker_id",
    "worker_session_id",
    "lease_id",
    "lease_attempt",
    "assignment_commit_offset",
)


def is_terminal_event(event_type: str) -> bool:
    """True only for events the gateway tail-stream waits for."""
    return event_type in _TERMINAL_EVENT_TYPES


def guardrail_subject_metadata(
    event_type: str,
    event_data: dict[str, Any],
    run_id: str,
) -> dict[str, str]:
    """Return guardrail subject metadata for completion events.

    Runtime remains the enforcement boundary. These SDK-side tags make the
    subject being completed explicit before the event is sent to the journal.
    """
    if event_type == "run.completed":
        return {
            "guardrail_subject_type": "final_output",
            "guardrail_subject_id": run_id,
        }
    if event_type == "agent.completed":
        subject_id = (
            str(event_data.get("correlation_id") or "")
            or str(event_data.get("event_id") or "")
            or run_id
        )
        return {
            "guardrail_subject_type": "agent_output",
            "guardrail_subject_id": subject_id,
        }
    if event_type == "workflow.step.completed":
        output_data = event_data.get("output_data")
        step_name = ""
        if isinstance(output_data, dict):
            step_name = str(output_data.get("step_name") or "")
        subject_id = (
            step_name
            or str(event_data.get("name") or "")
            or str(event_data.get("correlation_id") or "")
            or run_id
        )
        return {
            "guardrail_subject_type": "workflow_step",
            "guardrail_subject_id": subject_id,
        }
    return {}


# =============================================================================
# Type Aliases
# =============================================================================


EventData = Union[
    None,
    str,  # Text content
    bytes,  # Binary content
    dict[str, Any],  # Structured JSON object
    list[dict[str, Any]],  # Array of objects (e.g., messages)
]


# =============================================================================
# Enums
# =============================================================================


class ComponentType(str, Enum):
    """Component types for lifecycle events."""

    RUN = "run"
    WORKFLOW = "workflow"
    AGENT = "agent"
    FUNCTION = "function"
    STEP = "step"
    ENTITY = "entity"
    TOOL = "tool"
    LM = "lm"
    SCORER = "scorer"


class OperationType(str, Enum):
    """Operation types for sub-component events."""

    # Execution operations
    ITERATION = "iteration"
    GENERATE = "generate"
    STREAM = "stream"
    STEP = "step"
    # Streaming content blocks
    THINKING = "thinking"
    MESSAGE = "message"
    TOOL_CALL = "tool_call"
    OUTPUT = "output"


# =============================================================================
# Base Event
# =============================================================================


@dataclass(kw_only=True)
class Event:
    """Base class for all typed events.

    All fields are required and enforced at type-check time.
    Missing any required field is a compile-time error.
    """

    # Source component identifier (e.g., model name, function name)
    name: str

    # Unique ID for this execution span
    correlation_id: str

    # Links to parent span for trace hierarchy
    parent_correlation_id: str

    # Unique event identifier for deduplication
    event_id: str = field(default_factory=lambda: str(uuid7()))

    # Precise timing for ordering/latency
    timestamp_ns: int = field(default_factory=time.time_ns)

    # Wire format identifier (set by subclass)
    event_type: str = field(init=False)

    # Additional key-value context
    metadata: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert event to dict for transport."""
        result: dict[str, Any] = {
            "event_type": self.event_type,
            "event_id": self.event_id,
            "name": self.name,
            "correlation_id": self.correlation_id,
            "parent_correlation_id": self.parent_correlation_id,
            "timestamp_ns": self.timestamp_ns,
        }
        if self.metadata:
            result["metadata"] = self.metadata
        # Add all other fields from subclass
        for key, value in self.__dict__.items():
            if key.startswith("_") or key in result:
                continue
            if value is not None:
                result[key] = value
        return result


def _append_event_subclass_fields(event: Event, result: dict[str, Any]) -> None:
    """Preserve fields declared by typed lifecycle subclasses.

    ``Started``/``Completed``/``Failed`` use explicit serializers for the hot
    path.  Without this final pass, fields added by subclasses (for example
    ``LMCompleted.finish_reason`` or ``ToolCallStarted.tool_call_id``) silently
    disappear from the journal payload.
    """
    for key, value in event.__dict__.items():
        if key.startswith("_") or key in result or key == "metadata" or value is None:
            continue
        if isinstance(value, Enum):
            value = value.value
        result[key] = value


# =============================================================================
# Lifecycle Event Base
# =============================================================================


@dataclass(kw_only=True)
class LifecycleEvent(Event):
    """Base class for lifecycle events (Started, Completed, Failed, etc.).

    Subclasses must set _lifecycle_stage class variable.
    """

    # Lifecycle stage - set by subclass (e.g., "started", "completed")
    _lifecycle_stage: ClassVar[str]

    # Component type - enforced via Enum
    component_type: ComponentType

    # Operation type - None for component-level events
    operation: Optional[OperationType] = None

    def __post_init__(self) -> None:
        if self.operation:
            et = f"{self.component_type.value}.{self.operation.value}.{self._lifecycle_stage}"
        else:
            et = f"{self.component_type.value}.{self._lifecycle_stage}"
        object.__setattr__(self, "event_type", et)


# =============================================================================
# Lifecycle Events
# =============================================================================


@dataclass(kw_only=True)
class Started(LifecycleEvent):
    """Component or operation started execution."""

    _lifecycle_stage: ClassVar[str] = "started"

    # Input provided to the component
    input_data: EventData = None

    # Input format hint (json, text, binary)
    input_type: str = "json"

    # Content block index (for streaming)
    index: int = 0

    # attempt number
    attempt: int = 1

    def to_dict(self) -> dict[str, Any]:
        """Optimized to_dict — explicit fields, no __dict__ iteration."""
        result: dict[str, Any] = {
            "event_type": self.event_type,
            "event_id": self.event_id,
            "name": self.name,
            "correlation_id": self.correlation_id,
            "parent_correlation_id": self.parent_correlation_id,
            "timestamp_ns": self.timestamp_ns,
            "component_type": self.component_type.value,
            "input_type": self.input_type,
            "index": self.index,
            "attempt": self.attempt,
        }
        if self.input_data is not None:
            result["input_data"] = self.input_data
        if self.metadata:
            result["metadata"] = self.metadata
        if self.operation is not None:
            result["operation"] = self.operation.value
        _append_event_subclass_fields(self, result)
        return result


@dataclass(kw_only=True)
class Completed(LifecycleEvent):
    """Component or operation completed successfully."""

    _lifecycle_stage: ClassVar[str] = "completed"

    # Output produced by the component
    output_data: EventData = None

    # Output format hint
    output_type: str = "json"

    # Total execution time in milliseconds
    duration_ms: int = 0

    # Content block index (for streaming)
    index: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Optimized to_dict — explicit fields, no __dict__ iteration."""
        result: dict[str, Any] = {
            "event_type": self.event_type,
            "event_id": self.event_id,
            "name": self.name,
            "correlation_id": self.correlation_id,
            "parent_correlation_id": self.parent_correlation_id,
            "timestamp_ns": self.timestamp_ns,
            "component_type": self.component_type.value,
            "output_type": self.output_type,
            "duration_ms": self.duration_ms,
            "index": self.index,
        }
        if self.output_data is not None:
            result["output_data"] = self.output_data
        if self.metadata:
            result["metadata"] = self.metadata
        if self.operation is not None:
            result["operation"] = self.operation.value
        _append_event_subclass_fields(self, result)
        return result


@dataclass(kw_only=True)
class Failed(LifecycleEvent):
    """Component or operation failed with error."""

    _lifecycle_stage: ClassVar[str] = "failed"

    # Error classification code
    error_code: str

    # Human-readable error description
    error_message: str

    # Optional stack trace for debugging
    error_traceback: Optional[str] = None

    # Time spent before failure
    duration_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Optimized to_dict — explicit fields, no __dict__ iteration."""
        result: dict[str, Any] = {
            "event_type": self.event_type,
            "event_id": self.event_id,
            "name": self.name,
            "correlation_id": self.correlation_id,
            "parent_correlation_id": self.parent_correlation_id,
            "timestamp_ns": self.timestamp_ns,
            "component_type": self.component_type.value,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "duration_ms": self.duration_ms,
        }
        if self.error_traceback is not None:
            result["error_traceback"] = self.error_traceback
        if self.metadata:
            result["metadata"] = self.metadata
        if self.operation is not None:
            result["operation"] = self.operation.value
        _append_event_subclass_fields(self, result)
        return result


@dataclass(kw_only=True)
class Cancelled(LifecycleEvent):
    """Component or operation explicitly stopped."""

    _lifecycle_stage: ClassVar[str] = "cancelled"

    # Reason for cancellation
    reason: str = ""

    # Time spent before cancellation
    duration_ms: int = 0


@dataclass(kw_only=True)
class Timeout(LifecycleEvent):
    """Component or operation exceeded time limit."""

    _lifecycle_stage: ClassVar[str] = "timeout"

    # Configured timeout value that was exceeded
    timeout_ms: int

    # Actual time spent before timeout
    duration_ms: int = 0


@dataclass(kw_only=True)
class Paused(LifecycleEvent):
    """Component or operation awaiting input/approval."""

    _lifecycle_stage: ClassVar[str] = "paused"

    # Why paused (approval_needed, input_required, rate_limited)
    reason: str

    # Context data for resumption
    pause_data: EventData = None

    # Time spent before pausing
    duration_ms: int = 0


@dataclass(kw_only=True)
class Resumed(LifecycleEvent):
    """Component or operation continuing after pause."""

    _lifecycle_stage: ClassVar[str] = "resumed"

    # Input/approval that triggered resume
    resume_data: EventData = None

    # How long the component was paused
    paused_duration_ms: int = 0


# =============================================================================
# HITL Events
# =============================================================================


@dataclass(kw_only=True)
class ApprovalRequested(Event):
    """Request for human approval/decision.

    Emitted when a workflow needs human input before continuing.
    Event type is fixed as: approval.requested
    """

    # Question to ask the user
    question: str

    # Type of input: "text", "approval", "select", "multiselect"
    input_type: str = "approval"

    # Options for approval/select/multiselect (list of dicts with 'id' and 'label')
    options: list[dict[str, str]] = field(default_factory=list)

    # Step key for tracking this approval request
    step_key: str | None = None

    # Previous output to show for context
    previous_output: Any = None

    # Whether to allow a free-text "Something else" option
    allow_custom: bool = False

    # Whether the user can skip this input
    skippable: bool = False

    def __post_init__(self) -> None:
        self.event_type = "approval.requested"


@dataclass(kw_only=True)
class ApprovalResolved(Event):
    """Human responded to an approval request.

    Emitted when the user provides a response (approve, reject, or selection).
    Event type is fixed as: approval.resolved
    """

    # The user's decision: "approved", "rejected", or a custom option ID
    decision: str

    # Optional reason/feedback from user
    reason: str | None = None

    # Who made the decision
    decided_by: str | None = None

    def __post_init__(self) -> None:
        self.event_type = "approval.resolved"


@dataclass(kw_only=True)
class StateChanged(Event):
    """State mutation event for workflows.

    Used to track state changes within workflow execution.
    Event type is fixed as: workflow.state.changed
    """

    # State key that was modified
    key: Optional[str] = None

    # New value (None for delete/clear operations)
    value: Any = None

    # Type of operation: "set", "delete", "clear"
    operation: str = "set"

    def __post_init__(self) -> None:
        object.__setattr__(self, "event_type", "workflow.state.changed")


# =============================================================================
# Streaming Events
# =============================================================================


@dataclass(kw_only=True)
class Delta(Event):
    """Streaming delta event for incremental content.

    Used for streaming content blocks (thinking, message, tool_call, output).
    Event type is computed as: {component_type}.{operation}.delta
    """

    # Component type - enforced via Enum
    component_type: ComponentType

    # Operation type - which content block
    operation: OperationType

    # The delta content
    content: Any

    # Content block index
    index: int = 0

    def __post_init__(self) -> None:
        et = f"{self.component_type.value}.{self.operation.value}.delta"
        object.__setattr__(self, "event_type", et)


# =============================================================================
# Output Streaming Events
# =============================================================================


@dataclass(kw_only=True)
class OutputStart(Event):
    """Marks the beginning of user code output streaming."""

    # Content block index
    index: int = 0

    event_type: str = field(default="output.start", init=False)


@dataclass(kw_only=True)
class OutputDelta(Event):
    """Incremental output content from user code."""

    # The delta content
    content: Any

    # Content block index
    index: int = 0

    event_type: str = field(default="output.delta", init=False)


@dataclass(kw_only=True)
class OutputStop(Event):
    """Marks the end of user code output streaming."""

    # Content block index
    index: int = 0

    event_type: str = field(default="output.stop", init=False)


# =============================================================================
# Progress Events
# =============================================================================


@dataclass(kw_only=True)
class ProgressUpdate(Event):
    """Progress indicator event.

    Standalone event for reporting progress - not a lifecycle event.
    ``ctx.progress(progress, total, message)`` writes ``progress``, ``total``
    and ``message``; ``percent`` and ``current`` are the older shape, which
    readers still accept.
    """

    # Progress message
    message: Optional[str] = None

    # How far the run has got, out of ``total`` when that is known
    progress: Optional[float] = None

    # Completion percentage (0-100)
    percent: Optional[float] = None

    # Current item number
    current: Optional[int] = None

    # Total items, or the total ``progress`` counts towards
    total: Optional[float] = None

    event_type: str = field(default="progress.update", init=False)


# =============================================================================
# Transport
# =============================================================================


@dataclass
class EventEnvelope:
    """Transport envelope for events."""

    event_type: str
    data: dict[str, Any]
    source_timestamp_ns: int = field(default_factory=time.time_ns)
    content_index: int = 0
    metadata: Optional[dict[str, str]] = None


class EventEmitter:
    """Queues events to the platform."""

    def __init__(
        self,
        run_id: Optional[str] = None,
        base_metadata: Optional[dict[str, str]] = None,
        defer_lifecycle: bool = False,
        execution: Optional[Execution] = None,
    ) -> None:
        self._execution = execution
        self._run_id = run_id or ""
        self._base_metadata = base_metadata or {}
        self._sequence = 0
        self._worker: Any = None
        # When the runtime negotiated pull_completion_lifecycle_v1 for this
        # non-streaming pull run, non-terminal checkpoints are queued instead
        # of awaited: sdk-core holds them and carries them inside CompleteJob.
        # Terminal events still await; the core pre-flushes held events before
        # any other durable write, so ordering is preserved either way.
        self._defer_lifecycle = defer_lifecycle

    @property
    def defer_lifecycle(self) -> bool:
        return self._defer_lifecycle

    def _queue_nonterminal_checkpoints(self) -> bool:
        return self._defer_lifecycle or _FIRE_AND_FORGET_NONTERMINAL

    def set_worker(self, worker: Any) -> None:
        """Set the worker for queueing events."""
        self._worker = worker

    @property
    def _replaced(self) -> bool:
        """Whether a newer attempt has the run, so nothing more may be sent.

        sdk-core queues events per run: one sent under the lost lease can go
        out together with the new attempt's, and the runtime refuses them all.
        """
        return self._execution is not None and self._execution.replaced

    def _event_metadata(
        self, event_metadata: Optional[dict[str, str]]
    ) -> dict[str, str]:
        merged = dict(self._base_metadata)
        if event_metadata:
            merged.update(event_metadata)
        # Authority is transport-authored dispatch state. User event metadata
        # may add observability fields but cannot replace the current fence.
        for key in _EXECUTION_AUTHORITY_METADATA_KEYS:
            if key in self._base_metadata:
                merged[key] = self._base_metadata[key]
        return merged

    def _event_envelope(self, event: Event) -> EventEnvelope:
        """Preserve typed event fields for acknowledged emission."""
        event_data = event.to_dict()
        envelope_metadata = dict(event.metadata) if event.metadata else {}
        envelope_metadata.update(
            guardrail_subject_metadata(event.event_type, event_data, self._run_id)
        )

        # Extract content_index from event if available (e.g., Delta.index)
        content_index = getattr(event, "index", 0)

        return EventEnvelope(
            event_type=event.event_type,
            data=event_data,
            source_timestamp_ns=event.timestamp_ns,
            content_index=content_index,
            metadata=envelope_metadata or None,
        )

    def emit(self, event: Event) -> EventEnvelope:
        """Emit a typed event and wait for checkpoint acceptance."""
        envelope = self._event_envelope(event)
        self._queue_event(envelope, event.correlation_id, event.parent_correlation_id)
        return envelope

    async def _emit_checkpoint_async(self, event: Event) -> EventEnvelope:
        """Await required acceptance even when pull lifecycle deferral is enabled."""
        envelope = self._event_envelope(event)
        try:
            await self._queue_event_async(envelope, event.correlation_id, event.parent_correlation_id)
        except Exception as error:
            # Tool error recovery must not treat failed persistence as a user
            # tool failure. Preserve the original exception type and identity.
            _mark_checkpoint_failure(error)
            raise
        return envelope

    def emit_observed(self, event: Event) -> EventEnvelope:
        """Queue an observational event without waiting for journal acknowledgement.

        Third-party capture must not inherit the correctness/durability contract
        of native lifecycle checkpoints.  These events still enter the durable
        journal queue (``is_streaming=False``), but queue pressure or transport
        failure is best-effort and never blocks the observed application call.
        """
        event_data = event.to_dict()
        merged_metadata = self._event_metadata(event.metadata)
        merged_metadata.update(
            guardrail_subject_metadata(event.event_type, event_data, self._run_id)
        )
        if event.correlation_id:
            merged_metadata["correlation_id"] = event.correlation_id
        if event.parent_correlation_id:
            merged_metadata["parent_correlation_id"] = event.parent_correlation_id

        envelope = EventEnvelope(
            event_type=event.event_type,
            data=event_data,
            source_timestamp_ns=event.timestamp_ns,
            content_index=getattr(event, "index", 0),
            metadata=dict(event.metadata) if event.metadata else None,
        )
        if self._replaced:
            return envelope
        if self._worker is None:
            logger.debug(
                "[EventEmitter.emit_observed] No worker set, dropping event: type=%s, run_id=%s",
                event.event_type,
                self._run_id,
            )
            return envelope

        self._sequence += 1
        try:
            self._worker.queue_event(
                invocation_id=self._run_id,
                event_type=event.event_type,
                event_data=serialize(event_data),
                content_index=getattr(event, "index", 0),
                sequence=self._sequence,
                metadata=merged_metadata,
                source_timestamp_ns=event.timestamp_ns,
                is_streaming=False,
                correlation_id=event.correlation_id,
                parent_correlation_id=event.parent_correlation_id,
            )
        except Exception:
            logger.debug(
                "[EventEmitter.emit_observed] Failed to queue observed event: %s",
                event.event_type,
                exc_info=True,
            )
        return envelope

    async def emit_observed_async(self, event: Event) -> EventEnvelope:
        """Async-callable twin of :meth:`emit_observed`; intentionally non-blocking."""
        return self.emit_observed(event)

    async def emit_async(self, event: Event) -> EventEnvelope:
        """Emit a typed event asynchronously.

        Checkpoint gRPC runs on tokio runtime natively via future_into_py,
        avoiding thread pool overhead entirely.

        Hot path optimized: no intermediate EventEnvelope, single-pass metadata
        merge, single serialization call.
        """
        if self._replaced:
            return self._event_envelope(event)
        if self._worker is None:
            logger.warning(
                "[EventEmitter.emit_async] No worker set, dropping event: "
                "type=%s, run_id=%s", event.event_type, self._run_id,
            )
            return EventEnvelope(
                event_type=event.event_type,
                data=event.to_dict(),
                source_timestamp_ns=event.timestamp_ns,
            )

        # Single-pass metadata merge
        event_data = event.to_dict()
        merged_metadata = {**self._base_metadata}
        if event.metadata:
            merged_metadata.update(event.metadata)
        merged_metadata.update(
            guardrail_subject_metadata(event.event_type, event_data, self._run_id)
        )

        self._sequence += 1
        json_bytes = serialize(event_data)

        if is_checkpoint_event(event.event_type):
            if event.correlation_id:
                merged_metadata["correlation_id"] = event.correlation_id
            if event.parent_correlation_id:
                merged_metadata["parent_correlation_id"] = event.parent_correlation_id

            # Fire-and-forget for non-terminal checkpoints when enabled.
            # Terminal events still await — the Rust side pre-flushes
            # the journal queue before sending the terminal RPC, so
            # ordering of started → completed is preserved.
            if (
                self._queue_nonterminal_checkpoints()
                and not is_terminal_event(event.event_type)
                and not event.event_type.startswith("workflow.state.")
            ):
                try:
                    self._worker.queue_event(
                        invocation_id=self._run_id,
                        event_type=event.event_type,
                        event_data=json_bytes,
                        content_index=0,
                        sequence=self._sequence,
                        metadata=merged_metadata,
                        source_timestamp_ns=event.timestamp_ns,
                        is_streaming=False,
                        correlation_id=event.correlation_id,
                        parent_correlation_id=event.parent_correlation_id,
                    )
                except Exception as e:
                    logger.error(
                        "[EventEmitter.emit_async] Failed to queue non-terminal checkpoint: %s",
                        e,
                    )
                    raise
            else:
                try:
                    await self._worker.emit_event_async(
                        run_id=self._run_id,
                        event_type=event.event_type,
                        event_data=json_bytes,
                        sequence_number=self._sequence,
                        metadata=merged_metadata,
                        source_timestamp_ns=event.timestamp_ns,
                        timeout_ms=5000,
                    )
                except Exception as e:
                    logger.error(
                        "[EventEmitter.emit_async] Failed to emit checkpoint: %s", e
                    )
                    raise
        else:
            content_index = getattr(event, "index", 0)
            try:
                self._worker.queue_event(
                    invocation_id=self._run_id,
                    event_type=event.event_type,
                    event_data=json_bytes,
                    content_index=content_index,
                    sequence=self._sequence,
                    metadata=merged_metadata,
                    source_timestamp_ns=event.timestamp_ns,
                    is_streaming=True,
                    correlation_id=event.correlation_id,
                    parent_correlation_id=event.parent_correlation_id,
                )
            except Exception as e:
                logger.error("[EventEmitter.emit_async] Failed to queue event: %s", e)

        return EventEnvelope(
            event_type=event.event_type,
            data=event_data,
            source_timestamp_ns=event.timestamp_ns,
            content_index=getattr(event, "index", 0),
            metadata=dict(event.metadata) if event.metadata else None,
        )

    async def emit_now_async(self, event: Event) -> None:
        """Append an event to the run's journal now, whatever its type.

        For side-band records someone reads while the run is still going
        (``progress.update``). Queued events of a non-streaming pull run are
        held until the run completes, so a queued report would arrive too
        late. Unlike a lifecycle checkpoint, this append neither waits for
        nor flushes anything queued before it.
        """
        if self._worker is None or self._replaced:
            return
        event_data = event.to_dict()
        metadata = self._event_metadata(event.metadata)
        if event.correlation_id:
            metadata["correlation_id"] = event.correlation_id
        if event.parent_correlation_id:
            metadata["parent_correlation_id"] = event.parent_correlation_id
        self._sequence += 1
        await self._worker.emit_event_async(
            run_id=self._run_id,
            event_type=event.event_type,
            event_data=serialize(event_data),
            sequence_number=self._sequence,
            metadata=metadata,
            source_timestamp_ns=event.timestamp_ns,
            timeout_ms=5000,
        )

    async def emit_batch_async(self, events: list[Event]) -> None:
        """Emit multiple events in a single AppendBatch RPC.

        Reduces gRPC overhead by batching non-terminal events together.
        Terminal events (.completed, .failed) should still use emit_async() for sync ack.

        When AGNT5_SDK_FIRE_AND_FORGET=1 AND all events in the batch are
        non-terminal, route them through queue_event so the batch is queued
        and drained by the flush task instead of blocking on an RPC.
        """
        if not events or self._worker is None or self._replaced:
            return

        # Fire-and-forget path — queue each event, no await.
        if self._queue_nonterminal_checkpoints() and all(
            not is_terminal_event(e.event_type)
            and not e.event_type.startswith("workflow.state.")
            for e in events
        ):
            for event in events:
                event_data = event.to_dict()
                merged_metadata = self._event_metadata(event.metadata)
                merged_metadata.update(
                    guardrail_subject_metadata(event.event_type, event_data, self._run_id)
                )
                if event.correlation_id:
                    merged_metadata["correlation_id"] = event.correlation_id
                if event.parent_correlation_id:
                    merged_metadata["parent_correlation_id"] = event.parent_correlation_id
                self._sequence += 1
                try:
                    self._worker.queue_event(
                        invocation_id=self._run_id,
                        event_type=event.event_type,
                        event_data=serialize(event_data),
                        content_index=0,
                        sequence=self._sequence,
                        metadata=merged_metadata,
                        source_timestamp_ns=event.timestamp_ns,
                        is_streaming=False,
                        correlation_id=event.correlation_id,
                        parent_correlation_id=event.parent_correlation_id,
                    )
                except Exception as e:
                    logger.error(
                        "[EventEmitter.emit_batch_async] Failed to queue event: %s", e
                    )
                    if is_checkpoint_event(event.event_type):
                        raise
            return

        batch_tuples = []
        for event in events:
            event_data = event.to_dict()
            merged_metadata = self._event_metadata(event.metadata)
            merged_metadata.update(
                guardrail_subject_metadata(event.event_type, event_data, self._run_id)
            )
            if event.correlation_id:
                merged_metadata["correlation_id"] = event.correlation_id
            if event.parent_correlation_id:
                merged_metadata["parent_correlation_id"] = event.parent_correlation_id

            self._sequence += 1
            batch_tuples.append((
                self._run_id,
                event.event_type,
                serialize(event_data),
                self._sequence,
                merged_metadata,
                event.timestamp_ns,
            ))

        await self._worker.emit_event_batch_async(batch_tuples)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[EventEmitter.emit_batch_async] Batch emitted: %d events, types=%s",
                len(events), [e.event_type for e in events],
            )

    def __call__(self, event: Event) -> EventEnvelope:
        """Callable interface - delegates to emit()."""
        return self.emit(event)

    async def _queue_event_async(
        self,
        envelope: EventEnvelope,
        correlation_id: str,
        parent_correlation_id: str,
    ) -> None:
        """Queue event to the platform via Rust worker (async version).

        For checkpoint events, this method yields until the platform acknowledges
        persistence, including when ordinary lifecycle events may be deferred.
        """
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[EventEmitter._queue_event_async] ENTRY: type=%s, run_id=%s, has_worker=%s",
                envelope.event_type, self._run_id, self._worker is not None,
            )
        if self._replaced:
            return
        if self._worker is None:
            logger.warning(
                "[EventEmitter._queue_event_async] No worker set, dropping event: "
                "type=%s, run_id=%s", envelope.event_type, self._run_id,
            )
            return

        try:
            merged_metadata = self._event_metadata(envelope.metadata)

            self._sequence += 1

            # Check if this is a checkpoint event that needs sync acknowledgement
            if is_checkpoint_event(envelope.event_type):
                # Add correlation IDs to metadata for journal persistence
                if correlation_id:
                    merged_metadata["correlation_id"] = correlation_id
                if parent_correlation_id:
                    merged_metadata["parent_correlation_id"] = parent_correlation_id

                # Use async emit — runs gRPC on tokio, returns Python awaitable
                await self._worker.emit_event_async(
                    run_id=self._run_id,
                    event_type=envelope.event_type,
                    event_data=serialize(envelope.data),
                    sequence_number=self._sequence,
                    metadata=merged_metadata,
                    source_timestamp_ns=envelope.source_timestamp_ns,
                    timeout_ms=5000,  # 5 second timeout
                )
            else:
                # Use async queue for observability/streaming events
                self._worker.queue_event(
                    invocation_id=self._run_id,
                    event_type=envelope.event_type,
                    event_data=serialize(envelope.data),
                    content_index=envelope.content_index,
                    sequence=self._sequence,
                    metadata=merged_metadata,
                    source_timestamp_ns=envelope.source_timestamp_ns,
                    is_streaming=True,
                    correlation_id=correlation_id,
                    parent_correlation_id=parent_correlation_id,
                )
        except Exception as e:
            if is_checkpoint_event(envelope.event_type):
                logger.error(
                    "[EventEmitter._queue_event_async] Failed to emit checkpoint: %s", e
                )
                raise
            logger.error("[EventEmitter._queue_event_async] Failed to queue event: %s", e)

    def _queue_event(
        self,
        envelope: EventEnvelope,
        correlation_id: str,
        parent_correlation_id: str,
    ) -> None:
        """Queue event to the platform via Rust worker (sync version).

        Note: For checkpoint events, emit_event_sync blocks until the platform
        acknowledges persistence. For observability events, the async queue is used.
        """
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[EventEmitter._queue_event] ENTRY: type=%s, run_id=%s, has_worker=%s",
                envelope.event_type, self._run_id, self._worker is not None,
            )
        if self._replaced:
            return
        if self._worker is None:
            logger.warning(
                "[EventEmitter._queue_event] No worker set, dropping event: "
                "type=%s, run_id=%s", envelope.event_type, self._run_id,
            )
            return

        try:
            merged_metadata = self._event_metadata(envelope.metadata)

            self._sequence += 1

            # Check if this is a checkpoint event that needs sync acknowledgement
            if is_checkpoint_event(envelope.event_type):
                # Add correlation IDs to metadata for journal persistence
                if correlation_id:
                    merged_metadata["correlation_id"] = correlation_id
                if parent_correlation_id:
                    merged_metadata["parent_correlation_id"] = parent_correlation_id

                # For checkpoint events, use emit_event_sync which blocks until
                # the platform acknowledges the event has been persisted.
                self._worker.emit_event_sync(
                    run_id=self._run_id,
                    event_type=envelope.event_type,
                    event_data=serialize(envelope.data),
                    sequence_number=self._sequence,
                    metadata=merged_metadata,
                    source_timestamp_ns=envelope.source_timestamp_ns,
                    timeout_ms=5000,
                )
            else:
                # Use async queue for observability/streaming events
                self._worker.queue_event(
                    invocation_id=self._run_id,
                    event_type=envelope.event_type,
                    event_data=serialize(envelope.data),
                    content_index=envelope.content_index,
                    sequence=self._sequence,
                    metadata=merged_metadata,
                    source_timestamp_ns=envelope.source_timestamp_ns,
                    is_streaming=True,
                    correlation_id=correlation_id,
                    parent_correlation_id=parent_correlation_id,
                )
        except Exception as e:
            if is_checkpoint_event(envelope.event_type):
                logger.error("[EventEmitter._queue_event] Failed to emit checkpoint: %s", e)
                raise
            logger.error("[EventEmitter._queue_event] Failed to queue event: %s", e)

    @property
    def run_id(self) -> str:
        return self._run_id


# =============================================================================
# Exports
# =============================================================================


__all__ = [
    # Base
    "Event",
    "LifecycleEvent",
    # Enums
    "ComponentType",
    "OperationType",
    # Types
    "EventData",
    # Event classification
    "is_checkpoint_event",
    "is_sse_only_event",
    # Lifecycle events
    "Started",
    "Completed",
    "Failed",
    "Cancelled",
    "Timeout",
    "Paused",
    "Resumed",
    # State events
    "StateChanged",
    # HITL events
    "ApprovalRequested",
    "ApprovalResolved",
    # Streaming events
    "Delta",
    # Output streaming events
    "OutputStart",
    "OutputDelta",
    "OutputStop",
    # Progress events
    "ProgressUpdate",
    # Transport
    "EventEmitter",
    "EventEnvelope",
]
