"""Timers on an agent instance, set by key from one of the instance's runs.

``ctx.timers.set`` asks the runtime for one timer on the run's own instance,
in the run's own thread. The runtime fixes the due time from its own clock
and names the timer from the run and the setting step, so a retry of the
step returns the timer it first set. Each call is also a recorded step: a
replay returns the recorded timer without asking again.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Literal, Mapping, Optional, Union

from ..exceptions import (
    ActivationError,
    ActivationErrorCode,
    AgentEventError,
    AgentInstancesUnavailableError,
    InvalidTimerError,
)

__all__ = ["RunTimers", "Timer", "TimerState"]

TimerState = Literal["pending", "fired", "taken", "cancelled", "replaced"]

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)

# The dispatch fields that carry the run's lease to the runtime, which checks
# them before it sets anything for the run.
_AUTHORITY_KEYS = (
    "project_id",
    "tenant_id",
    "deployment_id",
    "dispatch_mode",
    "worker_id",
    "worker_session_id",
    "lease_id",
    "lease_attempt",
    "assignment_commit_offset",
    "attempt",
)

# The runtime answered that it doesn't offer timers by key. Recorded as the
# step's result, so a replay reaches the same answer without asking again.
_NOT_ENABLED = "INSTANCE_TIMERS_NOT_ENABLED"


@dataclass(frozen=True)
class Timer:
    """A timer on an agent instance."""

    key: str
    timer_id: str
    state: TimerState
    due_at: datetime
    """When it is due, in UTC, by the runtime's clock."""
    thread_id: str
    content: Mapping[str, Any]
    """The data of the event it delivers."""
    set_at: datetime
    """When it was set, in UTC."""
    set_by_run_id: Optional[str]
    """The run that set it; ``None`` when the API set it."""
    event_id: Optional[str]
    """Its event's id, once it has fired."""
    taken_by_run_id: Optional[str]
    """The run that took its event, once taken."""


def _from_ns(ns: int) -> datetime:
    return _EPOCH + timedelta(microseconds=int(ns) // 1000)


def _record_native(native: Any) -> dict:
    """The JSON a step records for a timer the runtime answered."""
    content = bytes(native.content or b"")
    return {
        "key": native.key,
        "timer_id": native.timer_id,
        "state": native.state,
        "due_at_ns": int(native.due_at_ns),
        "thread_id": native.thread_id,
        "content": json.loads(content) if content else {},
        "set_at_ns": int(native.set_at_ns),
        "set_by_run_id": native.set_by_run_id or None,
        "event_id": native.event_id or None,
        "taken_by_run_id": native.taken_by_run_id or None,
    }


def _timer(recorded: Mapping[str, Any]) -> Timer:
    return Timer(
        key=recorded["key"],
        timer_id=recorded["timer_id"],
        state=recorded["state"],
        due_at=_from_ns(recorded["due_at_ns"]),
        thread_id=recorded["thread_id"],
        content=recorded["content"],
        set_at=_from_ns(recorded["set_at_ns"]),
        set_by_run_id=recorded.get("set_by_run_id"),
        event_id=recorded.get("event_id"),
        taken_by_run_id=recorded.get("taken_by_run_id"),
    )


def _native_error_class() -> Optional[type]:
    try:
        from .._core import InstanceTimerError
    except ImportError:  # pragma: no cover - the extension is always built in a worker
        return None
    return InstanceTimerError


def _refusal_code(error: BaseException) -> Optional[str]:
    """The stable code of a refusal from the native client, if it is one."""
    native = _native_error_class()
    if native is None or not isinstance(error, native) or not error.args:
        return None
    return str(error.args[0])


def _raise_refusal(code: str, error: BaseException) -> None:
    message = str(error.args[1]) if len(error.args) > 1 else str(error)
    if code == "STALE_AUTHORITY":
        raise ActivationError(ActivationErrorCode.STALE_AUTHORITY, message) from error
    if code == "INVALID_ARGUMENT":
        raise InvalidTimerError(message) from error
    raise AgentEventError(message, code=code, retryable=code == "UNAVAILABLE") from error


def _not_enabled() -> AgentInstancesUnavailableError:
    return AgentInstancesUnavailableError(
        "unsupported_runtime",
        "Timers by key aren't enabled on the runtime this worker is connected to: "
        "the feature is off there, or the runtime is older than this SDK.",
    )


def _content(content: Union[str, Mapping[str, Any]]) -> Mapping[str, Any]:
    if isinstance(content, str):
        return {"message": content}
    if isinstance(content, Mapping):
        return dict(content)
    raise TypeError(f"content must be a str or a mapping, not {type(content).__name__}")


class RunTimers:
    """The timers of the run's own agent instance, as ``ctx.timers``."""

    def __init__(self, ctx: Any) -> None:
        self._ctx = ctx

    def _turn(self) -> Any:
        from .instance_tools import current_instance_turn

        turn = current_instance_turn.get()
        if turn is None or getattr(self._ctx, "_worker", None) is None:
            raise AgentInstancesUnavailableError("not_an_instance")
        return turn

    def _metadata(self) -> dict[str, str]:
        trace = getattr(self._ctx, "_trace_metadata", None) or {}
        return {key: str(trace[key]) for key in _AUTHORITY_KEYS if key in trace}

    async def _recorded(
        self,
        kind: str,
        name: str,
        inputs: Mapping[str, Any],
        call: Callable[[str], Awaitable[dict]],
    ) -> dict:
        """Run ``call`` once as a recorded step and return what it recorded.

        ``call`` gets the step's stable key, which the runtime uses to name
        what it sets, so a retried step lands on the same timer even when
        the run's steps aren't recorded.
        """
        step_key = self._ctx.allocate_activation_key(kind, name)
        trace = getattr(self._ctx, "_trace_metadata", None) or {}
        client = getattr(self._ctx, "_activation_client", None)
        if trace.get("durable_activation_v1") != "true" or client is None:
            return await call(step_key)

        from .._serialization import deserialize, serialize
        from ..activation import (
            ActivationKind,
            ActivationRecoveryPolicy,
            activation_request_from_context,
        )

        request = activation_request_from_context(
            self._ctx,
            kind=ActivationKind.STEP,
            stable_key=step_key,
            input_value=dict(inputs),
            recovery_policy=ActivationRecoveryPolicy.IDEMPOTENT_RETRY,
            display_name=f"{kind} {name}",
            input_data=dict(inputs),
        )
        started = time.monotonic()
        recorded, _receipt = await client.run(
            request,
            lambda: call(step_key),
            encode_output=serialize,
            decode_output=deserialize,
            latency_ms=lambda: int((time.monotonic() - started) * 1000),
            failure_error_code=f"{kind.upper()}_FAILED",
            # The runtime answers a retried step with what the first one did.
            failure_retryable=True,
            failure_external_outcome_certainty="UNKNOWN",
        )
        return recorded

    async def set(
        self,
        delay: timedelta,
        content: Union[str, Mapping[str, Any]],
        *,
        key: Optional[str] = None,
    ) -> Timer:
        """Set a timer on this run's instance, in this run's thread.

        It is due ``delay`` after the runtime accepts it. When it is due, an
        event with ``content`` as its data starts a run of the instance:
        a string becomes ``{"message": content}``. ``key`` names the timer
        within the instance; without one, the step that sets it names it, so
        every call sets its own timer.

        Returns once the timer is committed. A replay of this step returns
        the same timer and sets nothing new.

        Raises:
            ValueError: ``delay`` is negative, or ``key`` is empty.
            InvalidTimerError: the runtime refused the key or thread.
            AgentInstancesUnavailableError: this run isn't an agent instance's
                run (``reason="not_an_instance"``), or the runtime doesn't
                offer timers by key (``reason="unsupported_runtime"``).
        """
        if not isinstance(delay, timedelta):
            raise TypeError(f"delay must be a timedelta, not {type(delay).__name__}")
        if delay < timedelta(0):
            raise ValueError(f"delay must not be negative, got {delay}")
        if key is not None and not key:
            raise ValueError("key must not be empty; pass None to name the timer by its step")
        data = _content(content)
        encoded = json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        delay_ms = delay // timedelta(milliseconds=1)
        turn = self._turn()
        worker = self._ctx._worker

        async def call(step_key: str) -> dict:
            try:
                native = await worker.set_instance_timer_async(
                    turn.run_id,
                    self._metadata(),
                    key,
                    delay_ms,
                    encoded,
                    step_key,
                    turn.conversation_id,
                )
            except Exception as error:
                code = _refusal_code(error)
                if code == _NOT_ENABLED:
                    return {"refused": _NOT_ENABLED}
                if code is not None:
                    _raise_refusal(code, error)
                raise
            return {"timer": _record_native(native)}

        recorded = await self._recorded(
            "timer_set",
            key or "auto",
            {"key": key, "delay_ms": delay_ms, "content": data},
            call,
        )
        if recorded.get("refused") == _NOT_ENABLED:
            raise _not_enabled()
        return _timer(recorded["timer"])
