"""Timers on an agent instance, set and cancelled by key from its runs.

``ctx.timers.set`` asks the runtime for one timer on the run's own instance,
in the run's own thread. The runtime fixes the due time from its own clock
and names the timer from the run and the setting step, so a retry of the
step returns the timer it first set. ``ctx.timers.cancel`` cancels one by
key, whichever run set it. Each call is also a recorded step: a replay
returns the recorded result without asking again.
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
    TimerAlreadyTakenError,
    TimerLimitError,
    TimerNotFoundError,
    TimerTooFarError,
    TimerTooLargeError,
)

__all__ = ["Timer", "TimerState"]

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
    # datetime holds microseconds, so the runtime's nanoseconds are truncated.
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


# sdk-core's codes for a request the runtime refused as malformed.
_INVALID_CODES = frozenset({"INVALID_INPUT", "INVALID_MESSAGE", "INVALID_STATE"})

#: The outcomes a cancel can answer.
_CANCEL_OUTCOMES = frozenset(
    {"cancelled_pending", "cancelled_fired", "already_taken", "already_cancelled", "not_found"}
)


def _raise_refusal(code: str, error: BaseException) -> None:
    """Raise the typed error for a refusal. ``code`` and whether it can be
    retried are sdk-core's, as the native client passed them, and so are the
    numbers a timer limit's refusal names."""
    message = str(error.args[1]) if len(error.args) > 1 else str(error)
    retryable = bool(error.args[2]) if len(error.args) > 2 else False
    refusal = error.args[3] if len(error.args) > 3 and error.args[3] else {}
    if code == "TIMER_TOO_FAR":
        raise TimerTooFarError(
            _from_ns(int(refusal.get("due_at_ns", 0))),
            timedelta(milliseconds=int(refusal.get("longest_delay_ms", 0))),
        ) from error
    if code == "TIMER_LIMIT_REACHED":
        raise TimerLimitError(int(refusal.get("limit", 0))) from error
    if code == "TIMER_TOO_LARGE":
        raise TimerTooLargeError(
            int(refusal.get("size_bytes", 0)), int(refusal.get("limit_bytes", 0))
        ) from error
    if code == "STALE_AUTHORITY":
        raise ActivationError(ActivationErrorCode.STALE_AUTHORITY, message) from error
    if code in _INVALID_CODES:
        raise InvalidTimerError(message) from error
    raise AgentEventError(message, code=code, retryable=retryable) from error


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


class _InstanceSteps:
    """What ``ctx.timers`` and ``ctx.crons`` share: the run's instance turn,
    its lease authority, and running a call once as a recorded step."""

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

        ``call`` gets the step's stable key within the run, which the runtime
        uses to name what it sets, so a retried step lands on the same timer
        or cron even when the run's steps aren't recorded.

        The run's reads of durable state that no change carried are kept
        first, as before an activation begins: a timer is durable, so a later
        attempt must read what this one read before setting it. When they
        can't be kept, the call fails and nothing is set.
        """
        from ..state import keep_pending_reads

        await keep_pending_reads(self._ctx.run_id)
        step_key = self._ctx.allocate_activation_key(kind, name)
        trace = getattr(self._ctx, "_trace_metadata", None) or {}
        # The step key's ordinal counts within its parent activation only, so
        # two tool calls in one run can each get "timer_set:auto:0". The
        # runtime names what it sets from the key it is sent, so that key
        # names the parent too, which is stable across retries and replays.
        active = getattr(self._ctx, "activation", None)
        parent_id = (
            active.activation_id if active is not None else trace.get("parent_activation_id", "")
        )
        request_key = f"{parent_id}/{step_key}" if parent_id else step_key
        client = getattr(self._ctx, "_activation_client", None)
        if trace.get("durable_activation_v1") != "true" or client is None:
            return await call(request_key)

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
            lambda: call(request_key),
            encode_output=serialize,
            decode_output=deserialize,
            latency_ms=lambda: int((time.monotonic() - started) * 1000),
            failure_error_code=f"{kind.upper()}_FAILED",
            # The runtime answers a retried step with what the first one did.
            failure_retryable=True,
            failure_external_outcome_certainty="UNKNOWN",
        )
        return recorded


class _RunTimers(_InstanceSteps):
    """The timers of the run's own agent instance, as ``ctx.timers``."""

    async def set(
        self,
        delay: timedelta,
        content: Union[str, Mapping[str, Any]],
        *,
        key: Optional[str] = None,
    ) -> Timer:
        """Set a timer on this run's instance, in this run's thread.

        It is due ``delay`` after the runtime accepts it, and at least a
        minute after: a shorter delay is moved up to a minute, and the
        returned timer's ``due_at`` shows when it is due. When it is due, an
        event with ``content`` as its data starts a run of the instance:
        a string becomes ``{"message": content}``. ``key`` names the timer
        within the instance; without one, the step that sets it names it, so
        every call sets its own timer.

        Returns once the timer is committed. A replay of this step returns
        the same timer and sets nothing new.

        Raises:
            ValueError: ``delay`` is negative, or ``key`` is empty.
            InvalidTimerError: the runtime refused the key or thread.
            TimerTooFarError: ``delay`` is past the longest delay, 400 days.
            TimerLimitError: the instance already has its pending limit, 100
                timers, pending, and ``key`` names none of them.
            TimerTooLargeError: ``content`` is over the content limit, 16 KiB.
            AgentEventError: the runtime couldn't take the request now;
                ``retryable`` says whether the same call can succeed later.
            AgentInstancesUnavailableError: this run isn't an agent instance's
                run (``reason="not_an_instance"``), or the runtime doesn't
                offer timers by key (``reason="unsupported_runtime"``).
            AgentInstanceError: the run's earlier reads of ``ctx.state``
                couldn't be kept first; nothing was set, and ``retryable``
                says whether the same call can succeed later.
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

    async def cancel(self, key: str) -> Timer:
        """Cancel the timer with ``key`` on this run's instance.

        Finds the timer whichever run set it. A timer that has fired but whose
        event no run has taken yet is cancelled too, and its event withdrawn.
        Returns the timer, now cancelled; one already cancelled is returned
        unchanged. A replay of this step returns what the first cancel found.

        Raises:
            ValueError: ``key`` is empty.
            TimerNotFoundError: no timer on the instance has had this key.
            TimerAlreadyTakenError: a run already took the timer's event.
            AgentInstancesUnavailableError: as for ``set``.
            AgentInstanceError: as for ``set``; nothing was cancelled.
        """
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a non-empty string")
        turn = self._turn()
        worker = self._ctx._worker

        async def call(step_key: str) -> dict:
            try:
                native = await worker.cancel_instance_timer_async(
                    turn.run_id, self._metadata(), key, step_key
                )
            except Exception as error:
                code = _refusal_code(error)
                if code == _NOT_ENABLED:
                    return {"refused": _NOT_ENABLED}
                if code is not None:
                    _raise_refusal(code, error)
                raise
            timer = native.timer
            return {
                "outcome": native.outcome,
                "timer": _record_native(timer) if timer is not None else None,
            }

        recorded = await self._recorded("timer_cancel", key, {"key": key}, call)
        if recorded.get("refused") == _NOT_ENABLED:
            raise _not_enabled()
        outcome = recorded["outcome"]
        if outcome not in _CANCEL_OUTCOMES:
            raise AgentEventError(
                f"The runtime answered the cancel of {key!r} with an outcome this SDK "
                f"doesn't know ({outcome!r}); upgrade the SDK.",
                code="INTERNAL_ERROR",
            )
        if outcome == "not_found":
            raise TimerNotFoundError(key)
        timer = _timer(recorded["timer"])
        if outcome == "already_taken":
            raise TimerAlreadyTakenError(key, timer.taken_by_run_id or "")
        return timer
