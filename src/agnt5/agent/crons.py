"""Crons on an agent instance, set, cancelled and listed by key from its runs.

``ctx.crons.set`` asks the runtime for a recurring cron on the run's own
instance: a five-field expression in an IANA time zone. Setting a key in use
replaces that cron from its next occurrence. ``ctx.crons.cancel`` cancels one
by key, whichever run set it, and ``ctx.crons.list`` lists the instance's
crons. A set and a cancel are recorded steps: a replay returns the recorded
result, refusals included, without asking again.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Mapping, Optional, Union, get_args

from ..exceptions import (
    ActivationError,
    ActivationErrorCode,
    AgentEventError,
    AgentInstancesUnavailableError,
    CronLimitError,
    CronNotFoundError,
    CronTooLargeError,
    InvalidCronError,
)
from .timers import _content, _from_ns, _InstanceSteps

__all__ = ["Cron", "MissedFire"]

MissedFire = Literal["fire_once", "skip"]

_MISSED_FIRES = frozenset(get_args(MissedFire))

# The runtime answered that it doesn't offer crons. Recorded as the step's
# result, so a replay reaches the same answer without asking again.
_NOT_ENABLED = "INSTANCE_CRONS_NOT_ENABLED"

# sdk-core's codes for a request the runtime refused as malformed.
_INVALID_CODES = frozenset({"INVALID_INPUT", "INVALID_MESSAGE", "INVALID_STATE"})


@dataclass(frozen=True)
class Cron:
    """A recurring cron on an agent instance."""

    key: str
    cron: str
    """Five fields: minute, hour, day of month, month and day of week."""
    timezone: str
    """The IANA time zone its occurrences are read in."""
    content: Mapping[str, Any]
    """The data of the event each occurrence delivers."""
    thread_id: Optional[str]
    """The thread every occurrence joins; ``None`` starts a new one each time."""
    missed: MissedFire
    version: int
    """Goes up on each replacement; setting the same definition keeps it."""
    next_occurrence_at: Optional[datetime]
    """Its next occurrence, in UTC; ``None`` when there is none ahead."""
    last_fired_at: Optional[datetime]
    """The first scheduled occurrence of its last event, in UTC; ``None``
    before it first fires."""
    set_by_run_id: Optional[str]
    """The run that set it; ``None`` when the API set it."""


def _record_native(native: Any) -> dict:
    """The JSON a step records for a cron the runtime answered."""
    content = bytes(native.content or b"")
    return {
        "key": native.key,
        "cron": native.cron,
        "timezone": native.timezone,
        "content": json.loads(content) if content else {},
        "thread_id": native.thread_id or None,
        "missed": native.missed,
        "version": int(native.version),
        "next_occurrence_ns": native.next_occurrence_ns,
        "last_fired_ns": native.last_fired_ns,
        "set_by_run_id": native.set_by_run_id or None,
    }


def _cron(recorded: Mapping[str, Any]) -> Cron:
    next_ns = recorded.get("next_occurrence_ns")
    last_ns = recorded.get("last_fired_ns")
    return Cron(
        key=recorded["key"],
        cron=recorded["cron"],
        timezone=recorded["timezone"],
        content=recorded["content"],
        thread_id=recorded.get("thread_id"),
        missed=recorded["missed"],
        version=recorded["version"],
        next_occurrence_at=_from_ns(next_ns) if next_ns else None,
        last_fired_at=_from_ns(last_ns) if last_ns else None,
        set_by_run_id=recorded.get("set_by_run_id"),
    )


def _native_error_class() -> Optional[type]:
    try:
        from .._core import InstanceCronError
    except ImportError:  # pragma: no cover - the extension is always built in a worker
        return None
    return InstanceCronError


def _refusal_code(error: BaseException) -> Optional[str]:
    """The stable code of a refusal from the native client, if it is one."""
    native = _native_error_class()
    if native is None or not isinstance(error, native) or not error.args:
        return None
    return str(error.args[0])


def _raise_refusal(code: str, error: BaseException) -> None:
    """Raise the typed error for a refusal. ``code`` and whether it can be
    retried are sdk-core's, as the native client passed them."""
    message = str(error.args[1]) if len(error.args) > 1 else str(error)
    retryable = bool(error.args[2]) if len(error.args) > 2 else False
    if code == "STALE_AUTHORITY":
        raise ActivationError(ActivationErrorCode.STALE_AUTHORITY, message) from error
    if code in _INVALID_CODES:
        raise InvalidCronError(message) from error
    raise AgentEventError(message, code=code, retryable=retryable) from error


def _not_enabled() -> AgentInstancesUnavailableError:
    return AgentInstancesUnavailableError(
        "unsupported_runtime",
        "Crons aren't enabled on the runtime this worker is connected to: "
        "the feature is off there, or the runtime is older than this SDK.",
    )


def _unknown_outcome(what: str, key: str, outcome: Any) -> AgentEventError:
    return AgentEventError(
        f"The runtime answered the {what} of cron {key!r} with an outcome this SDK "
        f"doesn't know ({outcome!r}); upgrade the SDK.",
        code="INTERNAL_ERROR",
    )


def _non_empty(value: Any, argument: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{argument} must be a str, not {type(value).__name__}")
    if not value:
        raise ValueError(f"{argument} must not be empty")
    return value


def _check_cron_arguments(key: Any, cron: Any, timezone: Any, thread_id: Any, missed: Any) -> None:
    """The checks a set makes before asking the runtime, on a run and on the
    instance handle alike."""
    _non_empty(key, "key")
    for argument, value in (("cron", cron), ("timezone", timezone)):
        if not isinstance(value, str):
            raise TypeError(f"{argument} must be a str, not {type(value).__name__}")
    if thread_id is not None:
        _non_empty(thread_id, "thread_id")
    if missed not in _MISSED_FIRES:
        raise ValueError(f'missed must be "fire_once" or "skip", not {missed!r}')


class _RunCrons(_InstanceSteps):
    """The crons of the run's own agent instance, as ``ctx.crons``."""

    async def _call(self, call: Any) -> Any:
        """Await a native call, turning its refusals into typed errors.

        Returns ``None`` when the runtime doesn't offer crons, which a
        recorded step keeps as its result."""
        try:
            return await call
        except Exception as error:
            code = _refusal_code(error)
            if code == _NOT_ENABLED:
                return None
            if code is not None:
                _raise_refusal(code, error)
            raise

    async def set(
        self,
        key: str,
        *,
        cron: str,
        timezone: str,
        content: Union[str, Mapping[str, Any]],
        thread_id: Optional[str] = None,
        missed: MissedFire = "fire_once",
    ) -> Cron:
        """Set a cron on this run's instance, or replace the one with ``key``.

        Each occurrence of ``cron``, read in ``timezone``, adds an event with
        ``content`` as its data: a string becomes ``{"message": content}``.
        A replacement applies from the first occurrence after it is set.
        ``thread_id`` names one thread every occurrence joins; ``None`` starts
        a new thread each time. ``missed`` says what happens to occurrences
        fired late: ``"fire_once"`` adds one event for all of them, ``"skip"``
        adds none.

        Returns once the cron is committed, with its next occurrence. A replay
        of this step returns the same answer and sets nothing new.

        Raises:
            ValueError: ``key`` or ``thread_id`` is empty, or ``missed`` is
                neither ``"fire_once"`` nor ``"skip"``.
            InvalidCronError: the runtime refused the expression, time zone
                or key.
            CronLimitError: the instance already has the cron limit.
            CronTooLargeError: ``content`` is over the content limit.
            AgentEventError: the runtime couldn't take the request now;
                ``retryable`` says whether the same call can succeed later.
            AgentInstancesUnavailableError: this run isn't an agent instance's
                run (``reason="not_an_instance"``), or the runtime doesn't
                offer crons (``reason="unsupported_runtime"``).
        """
        _check_cron_arguments(key, cron, timezone, thread_id, missed)
        data = _content(content)
        encoded = json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        turn = self._turn()
        worker = self._ctx._worker

        async def call(step_key: str) -> dict:
            native = await self._call(
                worker.set_instance_cron_async(
                    turn.run_id,
                    self._metadata(),
                    key,
                    cron,
                    timezone,
                    encoded,
                    thread_id,
                    missed,
                    step_key,
                )
            )
            if native is None:
                return {"refused": _NOT_ENABLED}
            # A refused set is recorded like a committed one, so a replay
            # refuses the same way without asking again.
            return {
                "outcome": native.outcome,
                "cron": _record_native(native.cron) if native.cron is not None else None,
                "reason": native.reason,
                "limit": native.limit,
                "size_bytes": native.size_bytes,
                "limit_bytes": native.limit_bytes,
            }

        recorded = await self._recorded(
            "cron_set",
            key,
            {
                "key": key,
                "cron": cron,
                "timezone": timezone,
                "content": data,
                "thread_id": thread_id,
                "missed": missed,
            },
            call,
        )
        if recorded.get("refused") == _NOT_ENABLED:
            raise _not_enabled()
        outcome = recorded["outcome"]
        if outcome in ("set", "unchanged") and recorded.get("cron") is not None:
            return _cron(recorded["cron"])
        if outcome == "invalid":
            raise InvalidCronError(recorded.get("reason") or "refused")
        if outcome == "limit_reached":
            raise CronLimitError(int(recorded.get("limit") or 0))
        if outcome == "too_large":
            raise CronTooLargeError(
                int(recorded.get("size_bytes") or 0), int(recorded.get("limit_bytes") or 0)
            )
        raise _unknown_outcome("set", key, outcome)

    async def cancel(self, key: str) -> Cron:
        """Cancel the cron with ``key`` on this run's instance.

        Finds the cron whichever run set it. No later occurrence fires, and
        its events still waiting are withdrawn. Returns the cron, now
        cancelled; one already cancelled is returned unchanged. A replay of
        this step returns what the first cancel found.

        Raises:
            ValueError: ``key`` is empty.
            CronNotFoundError: no cron on the instance has this key.
            AgentInstancesUnavailableError: as for ``set``.
        """
        _non_empty(key, "key")
        turn = self._turn()
        worker = self._ctx._worker

        async def call(step_key: str) -> dict:
            native = await self._call(
                worker.cancel_instance_cron_async(turn.run_id, self._metadata(), key, step_key)
            )
            if native is None:
                return {"refused": _NOT_ENABLED}
            return {
                "outcome": native.outcome,
                "cron": _record_native(native.cron) if native.cron is not None else None,
            }

        recorded = await self._recorded("cron_cancel", key, {"key": key}, call)
        if recorded.get("refused") == _NOT_ENABLED:
            raise _not_enabled()
        outcome = recorded["outcome"]
        if outcome == "not_found":
            raise CronNotFoundError(key)
        if outcome in ("cancelled", "already_cancelled") and recorded.get("cron") is not None:
            return _cron(recorded["cron"])
        raise _unknown_outcome("cancel", key, outcome)

    async def list(self) -> list[Cron]:
        """The crons of this run's instance, by key.

        A recorded step: a replay returns the crons the first call found, so
        a run that branches on them takes the same path.

        Raises:
            AgentInstancesUnavailableError: as for ``set``.
        """
        turn = self._turn()
        worker = self._ctx._worker

        async def call(step_key: str) -> dict:
            natives = await self._call(
                worker.list_instance_crons_async(turn.run_id, self._metadata())
            )
            if natives is None:
                return {"refused": _NOT_ENABLED}
            return {"crons": [_record_native(native) for native in natives]}

        recorded = await self._recorded("cron_list", "list", {}, call)
        if recorded.get("refused") == _NOT_ENABLED:
            raise _not_enabled()
        return [_cron(record) for record in recorded["crons"]]
