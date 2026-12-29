"""The time a run reads with ``ctx.now()``."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from .progress import current_execution

# What names a recorded read in the run: its kind and name, before its position.
NOW_KIND = "now"
NOW_NAME = "clock"

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_NS_PER_MS = 1_000_000
_I64_MAX = 2**63 - 1


def instant(ns: int) -> datetime:
    """The UTC time ``ns`` nanoseconds after the epoch, to the millisecond."""
    return _EPOCH + timedelta(milliseconds=ns // _NS_PER_MS)


def _run_time_ns(metadata: Optional[dict[str, str]]) -> Optional[int]:
    value = (metadata or {}).get("run_time_ns")
    # int() also takes signs, spaces, underscores and other scripts' digits.
    if not isinstance(value, str) or not (value.isascii() and value.isdigit()):
        return None
    # Nanoseconds since the epoch fit 64 bits, so anything longer isn't a time.
    if len(value) > 19 or int(value) > _I64_MAX:
        return None
    return int(value)


class RunClock:
    """One dispatch's clock, shared by every context the dispatch makes.

    Shared because the run's time must not go back between them, and because
    a read is known by its position among all the run's reads.
    """

    def __init__(
        self, metadata: Optional[dict[str, str]] = None, *, arrived_ns: Optional[int] = None
    ) -> None:
        self._run_time_ns = _run_time_ns(metadata)
        # The steady clock when the run's time was handed over. The machine's
        # own clock can be wrong or change; the steady one only moves on.
        self._arrived_ns = time.monotonic_ns() if arrived_ns is None else arrived_ns
        self._last_ns = 0
        self._ordinals: dict[str, int] = {}
        self._lock = threading.Lock()
        # The context a workflow was called directly from. That workflow has no
        # run of its own, so its reads are made and recorded in the caller's.
        self.caller: Any = None

    def read(self) -> int:
        """The run's time now, cut to the millisecond as it is recorded, so
        the first read returns exactly what a replay of it does."""
        if self._run_time_ns is None:
            now = time.time_ns()
        else:
            now = self._run_time_ns + time.monotonic_ns() - self._arrived_ns
        return self.observe(now - now % _NS_PER_MS)

    def observe(self, ns: int) -> int:
        """Take ``ns`` as read, and return it or the latest read if later."""
        with self._lock:
            self._last_ns = max(self._last_ns, ns)
            return self._last_ns

    def next_ordinal(self, parent: str = "") -> int:
        """The position of the next read under ``parent``, from 0."""
        with self._lock:
            ordinal = self._ordinals.get(parent, 0)
            self._ordinals[parent] = ordinal + 1
            return ordinal


def run_clock_for(run_id: str, metadata: Optional[dict[str, str]], parent: Any) -> RunClock:
    """The clock for a new context of ``run_id``: its dispatch's, or outside a
    worker the one of ``parent`` or of the context it is made under."""
    execution = current_execution()
    if execution is not None:
        clock = execution.run_clocks.get(run_id)
        if clock is None:
            clock = RunClock(metadata, arrived_ns=execution.arrived_ns)
            execution.run_clocks[run_id] = clock
        return clock
    from .context import get_current_context

    for context in (parent, get_current_context()):
        inherited = getattr(context, "_run_clock", None)
        if isinstance(inherited, RunClock) and getattr(context, "run_id", None) == run_id:
            return inherited
    return RunClock(metadata)
