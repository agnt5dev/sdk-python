"""Measure how far behind the worker runs, for sdk-core's slot limit.

sdk-core lets a worker take more than its base limit of runs at once, up to
a ceiling, only while the worker keeps up. Agent runs mostly wait on model
and tool calls, so a worker serving them resumes a sleeping task within a few
milliseconds. When runs keep it busy, work starts late, and sdk-core stops
growing and retires the extra slots.

Two places can fall behind. The event loop runs async handlers, and resumes
a sleeping task late when code holds it. The default executor runs sync
handlers on its threads, off the loop, so when every thread is busy a run
waits there while the loop looks idle. The probe times both and reports the
larger delay.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Callable

logger = logging.getLogger(__name__)

# sdk-core treats reports older than 2 seconds as lag, so several reports a
# second keep a healthy worker's limit up, while costing one short wakeup.
LAG_REPORT_INTERVAL_SECONDS = 0.25

# Kept as module names so tests can drive the probe with a fake clock.
_now = time.monotonic
_sleep = asyncio.sleep


def _noop() -> None:
    return None


async def report_event_loop_lag(
    report: Callable[[float], None],
    interval: float | None = None,
) -> None:
    """Report, every ``interval``, how far behind the loop and executor run.

    Each report is the larger of how late a sleep on the loop woke up and how
    long a no-op waited for a thread in the default executor. If ``report``
    raises, the probe stops; sdk-core then sees no reports and keeps the
    worker at its base.
    """
    loop = asyncio.get_running_loop()
    while True:
        wait = LAG_REPORT_INTERVAL_SECONDS if interval is None else interval
        started = _now()
        await _sleep(wait)
        loop_lag = _now() - started - wait
        handed_off = _now()
        await loop.run_in_executor(None, _noop)
        executor_lag = _now() - handed_off
        try:
            report(max(0.0, loop_lag, executor_lag))
        except Exception:
            logger.warning("Stopped reporting the worker's lag to sdk-core", exc_info=True)
            return
