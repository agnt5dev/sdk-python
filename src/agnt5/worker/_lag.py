"""Measure how late the worker's event loop runs, for sdk-core's slot limit.

sdk-core lets a worker take more than its base limit of runs at once, up to
a ceiling, only while the event loop keeps up. Agent runs mostly wait on
model and tool calls, so a loop serving them resumes a sleeping task within a
few milliseconds. When runs keep it busy with code, the task resumes late,
and sdk-core stops growing and retires the extra slots.
"""

from __future__ import annotations

import asyncio
from typing import Callable

# sdk-core treats reports older than 2 seconds as lag, so several reports a
# second keep a healthy worker's limit up, while costing one short wakeup.
LAG_REPORT_INTERVAL_SECONDS = 0.25


async def report_event_loop_lag(
    report: Callable[[float], None],
    interval: float | None = None,
) -> None:
    """Report, every ``interval``, how late a sleep on this loop woke up."""
    if interval is None:
        interval = LAG_REPORT_INTERVAL_SECONDS
    loop = asyncio.get_running_loop()
    while True:
        started = loop.time()
        await asyncio.sleep(interval)
        report(max(0.0, loop.time() - started - interval))
