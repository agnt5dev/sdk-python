"""The probe that tells sdk-core how far behind the worker runs."""

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from agnt5.worker import _lag
from agnt5.worker._lag import report_event_loop_lag


class _Stop(Exception):
    pass


def _fake_clock(monkeypatch, wake_delays):
    """Drive the probe with a clock that moves only when it sleeps, each
    sleep waking late by the next of ``wake_delays``."""
    now = [100.0]

    async def sleep(seconds):
        now[0] += seconds + wake_delays.pop(0)

    monkeypatch.setattr(_lag, "_now", lambda: now[0])
    monkeypatch.setattr(_lag, "_sleep", sleep)


def _stop_after(count, reports):
    def report(lag):
        reports.append(lag)
        if len(reports) == count:
            raise _Stop

    return report


async def test_an_on_time_wake_reports_no_lag_and_a_late_one_reports_its_delay(monkeypatch):
    _fake_clock(monkeypatch, [0.0, 0.03])
    reports = []

    await report_event_loop_lag(_stop_after(2, reports), interval=0.25)

    assert reports == pytest.approx([0.0, 0.03])


async def test_the_production_interval_is_not_counted_as_lag(monkeypatch):
    _fake_clock(monkeypatch, [0.0])
    reports = []

    await report_event_loop_lag(_stop_after(1, reports))

    assert reports == pytest.approx([0.0])


async def test_a_busy_loop_reports_the_delay():
    reports = []
    probe = asyncio.create_task(report_event_loop_lag(reports.append, interval=0.01))
    await asyncio.sleep(0.02)
    time.sleep(0.2)  # a run holding the loop with code
    await asyncio.sleep(0.05)
    probe.cancel()

    assert max(reports) >= 0.15


async def test_busy_executor_threads_report_the_delay_while_the_loop_is_idle():
    """Sync handlers run in the default executor; when its threads are all
    taken, a new run waits there, so the probe must see it."""
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
    reports = []
    busy = loop.run_in_executor(None, time.sleep, 0.3)
    probe = asyncio.create_task(report_event_loop_lag(reports.append, interval=0.01))
    await busy
    await asyncio.sleep(0.05)
    probe.cancel()

    assert max(reports) >= 0.2


async def test_the_probe_stops_when_cancelled():
    reports = []
    probe = asyncio.create_task(report_event_loop_lag(reports.append, interval=0.01))
    await asyncio.sleep(0.05)
    probe.cancel()
    with pytest.raises(asyncio.CancelledError):
        await probe
    count = len(reports)
    await asyncio.sleep(0.05)

    assert len(reports) == count


async def test_a_failing_report_stops_the_probe_without_raising(monkeypatch):
    _fake_clock(monkeypatch, [0.0, 0.0])

    def report(lag):
        raise RuntimeError("native layer gone")

    await report_event_loop_lag(report, interval=0.25)


def _fake_running_worker(worker, native_run):
    native = worker._rust_worker
    for name in ("set_components", "set_service_metadata", "set_entity_state_manager",
                 "set_event_loop", "set_message_handler", "set_cancel_handler", "initialize"):
        setattr(native, name, lambda *args: None)
    reports = []
    native.report_runtime_lag = reports.append
    native.run = native_run
    worker._discover_components = lambda: []
    worker._print_startup_banner = lambda components: None
    return reports


@pytest.mark.parametrize("outcome", ["returns", "raises", "is-cancelled"])
async def test_a_running_worker_reports_its_lag_and_stops_when_its_run_ends(
    fake_native_core, monkeypatch, outcome
):
    from agnt5 import Worker

    monkeypatch.setattr(_lag, "LAG_REPORT_INTERVAL_SECONDS", 0.01)
    worker = Worker(service_name="lag-test")
    finish = asyncio.Event()

    async def native_run():
        await finish.wait()
        if outcome == "raises":
            raise RuntimeError("worker lost its connection")

    reports = _fake_running_worker(worker, native_run)
    running = asyncio.create_task(worker.run())
    for _ in range(200):
        if len(reports) >= 2:
            break
        await asyncio.sleep(0.01)
    assert len(reports) >= 2, "a running worker sent no lag reports"

    if outcome == "is-cancelled":
        running.cancel()
    else:
        finish.set()
    try:
        await asyncio.wait_for(running, timeout=5)
    except (RuntimeError, asyncio.CancelledError):
        pass
    count = len(reports)
    await asyncio.sleep(0.05)

    assert len(reports) == count, "the probe kept reporting after the run ended"
