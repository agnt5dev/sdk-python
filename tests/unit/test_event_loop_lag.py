"""The worker reports its event loop's lag, which caps its slots in sdk-core."""

import asyncio
import time

import pytest

from agnt5.worker._lag import report_event_loop_lag


@pytest.mark.asyncio
async def test_an_idle_loop_reports_little_lag():
    reports = []
    probe = asyncio.create_task(report_event_loop_lag(reports.append, interval=0.01))
    await asyncio.sleep(0.1)
    probe.cancel()

    assert len(reports) >= 3
    assert max(reports) < 0.05


@pytest.mark.asyncio
async def test_a_loop_kept_busy_with_code_reports_the_delay():
    """A run that holds the loop with code delays every other task on it,
    and the probe sees that as lag."""
    reports = []
    probe = asyncio.create_task(report_event_loop_lag(reports.append, interval=0.01))
    await asyncio.sleep(0.02)
    time.sleep(0.2)
    await asyncio.sleep(0.03)
    probe.cancel()

    assert max(reports) >= 0.15


@pytest.mark.asyncio
async def test_the_probe_stops_when_cancelled():
    reports = []
    probe = asyncio.create_task(report_event_loop_lag(reports.append, interval=0.01))
    await asyncio.sleep(0.03)
    probe.cancel()
    with pytest.raises(asyncio.CancelledError):
        await probe
    count = len(reports)
    await asyncio.sleep(0.05)

    assert len(reports) == count


@pytest.mark.asyncio
async def test_a_running_worker_reports_its_lag_to_the_native_layer(fake_native_core, monkeypatch):
    """The probe runs while the native worker runs, and stops with it."""
    from agnt5 import Worker
    from agnt5.worker import _lag

    monkeypatch.setattr(_lag, "LAG_REPORT_INTERVAL_SECONDS", 0.01)
    worker = Worker(service_name="lag-test")
    native = worker._rust_worker
    reports = []
    for name in ("set_components", "set_service_metadata", "set_entity_state_manager",
                 "set_event_loop", "set_message_handler", "set_cancel_handler", "initialize"):
        setattr(native, name, lambda *args: None)
    native.report_runtime_lag = reports.append

    async def run():
        await asyncio.sleep(0.1)

    native.run = run
    monkeypatch.setattr(worker, "_discover_components", lambda: [])
    monkeypatch.setattr(worker, "_print_startup_banner", lambda components: None)

    await worker.run()
    count = len(reports)
    await asyncio.sleep(0.05)

    assert count >= 3
    assert len(reports) == count
