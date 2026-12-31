"""Two attempts of one run on this worker are kept apart.

When a lease expires while its attempt still runs, the runtime hands the run
out again, and the same worker can get it. The two attempts share a run ID, so
the worker has to tell them apart by their lease.
"""

import asyncio
import importlib
from types import SimpleNamespace

import pytest

from agnt5 import Worker, function, state
from agnt5._serialization import serialize

# ``agnt5.function`` is also the decorator's name.
function_module = importlib.import_module("agnt5.function")

RUN_ID = "run-again"


class Native:
    """Records what reaches the runtime, with the lease it was sent under."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    def _record(self, event_type, metadata) -> None:
        self.sent.append((metadata.get("lease_id", ""), event_type))

    async def emit_event_async(self, **event):
        self._record(event["event_type"], event["metadata"])

    def emit_event_sync(self, **event):
        self._record(event["event_type"], event["metadata"])

    async def emit_event_batch_async(self, batch):
        for _, event_type, _, _, metadata, _ in batch:
            self._record(event_type, metadata)

    def queue_event(self, **event):
        self._record(event["event_type"], event["metadata"])

    def under(self, lease: str) -> list[str]:
        return [event_type for sent_under, event_type in self.sent if sent_under == lease]


def request(lease: str | None, name: str = "again", kind: str = "function"):
    metadata = {} if lease is None else {"dispatch_mode": "pull", "lease_id": lease}
    return SimpleNamespace(
        invocation_id=RUN_ID,
        input_data=serialize({}),
        runtime_context=None,
        metadata=metadata,
        session_id="",
        user_id="",
        attempt=0,
        is_streaming=False,
        component_name=name,
        component_type=kind,
    )


class Attempt:
    """What one attempt's handler did, and what lets it finish."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.finish = asyncio.Event()
        self.stops = 0
        self.stubborn = False
        self.fails = False

    async def body(self, ctx) -> str:
        self.started.set()
        try:
            await self.finish.wait()
        except asyncio.CancelledError:
            self.stops += 1
            if not self.stubborn:
                raise
            # Catches the cancel, and goes on until the test lets it finish.
            await self.finish.wait()
            ctx.logger.info("still here")
            ctx.progress(1)
            if self.fails:
                raise RuntimeError("late failure") from None
        return "done"


@pytest.fixture
async def harness(fake_native_core, monkeypatch):
    """Dispatch attempts the way the native worker does."""
    monkeypatch.setattr(function_module, "_FUNCTION_REGISTRY", {})
    attempts: list[Attempt] = []

    @function(name="again")
    async def again(ctx):
        attempt = Attempt()
        attempts.append(attempt)
        return await attempt.body(ctx)

    worker = Worker(service_name="attempts-test", functions=[again])
    worker._rust_worker = Native()
    worker._loop = asyncio.get_running_loop()
    handle = worker._create_message_handler()
    tasks = []

    async def dispatch(lease, **which):
        task = asyncio.ensure_future(handle(request(lease, **which)))
        tasks.append(task)
        count = len(attempts)
        while len(attempts) == count and not task.done():
            await asyncio.sleep(0)
        if len(attempts) > count:
            await attempts[-1].started.wait()
            return task, attempts[-1]
        return task, None

    async def cancel():
        worker._on_cancel(RUN_ID)
        await settle()

    yield SimpleNamespace(
        worker=worker, native=worker._rust_worker, dispatch=dispatch, cancel=cancel
    )
    for attempt in attempts:
        attempt.finish.set()
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def settle() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


async def test_the_end_of_an_older_attempt_leaves_the_newer_one_cancellable(harness):
    old_task, old = await harness.dispatch("lease-1")
    new_task, new = await harness.dispatch("lease-2")

    old.finish.set()
    await asyncio.wait({old_task}, timeout=1)
    await harness.cancel()

    assert new.stops == 1
    assert (await asyncio.wait_for(new_task, 1)).event_type == "run.cancelled"


async def test_a_new_lease_stops_the_attempt_that_lost_the_run(harness):
    old_task, old = await harness.dispatch("lease-1")
    before = harness.native.under("lease-1")
    new_task, new = await harness.dispatch("lease-2")

    answer = await asyncio.wait_for(old_task, 1)
    assert old.stops == 1
    # sdk-core sends the runtime nothing for this answer.
    assert (answer.success, answer.event_type) == (False, "run.cancelled")
    assert harness.native.under("lease-1") == before

    new.finish.set()
    assert (await asyncio.wait_for(new_task, 1)).event_type == "run.completed"
    assert new.stops == 0
    assert "function.completed" in harness.native.under("lease-2")
    assert harness.worker._inflight == {}


@pytest.mark.parametrize("fails", [False, True], ids=["returns", "raises"])
async def test_an_attempt_that_goes_on_after_it_was_replaced_sends_nothing(harness, fails):
    old_task, old = await harness.dispatch("lease-1")
    old.stubborn, old.fails = True, fails
    before = harness.native.under("lease-1")
    _, new = await harness.dispatch("lease-2")

    old.finish.set()
    answer = await asyncio.wait_for(old_task, 1)

    assert harness.native.under("lease-1") == before
    assert (answer.success, answer.event_type) == (False, "run.cancelled")
    await harness.cancel()
    assert new.stops == 1


async def test_a_cancel_stops_an_attempt_that_is_still_ending_only_once(harness):
    _, old = await harness.dispatch("lease-1")
    old.stubborn = True
    _, new = await harness.dispatch("lease-2")
    await settle()

    await harness.cancel()

    assert (old.stops, new.stops) == (1, 1)


@pytest.mark.parametrize("lease", ["lease-1", None], ids=["one-lease", "no-lease"])
async def test_dispatches_of_one_attempt_run_together_and_a_cancel_stops_all(harness, lease):
    _, first = await harness.dispatch(lease)
    _, second = await harness.dispatch(lease)
    await settle()
    assert (first.stops, second.stops) == (0, 0)

    await harness.cancel()

    assert (first.stops, second.stops) == (1, 1)


async def test_a_cancelled_run_still_sends_what_its_cleanup_reports(harness):
    task, attempt = await harness.dispatch("lease-1")
    attempt.stubborn = True
    before = len(harness.native.under("lease-1"))

    await harness.cancel()
    attempt.finish.set()
    await asyncio.wait_for(task, 1)

    assert "function.completed" in harness.native.under("lease-1")[before:]


async def test_attempts_keep_their_reads_of_durable_state_apart(harness, monkeypatch):
    """A replaced attempt's reads can't be kept any more. The new attempt must
    not try to, nor lose its own when the old one ends."""
    kept = []

    class Session:
        def __init__(self, lease):
            self.lease = lease

        async def flush(self):
            kept.append(self.lease)

    monkeypatch.setattr(state, "_InstanceSession", lambda worker, run_id, meta: Session(meta["lease_id"]))
    sessions = []

    async def read_state(self, ctx):
        sessions.append(state._InstanceState(ctx))
        return await body(self, ctx)

    body = Attempt.body
    monkeypatch.setattr(Attempt, "body", read_state)

    old_task, old = await harness.dispatch("lease-1")
    new_task, new = await harness.dispatch("lease-2")
    await asyncio.wait_for(old_task, 1)
    new.finish.set()
    await asyncio.wait_for(new_task, 1)

    assert set(kept) == {"lease-2"}
