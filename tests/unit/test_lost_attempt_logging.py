"""A run whose attempt the runtime took away is not logged or reported as failed.

When a run is cancelled, or another attempt takes over its lease, the runtime
refuses this attempt's next durable call with ``STALE_AUTHORITY``. The run's
status is already settled elsewhere, so the worker logs the attempt as
cancelled or superseded, sends no completion for it, and never logs
``run.failed``.
"""

import asyncio
import logging
from types import SimpleNamespace

import pytest

from agnt5._serialization import serialize
from agnt5.exceptions import ActivationError, ActivationErrorCode
from agnt5.progress import Execution, current_execution
from agnt5.worker import _core as worker_core
from agnt5.worker._executors import ExecutorMixin


class _Executor(ExecutorMixin):
    def __init__(self) -> None:
        self._entity_state_adapter = object()
        self._checkpoint_client = None
        self._rust_worker = None
        self.service_name = "test"


def _request(mode: str, component_type: str = "workflow"):
    metadata = {"dispatch_mode": "pull", "lease_id": "lease-1"} if mode == "pull" else {}
    return SimpleNamespace(
        invocation_id="run-lost",
        input_data=serialize({}),
        runtime_context=None,
        metadata=metadata,
        session_id="",
        user_id="",
        attempt=0,
        is_streaming=False,
        component_name="lost",
        component_type=component_type,
    )


def _stale_authority() -> ActivationError:
    return ActivationError(
        ActivationErrorCode.STALE_AUTHORITY,
        "stale activation authority for act-1: request attempt=1, current attempt=1",
        activation_id="act-1",
        attempt=1,
    )


@pytest.fixture
def run_lines():
    """The worker's ``run.*`` log lines, with their levels."""
    lines: list[tuple[int, str]] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            message = record.getMessage()
            if message.startswith("run."):
                lines.append((record.levelno, message))

    target = logging.getLogger("agnt5.worker._executors")
    handler = Capture(level=logging.DEBUG)
    previous = target.level
    target.addHandler(handler)
    target.setLevel(logging.DEBUG)
    try:
        yield lines
    finally:
        target.removeHandler(handler)
        target.setLevel(previous)


@pytest.fixture
def emitted(monkeypatch):
    """Event types the run queued for the journal."""
    from agnt5.function import FunctionContext
    from agnt5.workflow import WorkflowContext

    types: list[str] = []

    async def capture(self, event):
        types.append(event.event_type)

    async def capture_batch(self, events):
        types.extend(event.event_type for event in events)

    for context in (WorkflowContext, FunctionContext):
        monkeypatch.setattr(context, "emit_async", capture)
        monkeypatch.setattr(context, "emit_batch_async", capture_batch)
    return types


def _assert_no_failure(lines, emitted):
    assert not [line for _, line in lines if line.startswith("run.failed")]
    assert "run.failed" not in emitted
    assert "workflow.failed" not in emitted
    assert "function.failed" not in emitted


async def _run_workflow(handler, mode: str):
    request = _request(mode)
    return await _Executor()._execute_workflow(
        SimpleNamespace(name="lost", handler=handler), request.input_data, request
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["pull", "push"])
async def test_refused_authority_logs_the_workflow_attempt_as_superseded(mode, run_lines, emitted):
    async def handler(ctx):
        raise _stale_authority()

    response = await _run_workflow(handler, mode)

    assert not [line for _, line in run_lines if line.startswith("run.failed")]
    superseded = [(level, line) for level, line in run_lines if line.startswith("run.superseded")]
    assert len(superseded) == 1
    level, line = superseded[0]
    assert level == logging.WARNING
    assert "run_id=run-lost" in line and "type=workflow" in line
    assert "STALE_AUTHORITY" in line
    if mode == "pull":
        # sdk-core sends no CompleteJob for a run.cancelled response: it only
        # releases the run, so nothing is sent against the lease fence.
        _assert_no_failure(run_lines, emitted)
        assert response is not None
        assert response is not None and response.event_type == "run.cancelled"
        assert response.success is False
    else:
        # A push attempt still reports through the journal as before; the
        # runtime fences it. Only the worker's own log changes.
        assert response is None


@pytest.mark.asyncio
async def test_refusal_wrapped_by_the_handler_or_a_task_group_is_still_seen(run_lines, emitted):
    async def handler(ctx):
        async def refused():
            raise _stale_authority()

        try:
            async with asyncio.TaskGroup() as group:
                group.create_task(refused())
        except BaseExceptionGroup as group_error:
            raise RuntimeError("fan-out failed") from group_error

    response = await _run_workflow(handler, "pull")

    _assert_no_failure(run_lines, emitted)
    assert [line for _, line in run_lines if line.startswith("run.superseded")]
    assert response is not None and response.event_type == "run.cancelled"


@pytest.mark.asyncio
async def test_runtime_cancelled_activation_logs_the_run_as_cancelled(run_lines, emitted):
    async def handler(ctx):
        raise ActivationError(ActivationErrorCode.CANCELLED, "activation was cancelled")

    response = await _run_workflow(handler, "pull")

    _assert_no_failure(run_lines, emitted)
    cancelled = [(level, line) for level, line in run_lines if line.startswith("run.cancelled")]
    assert len(cancelled) == 1
    assert cancelled[0][0] == logging.INFO
    assert "reason=activation_cancelled" in cancelled[0][1]
    assert response is not None and response.event_type == "run.cancelled"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["pull", "push"])
async def test_cancelled_workflow_task_logs_the_run_as_cancelled(mode, run_lines, emitted):
    entered = asyncio.Event()

    async def handler(ctx):
        entered.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(_run_workflow(handler, mode))
    await entered.wait()
    task.cancel()
    response = await task

    _assert_no_failure(run_lines, emitted)
    cancelled = [line for _, line in run_lines if line.startswith("run.cancelled")]
    assert len(cancelled) == 1
    assert "type=workflow" in cancelled[0] and "reason=cancel_signal" in cancelled[0]
    if mode == "pull":
        assert response is not None and response.event_type == "run.cancelled"
    else:
        assert response is None


@pytest.mark.asyncio
async def test_refused_authority_logs_a_function_attempt_as_superseded(run_lines, emitted):
    async def handler(ctx):
        raise _stale_authority()

    request = _request("pull", component_type="function")
    response = await _Executor()._execute_function(
        SimpleNamespace(
            name="lost", handler=handler, retries=None, timeout_ms=None, needs_context=True
        ),
        request.input_data,
        request,
    )

    _assert_no_failure(run_lines, emitted)
    assert [line for _, line in run_lines if line.startswith("run.superseded")]
    assert response is not None and response.event_type == "run.cancelled"


@pytest.mark.asyncio
async def test_a_failure_that_is_not_a_refusal_still_fails_the_run(run_lines, emitted):
    async def handler(ctx):
        raise ValueError("boom")

    response = await _run_workflow(handler, "pull")

    assert [line for _, line in run_lines if line.startswith("run.failed")]
    assert response is not None and response.event_type == "run.failed"


@pytest.mark.asyncio
async def test_a_repeated_cancel_cancels_the_run_once():
    loop = asyncio.get_running_loop()
    cancels = []

    class Task:
        def done(self):
            return False

        def cancel(self, msg=None):
            cancels.append(msg)
            return True

    attempt = worker_core._Attempt(Task(), "lease-1", Execution())
    worker = SimpleNamespace(_loop=loop, _inflight={"run-lost": [attempt]})
    worker_core.Worker._on_cancel(worker, "run-lost")
    worker_core.Worker._on_cancel(worker, "run-lost")
    await asyncio.sleep(0)

    assert len(cancels) == 1


@pytest.mark.asyncio
async def test_a_cancelled_attempt_keeps_none_of_its_pending_reads(run_lines, emitted):
    """The attempt no longer owns its run, so the tracker must not flush its
    reads against the revoked authority: that raises outside the executor and
    the run.cancelled answer never reaches sdk-core."""
    from agnt5 import state

    flushes = []

    class Session:
        async def flush(self):
            flushes.append(1)
            raise _stale_authority()

    session = Session()
    entered = asyncio.Event()

    async def handler(ctx):
        state._sessions[("run-lost", current_execution())] = session
        entered.set()
        await asyncio.Event().wait()

    worker = SimpleNamespace(_inflight={})
    task = asyncio.create_task(
        worker_core.Worker._track_invocation(worker, "run-lost", _run_workflow(handler, "pull"))
    )
    await entered.wait()
    task.cancel()
    response = await task

    assert flushes == []
    assert response is not None and response.event_type == "run.cancelled"
    _assert_no_failure(run_lines, emitted)
