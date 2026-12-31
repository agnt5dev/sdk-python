"""What sdk-core relies on when it commits ``run.started`` itself.

With that turned on, the native worker commits the run's start before it hands
the job to Python, then drops the ``run.started`` Python emits, so the worker
adds no second one. That holds only while Python emits its start through the worker before user
code, and while component events name the run by the first 8 characters of its id,
which is the correlation id sdk-core gives the start.
"""

from types import SimpleNamespace

import pytest

from agnt5._serialization import serialize
from agnt5.context import Context
from agnt5.worker._executors import ExecutorMixin

RUN_ID = "0123456789abcdef"


class _Executor(ExecutorMixin):
    def __init__(self):
        self._entity_state_adapter = object()
        self._checkpoint_client = None
        self._rust_worker = None
        self.service_name = "test"


def _request(**metadata):
    return SimpleNamespace(
        invocation_id=RUN_ID,
        input_data=serialize({}),
        runtime_context=None,
        metadata={"dispatch_mode": "pull", "lease_id": "lease-1", **metadata},
        session_id="",
        user_id="",
        attempt=1,
        is_streaming=False,
        component_name="component",
    )


@pytest.fixture
def order(monkeypatch):
    """Event types and user code, in the order they happened."""
    seen = []

    async def emit(self, event):
        seen.append(event)

    async def emit_batch(self, events):
        seen.extend(events)

    monkeypatch.setattr(Context, "emit_async", emit)
    monkeypatch.setattr(Context, "emit_batch_async", emit_batch)
    return seen


def _names(order):
    return [entry if isinstance(entry, str) else entry.event_type for entry in order]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["function", "workflow"])
async def test_the_start_goes_through_the_worker_before_user_code(order, kind):
    async def handler(ctx):
        order.append("user code")
        return "done"

    config = SimpleNamespace(
        name="component",
        handler=handler,
        needs_context=True,
        retries=None,
        timeout_ms=None,
    )
    response = await getattr(_Executor(), f"_execute_{kind}")(
        config, _request().input_data, _request()
    )

    assert response.success, response.error_message
    names = _names(order)
    assert names[:3] == ["run.started", f"{kind}.started", "user code"]
    assert names.count("run.started") == 1
    run_started, component_started = order[:2]
    assert run_started.correlation_id == RUN_ID[:8]
    assert component_started.parent_correlation_id == RUN_ID[:8]
