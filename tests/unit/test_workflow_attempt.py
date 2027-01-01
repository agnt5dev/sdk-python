"""ctx.attempt in a workflow: which try of the run this is."""

from types import SimpleNamespace

import pytest

from agnt5._serialization import serialize
from agnt5.worker._executors import ExecutorMixin
from agnt5.workflow import WorkflowContext


class _Executor(ExecutorMixin):
    def __init__(self) -> None:
        self._entity_state_adapter = object()
        self._checkpoint_client = None
        self._rust_worker = None
        self.service_name = "test"


@pytest.mark.asyncio
@pytest.mark.parametrize("attempt", [0, 2])
async def test_a_dispatched_workflow_sees_which_attempt_it_is(monkeypatch, attempt):
    async def ignore(self, event):
        return None

    monkeypatch.setattr(WorkflowContext, "emit_async", ignore)
    monkeypatch.setattr(WorkflowContext, "emit_batch_async", ignore)
    seen = []

    async def handler(ctx):
        seen.append(ctx.attempt)

    request = SimpleNamespace(
        invocation_id="run-1",
        input_data=serialize({}),
        runtime_context=None,
        metadata={},
        session_id="",
        user_id="",
        attempt=attempt,
        is_streaming=False,
        component_name="component",
    )
    await _Executor()._execute_workflow(
        SimpleNamespace(name="charge", handler=handler), request.input_data, request
    )
    assert seen == [attempt]
