"""A worker that can't record steps refuses them, and says what to change."""

import pytest

from agnt5 import function, step
from agnt5.exceptions import ActivationError, ActivationErrorCode
from agnt5.function import FunctionContext, FunctionRegistry
from agnt5.workflow import WorkflowContext, WorkflowEntity

CAUSE = (
    "durable steps are turned off for this worker; remove AGNT5_DURABLE_ACTIVATION_MODE=disabled"
)


class Worker:
    async def emit_checkpoint(self, *_args, **_kwargs):
        return True


def workflow_context(metadata, worker=None):
    ctx = WorkflowContext(
        workflow_entity=WorkflowEntity(run_id="run-1", component_name="workflow"),
        run_id="run-1",
        worker=worker,
        trace_metadata=metadata,
    )

    async def ignore(_event):
        return None

    ctx.emit = lambda _event: None
    ctx.emit_async = ignore
    ctx._emit_checkpoint_async = ignore
    return ctx


@function
async def refused_steps_double(ctx, value: int) -> int:
    return value * 2


@pytest.fixture(autouse=True)
def registered():
    # Other tests clear the registry this module filled when it was imported.
    FunctionRegistry.register(refused_steps_double._agnt5_config)


@step
async def refused_steps_declared(value: int) -> int:
    return value


ran = []


async def charge():
    ran.append("charge")
    return "charged"


@pytest.mark.parametrize(
    "call",
    [
        lambda ctx: ctx.step("charge", charge),
        lambda ctx: ctx.step(refused_steps_double, 2),
        lambda ctx: ctx.step(refused_steps_declared, 2),
        lambda ctx: ctx.sleep(0.01, name="wait"),
        lambda ctx: ctx.sleep(0.01),
        lambda ctx: ctx.now(),
    ],
    ids=["checkpoint", "function", "declared", "named pause", "unnamed pause", "now"],
)
async def test_a_misconfigured_worker_refuses(call):
    ran.clear()
    ctx = workflow_context({"durable_activation_unavailable": CAUSE}, Worker())
    with pytest.raises(ActivationError) as refused:
        await call(ctx)
    assert refused.value.code is ActivationErrorCode.DURABILITY_UNAVAILABLE
    assert CAUSE in str(refused.value)
    assert "restart would run them again" in str(refused.value)
    assert ran == []


async def test_a_function_on_a_misconfigured_worker_cannot_record_the_time():
    ctx = FunctionContext(
        run_id="run-1",
        correlation_id="cid",
        parent_correlation_id="",
        trace_metadata={"durable_activation_unavailable": CAUSE},
    )
    with pytest.raises(ActivationError, match="AGNT5_DURABLE_ACTIVATION_MODE"):
        await ctx.now()


@pytest.mark.parametrize("worker", [Worker(), None], ids=["older runtime", "no worker"])
async def test_steps_run_where_the_runtime_offers_no_durable_steps(worker):
    ran.clear()
    ctx = workflow_context({}, worker)
    assert await ctx.step("charge", charge) == "charged"
    assert await ctx.step(refused_steps_double, 2) == 4
    await ctx.sleep(0.01, name="wait")
    assert await ctx.now()
    assert ran == ["charge"]
