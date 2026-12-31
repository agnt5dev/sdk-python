"""Workflows whose steps run other steps. Released versions run this file too,
so a run can start on one version and finish on another.
"""

import asyncio
import json
import os

from agnt5 import FunctionContext, Worker, WorkflowContext, function, workflow


def ran(run_key: str, effect: str):
    """A step's work: record that it ran for this run."""

    def work() -> str:
        with open(os.environ["SDK_TEST_EFFECTS_FILE"], "a") as handle:
            handle.write(json.dumps({"run": run_key, "ran": effect}) + "\n")
        return effect

    return work


async def order(ctx: WorkflowContext, run_key: str) -> str:
    """A step that runs the step "charge" inside it."""

    async def body() -> str:
        return await ctx.step("charge", ran(run_key, "inner charge"))

    return await ctx.step("order", body)


async def pause(ctx: WorkflowContext, seconds: float) -> None:
    """Pause on a timer, or until a person answers when ``seconds`` is 0."""
    if seconds:
        await ctx.sleep(seconds, name="wait")
    else:
        await ctx.wait_for_user(question="Go on?", input_type="text")


@workflow
async def step_after_a_nested_one(ctx: WorkflowContext, run_key: str, seconds: float) -> list:
    results = [await order(ctx, run_key), await ctx.step("ship", ran(run_key, "ship"))]
    await pause(ctx, seconds)
    return [*results, await ctx.step("notify", ran(run_key, "notify"))]


@workflow
async def same_name_inside_and_out(ctx: WorkflowContext, run_key: str, seconds: float) -> list:
    results = [await order(ctx, run_key), await ctx.step("charge", ran(run_key, "own charge"))]
    await pause(ctx, seconds)
    return results


@workflow
async def nested_step_last(ctx: WorkflowContext, run_key: str, seconds: float) -> list:
    results = [await order(ctx, run_key)]
    await pause(ctx, seconds)
    return [*results, await ctx.step("notify", ran(run_key, "notify"))]


@workflow
async def unnamed_pause(ctx: WorkflowContext, run_key: str, seconds: float) -> list:
    results = [await order(ctx, run_key)]
    await ctx.sleep(seconds)
    return [*results, await ctx.step("notify", ran(run_key, "notify"))]


@workflow
async def pause_inside_a_step(ctx: WorkflowContext, run_key: str, seconds: float) -> list:
    async def body() -> list:
        charged = await ctx.step("charge", ran(run_key, "inner charge"))
        await ctx.sleep(seconds)
        return [charged, await ctx.step("receipt", ran(run_key, "receipt"))]

    return [*await ctx.step("order", body), await ctx.step("ship", ran(run_key, "ship"))]


@workflow
async def plain_steps(ctx: WorkflowContext, run_key: str, seconds: float) -> list:
    results = [await ctx.step(name, ran(run_key, name)) for name in ("lookup", "refund")]
    await pause(ctx, seconds)
    return [*results, await ctx.step("notify", ran(run_key, "notify"))]


@workflow
async def loop_with_one_name(ctx: WorkflowContext, run_key: str, seconds: float) -> list:
    results = []
    for number in range(4):
        if number == 2:
            await pause(ctx, seconds)
        results.append(await ctx.step("item", ran(run_key, f"item {number}")))
    return results


@workflow
async def steps_together(ctx: WorkflowContext, run_key: str, seconds: float) -> list:
    async def part(number: int) -> str:
        async def body() -> str:
            await asyncio.sleep(0.6)
            return ran(run_key, f"part {number}")()

        # They overlap, but don't write at the same moment, which can stop a
        # runtime on SQLite.
        await asyncio.sleep(0.15 * number)
        return await ctx.step("part", body)

    results = await asyncio.gather(*(part(number) for number in range(3)))
    await pause(ctx, seconds)
    return [*results, await ctx.step("part", ran(run_key, "last part"))]


running: dict[str, WorkflowContext] = {}


@function(retries={"max_attempts": 6, "initial_interval_ms": 1500})
async def order_with_retries(ctx: FunctionContext, run_key: str, fails: int) -> list:
    """Tried again when the step "call" fails, which it does ``fails`` times."""

    def call() -> str:
        result = ran(run_key, "call")()
        with open(os.environ["SDK_TEST_EFFECTS_FILE"]) as handle:
            entries = [json.loads(line) for line in handle]
        if entries.count({"run": run_key, "ran": "call"}) <= fails:
            raise ConnectionError("no answer")
        return result

    workflow_ctx = running[run_key]
    charged = await workflow_ctx.step("charge", ran(run_key, "charge"))
    return [charged, await workflow_ctx.step("call", call)]


@workflow
async def retried_step(ctx: WorkflowContext, run_key: str, seconds: float, fails: int) -> list:
    running[run_key] = ctx
    return await ctx.step(order_with_retries, run_key, fails)


async def main() -> None:
    workflows = [
        step_after_a_nested_one,
        same_name_inside_and_out,
        nested_step_last,
        unnamed_pause,
        pause_inside_a_step,
        plain_steps,
        loop_with_one_name,
        steps_together,
        retried_step,
    ]
    await Worker(
        service_name="inner-steps",
        workflows=workflows,
        functions=[order_with_retries],
        worker_mode="pull",
    ).run()


if __name__ == "__main__":
    asyncio.run(main())
