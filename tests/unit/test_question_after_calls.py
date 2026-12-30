"""Questions in a step with retries after a tool, model or agent call.

The calls made with the workflow's context are counted on from one try to the
next. A resumed run counts from zero, so its calls get other results.
"""

from __future__ import annotations

import asyncio
import json
import random

import pytest

from agnt5 import Agent, lm, tool
from agnt5.context import _current_context, set_current_context
from agnt5.exceptions import ActivationError, ActivationErrorCode
from agnt5.function import function
from agnt5.lm import GenerateResponse, LMClient

from .test_questions import Run

pytestmark = pytest.mark.asyncio

_names = iter(range(1000))


class Shop:
    """A step that gets an approval with ``ask`` and charges. The first charge fails."""

    def __init__(self, ask, fails: int = 1, *, inner: bool = False) -> None:
        self.charged: list[int] = []
        self.tries = 0

        @function(
            name=f"shop_{next(_names)}", retries={"max_attempts": 9, "initial_interval_ms": 0}
        )
        async def pay(ctx):
            self.tries += 1
            if inner:
                return await self.context.step("charge", lambda: charge(ctx))
            return await charge(ctx)

        async def charge(ctx):
            price = self.price
            answer = await ask(self, ctx)
            if "yes" not in answer:
                return f"not charged: {answer}"
            self.charged.append(price)
            if len(self.charged) <= fails:
                raise ConnectionError("card network down")
            return "charged"

        async def workflow(context):
            self.context = context
            return await context.step(pay)

        self.run = Run(workflow)

    @property
    def price(self) -> int:
        return 1000 if self.charged else 10

    async def ask(self) -> str:
        return await self.context.wait_for_user(f"Charge {self.price}?", "approval")

    async def stops_unasked(self) -> None:
        with pytest.raises(ActivationError, match="nobody was asked.*own context") as caught:
            await self.run.attempt()
        assert caught.value.code is ActivationErrorCode.NON_DETERMINISTIC_REPLAY
        assert self.run.asked == ["Charge 10?"]
        assert self.charged == [10]


def made_with(context: str, shop: Shop, ctx):
    return shop.context if context == "workflow" else ctx


def in_a_tool(context: str):
    async def ask(shop, ctx):
        @tool(name="confirm_order", auto_schema=True)
        async def confirm_order(ctx) -> str:
            """Ask."""
            return await shop.ask()

        return await confirm_order.invoke(made_with(context, shop, ctx))

    return ask


def use_model(monkeypatch, fake_rust_lm, generate) -> None:
    def init(self, *args, **kwargs):
        self._provider, self._default_model = "openai", None
        self._rust_lm = fake_rust_lm(generate)

    monkeypatch.setattr(LMClient, "__init__", init)
    monkeypatch.setattr(LMClient, "_convert_response", lambda self, response: response)


def in_an_agent(context: str, monkeypatch, fake_rust_lm, *, outage: bool = False):
    calls = []

    async def generate(**kwargs):
        calls.append(1)
        if outage and len(calls) == 1:
            raise ConnectionError("model down")
        said = [m["content"] for m in kwargs["prompt"] if m.get("tool_call_id")]
        if said:
            return GenerateResponse(text=f"answer={said[-1]}")
        call = {"id": f"call-{len(calls)}", "name": "confirm_order", "arguments": json.dumps({})}
        return GenerateResponse(text="", tool_calls=[call])

    use_model(monkeypatch, fake_rust_lm, generate)

    async def ask(shop, ctx):
        @tool(name="confirm_order", auto_schema=True)
        async def confirm_order(ctx) -> str:
            """Ask."""
            return await shop.ask()

        agent = Agent(
            name="cashier", model="openai/gpt-4o-mini", instructions="Ask.", tools=[confirm_order]
        )
        return (await agent.run("Get approval", context=made_with(context, shop, ctx))).output

    return ask


async def first_yes(shop: Shop) -> None:
    assert await shop.run.attempt() is None
    shop.run.answer("yes")


@pytest.mark.parametrize("by", ["tool", "agent"])
async def test_a_later_try_doesnt_ask_in_a_call_made_with_the_workflows_context(
    monkeypatch, fake_rust_lm, by
):
    """A resumed run would take the yes of the first try, whatever is said now."""
    shop = Shop(
        in_a_tool("workflow")
        if by == "tool"
        else in_an_agent("workflow", monkeypatch, fake_rust_lm),
    )
    await first_yes(shop)
    await shop.stops_unasked()


@pytest.mark.parametrize("by", ["tool", "agent"])
async def test_a_call_made_with_the_steps_context_keeps_its_result(monkeypatch, fake_rust_lm, by):
    shop = Shop(
        in_a_tool("step") if by == "tool" else in_an_agent("step", monkeypatch, fake_rust_lm),
    )
    await first_yes(shop)
    assert await shop.run.attempt() == "charged"
    assert shop.run.asked == ["Charge 10?"]


async def test_a_question_after_such_a_call_isnt_asked_either():
    """The call plans what the step asks itself."""

    async def ask(shop, ctx):
        @tool(name="plan", auto_schema=True)
        async def plan(ctx) -> int:
            """Plan."""
            return shop.price

        price = await plan.invoke(shop.context)
        return await shop.context.wait_for_user(f"Charge {price}?", "approval")

    shop = Shop(ask)
    await first_yes(shop)
    await shop.stops_unasked()


async def test_calls_that_change_no_question_go_on():
    async def ask(shop, ctx):
        @tool(name="look_up", auto_schema=True)
        async def look_up(ctx) -> str:
            """Look up."""
            return "found"

        await look_up.invoke(shop.context)
        return await shop.context.wait_for_user("Charge it?", "approval")

    shop = Shop(ask, fails=3)
    await first_yes(shop)
    assert await shop.run.attempt() == "charged"
    assert shop.run.asked == ["Charge it?"]


async def test_an_agent_with_the_steps_context_asks_once_after_an_outage(monkeypatch, fake_rust_lm):
    """The model was down in the first try. The next one makes the same call again."""
    shop = Shop(in_an_agent("step", monkeypatch, fake_rust_lm, outage=True), fails=0)
    await first_yes(shop)
    assert shop.tries == 2
    assert await shop.run.attempt() == "charged"
    assert shop.run.asked == ["Charge 10?"]


@pytest.mark.parametrize("context", ["workflow", "step"])
async def test_a_call_in_an_inner_step_that_failed_is_a_new_one(context):
    """That step is another one in the next try, so its calls are counted alone."""
    shop = Shop(in_a_tool(context), inner=True)
    await first_yes(shop)
    assert await shop.run.attempt() is None
    shop.run.answer("no")
    assert await shop.run.attempt() == "not charged: no"
    assert shop.run.asked == ["Charge 10?", "Charge 1000?"]


async def test_a_call_in_an_inner_step_that_finished_stops_no_question():
    """A resumed run doesn't make it again either."""

    async def ask(shop, ctx):
        @tool(name="look_up", auto_schema=True)
        async def look_up(ctx) -> str:
            """Look up."""
            return "found"

        await shop.context.step("look up", lambda: look_up.invoke(shop.context))
        return await shop.ask()

    shop = Shop(ask)
    await first_yes(shop)
    assert await shop.run.attempt() is None
    shop.run.answer("no")
    assert await shop.run.attempt() == "not charged: no"


async def test_another_call_in_a_later_try_can_ask():
    """It is the first of its name, so a resumed run gives it the same number."""

    async def ask(shop, ctx):
        @tool(name=f"confirm_{shop.price}", auto_schema=True)
        async def confirm(ctx) -> str:
            """Ask."""
            return await shop.ask()

        return await confirm.invoke(shop.context)

    shop = Shop(ask)
    await first_yes(shop)
    assert await shop.run.attempt() is None
    shop.run.answer("no")
    assert await shop.run.attempt() == "not charged: no"
    assert shop.run.asked == ["Charge 10?", "Charge 1000?"]


@pytest.mark.parametrize("context", ["workflow", "step"])
async def test_a_question_planned_after_a_model_call_that_failed(
    monkeypatch, fake_rust_lm, context
):
    """The resumed run makes the failed call again under its number, and can get
    another plan. The yes to the first plan would count for it. With the step's
    own context it gets the result it asked about."""
    amounts = iter([2, 3, 3])
    calls = []

    async def generate(**kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("model down")
        return GenerateResponse(text=str(next(amounts)))

    use_model(monkeypatch, fake_rust_lm, generate)
    paid = []

    async def ask(shop, ctx):
        planner = Agent(name="planner", model="openai/gpt-4o-mini", instructions="Plan.")
        amount = (await planner.run("How much?", context=made_with(context, shop, ctx))).output
        answer = await shop.context.wait_for_user(f"Charge {amount}?", "approval")
        paid.append((amount, answer))
        return answer

    shop = Shop(ask, fails=0)
    if context == "step":
        await first_yes(shop)
        assert await shop.run.attempt() == "charged"
        assert (shop.run.asked, paid) == (["Charge 2?"], [("2", "yes")])
        return
    with pytest.raises(ActivationError, match="nobody was asked.*own context"):
        await shop.run.attempt()
    assert (shop.run.asked, paid) == ([], [])


@pytest.mark.parametrize("beside", [False, True])
async def test_an_agent_doesnt_go_on_without_the_person(monkeypatch, fake_rust_lm, beside):
    """The stop isn't given to the model as a tool that failed, also when another
    tool ran beside it."""
    after_the_stop = []

    async def generate(**kwargs):
        said = [m["content"] for m in kwargs["prompt"] if m.get("tool_call_id")]
        if any("nobody was asked" in str(text) for text in said):
            after_the_stop.append(said)
        if said:
            return GenerateResponse(text="answer=yes")
        names = ["look_up", "confirm_order"] if beside else ["confirm_order"]
        number = next(_names)
        return GenerateResponse(
            text="",
            tool_calls=[
                {"id": f"{name}-{number}", "name": name, "arguments": "{}"} for name in names
            ],
        )

    use_model(monkeypatch, fake_rust_lm, generate)

    async def ask(shop, ctx):
        @tool(name="confirm_order", auto_schema=True)
        async def confirm_order(ctx) -> str:
            """Ask."""
            return await shop.ask()

        @tool(name="look_up", auto_schema=True)
        async def look_up(ctx) -> str:
            """Look up."""
            return "found"

        tools = [confirm_order, look_up]
        agent = Agent(name="clerk", model="openai/gpt-4o-mini", instructions="Ask.", tools=tools)
        return (await agent.run("Get approval", context=shop.context)).output

    shop = Shop(ask)
    await first_yes(shop)
    await shop.stops_unasked()
    assert after_the_stop == []


@pytest.mark.parametrize("how", ["workflow", "step", "keyed"])
async def test_a_first_question_after_a_failed_try(monkeypatch, fake_rust_lm, how):
    """Nothing went wrong in this run before, but it stops with the workflow's
    context. It goes on with the step's own, or in a step inside with a key."""
    amounts = iter([10, 1000, 7, 7])

    async def generate(**kwargs):
        return GenerateResponse(text=str(next(amounts)))

    use_model(monkeypatch, fake_rust_lm, generate)
    paid = []

    async def ask(shop, ctx):
        planner = Agent(name="planner", model="openai/gpt-4o-mini", instructions="Plan.")
        context = made_with("step" if how == "step" else "workflow", shop, ctx)

        async def plan():
            return (await planner.run("How much?", context=context)).output

        amount = await (shop.context.step("plan", plan, key="plan") if how == "keyed" else plan())
        if shop.tries == 1:
            raise ConnectionError("down")
        answer = await shop.context.wait_for_user(f"Charge {amount}?", "approval")
        paid.append((amount, answer))
        return answer

    shop = Shop(ask, fails=0)
    if how == "workflow":
        with pytest.raises(ActivationError, match="nobody was asked.*own context"):
            await shop.run.attempt()
        assert shop.run.asked == []
        return
    await first_yes(shop)
    assert await shop.run.attempt() == "charged"
    assert (shop.run.asked, paid) == (["Charge 10?"], [("10", "yes")])


@pytest.mark.parametrize("by", ["model", "agent", "tool"])
@pytest.mark.parametrize("seed", range(6))
async def test_calls_at_once_stop_nothing_while_no_try_failed(monkeypatch, fake_rust_lm, by, seed):
    """Whatever order they start and finish in, also when some of them ask."""
    rng = random.Random(seed)

    async def pause():
        for _ in range(rng.randrange(4)):
            await asyncio.sleep(0)

    async def generate(**kwargs):
        await pause()
        return GenerateResponse(text="found")

    use_model(monkeypatch, fake_rust_lm, generate)

    @tool(name="look_up", auto_schema=True)
    async def look_up(ctx) -> str:
        """Look up."""
        await pause()
        return "found"

    async def call(context):
        await pause()
        if by == "tool":
            return await look_up.invoke(context)
        if by == "model":
            token = set_current_context(context)
            try:
                return await lm.generate(model="openai/gpt-4o-mini", prompt="Look up")
            finally:
                _current_context.reset(token)
        agent = Agent(name="finder", model="openai/gpt-4o-mini", instructions="Look up.")
        return (await agent.run("Look up", context=context)).output

    async def ask(shop, ctx):
        for _ in range(rng.randint(1, 2)):
            await asyncio.gather(*(call(shop.context) for _ in range(rng.randint(2, 4))))
        return await shop.ask()

    shop = Shop(ask, fails=0)
    await first_yes(shop)
    assert await shop.run.attempt() == "charged"
    assert shop.run.asked == ["Charge 10?"]


@pytest.mark.parametrize("seed", range(6))
async def test_a_failed_try_stops_no_step_beside_it(seed):
    rng = random.Random(seed)
    failed = []

    @tool(name="look_up", auto_schema=True)
    async def look_up(ctx) -> str:
        """Look up."""
        for _ in range(rng.randrange(4)):
            await asyncio.sleep(0)
        return "found"

    @function(name=f"asks_{next(_names)}", retries={"max_attempts": 3, "initial_interval_ms": 0})
    async def asks(ctx):
        for _ in range(3):
            await look_up.invoke(run.last)
        return await run.last.wait_for_user("Charge?", "approval")

    @function(name=f"fails_{next(_names)}", retries={"max_attempts": 3, "initial_interval_ms": 0})
    async def fails(ctx):
        await look_up.invoke(run.last)
        if not failed:
            failed.append(1)
            raise ConnectionError("down")
        await look_up.invoke(run.last)
        return "done"

    async def workflow(context):
        return await asyncio.gather(context.step(asks), context.step(fails))

    run = Run(workflow)
    assert await run.attempt() is None
    run.answer("no")
    assert await run.attempt() == ["no", "done"]
    assert run.asked == ["Charge?"]
