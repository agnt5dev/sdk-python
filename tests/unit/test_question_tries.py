"""Questions in a step with retries: which answer each try gets, also when the
run is resumed and the step starts from the top.

A person approves a charge, the charge fails, and the step is tried again. What
counts then is the answer to the question that this try asks.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, Field

from agnt5._questions import _Inputs
from agnt5.exceptions import ActivationError, ActivationErrorCode
from agnt5.function import function

from .test_questions import NAME, Run, Serverless, stops, unnamed

pytestmark = pytest.mark.asyncio

_names = iter(range(1000))


def retried(body, tries: int = 9):
    """A function step that runs ``body``, tried up to ``tries`` times."""

    @function(
        name=f"tried_{next(_names)}", retries={"max_attempts": tries, "initial_interval_ms": 0}
    )
    async def outer(ctx):
        return await body()

    return outer


def once(body):
    @function(name=f"inner_{next(_names)}")
    async def inner(ctx, *args):
        return await body(*args)

    return inner


class Order:
    """A step that asks and then charges. The first ``fails`` charges fail."""

    def __init__(self, ask, *, durable: bool, fails: int = 1, **metadata) -> None:
        self.ask, self.fails = ask, fails
        self.tries = 0
        self.charged: list[str] = []
        self.step = retried(self.body)
        self.run = Run(self.workflow, durable=durable, **metadata)

    async def body(self):
        self.tries += 1
        answer = await self.ask(self.context, self)
        if answer != "yes":
            return f"not charged: {answer}"
        self.charged.append(answer)
        if len(self.charged) <= self.fails:
            raise ConnectionError("card network down")
        return "charged"

    async def workflow(self, context):
        self.context = context
        return await context.step(self.step)

    async def finish(self, *answers: str):
        for answer in (*answers, None):
            result = await self.run.attempt()
            if result is not None:
                return result
            assert answer is not None, f"still asking: {self.run.asked}"
            self.run.answer(answer)


def question(text):
    """Asks ``text``, which can be made from the number of the try."""

    async def ask(context, order):
        shown = text if isinstance(text, str) else text(order.tries)
        return await context.wait_for_user(shown, "approval")

    return ask


# The order whose step is running. A step inside that captured it would have
# another input on each try, as the order changes.
_running: list[Order] = []


def in_a_step(ask):
    def nested(context, order):
        _running[:] = [order]
        return context.step("confirm", lambda: ask(context, _running[0]))

    return nested


def in_a_function(ask):
    # One function for the whole run, as an app has.
    current = {}
    confirm = once(lambda: ask(current["context"], _running[0]))

    def nested(context, order):
        _running[:] = [order]
        current["context"] = context
        return context.step(confirm)

    nested.name = confirm._agnt5_config.name
    return nested


def in_a_retried_step(ask):
    current = {}
    confirm = retried(lambda: ask(current["context"], current["order"]))

    def nested(context, order):
        current.update(context=context, order=order)
        return context.step(confirm)

    return nested


NESTED = {
    "a step": in_a_step,
    "a function": in_a_function,
    "a retried step": in_a_retried_step,
    "a step in a step": lambda ask: in_a_step(in_a_step(ask)),
    "a step in a function": lambda ask: in_a_function(in_a_step(ask)),
    "a function in a step": lambda ask: in_a_step(in_a_function(ask)),
}
durable_or_not = pytest.mark.parametrize("durable", [True, False])


@durable_or_not
@pytest.mark.parametrize("fails", [1, 2])
async def test_a_text_that_changes_on_each_try_gets_its_own_answer(durable, fails):
    order = Order(question(lambda tries: f"Charge? Try {tries}"), durable=durable, fails=fails)
    assert await order.finish(*["yes"] * fails, "no") == "not charged: no"
    # Once for each yes, and not again after the no.
    assert order.charged == ["yes"] * fails
    assert order.run.numbers == list(range(fails + 1))


@durable_or_not
@pytest.mark.parametrize("fails", [1, 2])
@pytest.mark.parametrize("nested", NESTED)
async def test_a_question_inside_an_inner_step_is_asked_once(durable, fails, nested):
    order = Order(NESTED[nested](question("Charge?")), durable=durable, fails=fails)
    assert await order.finish("yes") == "charged"
    assert order.run.asked == ["Charge?"]


@durable_or_not
async def test_the_same_question_is_asked_once(durable):
    order = Order(question("Charge?"), durable=durable, fails=2)
    assert await order.finish("yes") == "charged"
    assert order.run.asked == ["Charge?"]


@durable_or_not
async def test_a_text_that_changes_with_the_resume_only_is_asked_once(durable):
    """The tries of one attempt show the same time, and a yes to it holds."""
    order = Order(None, durable=durable, fails=2)
    order.ask = question(lambda _: f"Charge at 12:0{len(order.run.asked)}?")
    assert await order.finish("yes") == "charged"
    assert order.run.asked == ["Charge at 12:00?"]


@durable_or_not
@pytest.mark.parametrize("resumes_as", ["Charge?", "Delete everything?", "Something new?"])
async def test_a_resumed_run_goes_on_with_the_answer_to_its_question(durable, resumes_as):
    """A question with a known text has its own answer. Another one is where the
    run paused, so it has the latest."""
    seen, first = [], [True]

    def text(_):
        asked = len(order.run.asked)
        if first[0]:
            return "Charge?" if asked < 2 else resumes_as
        return "Delete everything?"

    async def ask(context, order):
        shown = text(order)
        answer = await context.wait_for_user(shown, "approval")
        first[0] = False
        seen.append((shown, answer))
        return answer

    order = Order(ask, durable=durable, fails=9)
    for answer in ("yes", "no"):
        first[0] = True
        assert await order.run.attempt() is None
        order.run.answer(answer)
    first[0], seen[:] = True, []
    assert await order.run.attempt() == "not charged: no"
    assert order.run.asked == ["Charge?", "Delete everything?"]
    if resumes_as == "Charge?":
        assert seen == [("Charge?", "yes"), ("Delete everything?", "no")]
    else:
        assert seen == [(resumes_as, "no")]


@durable_or_not
async def test_other_options_are_another_question(durable):
    async def ask(context, order):
        label = "Refund" if order.tries < 3 else "Delete"
        options = [{"id": "yes", "label": label}]
        return await context.wait_for_user("Which?", "select", options)

    order = Order(ask, durable=durable)
    assert await order.finish("yes", "no") == "not charged: no"
    assert order.run.asked == ["Which?", "Which?"]


@durable_or_not
async def test_a_question_outside_steps_with_retries_is_known_by_its_place(durable):
    asked = []

    async def workflow(context):
        async def body():
            asked.append(1)
            return await context.wait_for_user(f"Go on at 12:0{len(asked)}?")

        return await context.step("ask", body)

    run = Run(workflow, durable=durable)
    assert await run.attempt() is None
    run.answer("yes")
    assert await run.attempt() == "yes"


# Steps that run side by side.


async def together(*work):
    for done in await asyncio.gather(*work, return_exceptions=True):
        if isinstance(done, BaseException):
            raise done
    return "done"


@durable_or_not
async def test_steps_tried_again_side_by_side_keep_their_own_answers(durable):
    used, fails = [], {"left": 1, "right": 2}

    def lane(side):
        async def body():
            current = context_now[0]
            answer = await current.step("confirm", lambda: current.wait_for_user(f"Charge {side}?"))
            used.append((side, answer))
            if fails[side]:
                fails[side] -= 1
                raise ConnectionError("card network down")
            return answer

        return retried(body)

    steps, context_now = [lane("left"), lane("right")], []

    async def workflow(context):
        context_now[:] = [context]
        return await together(*(context.step(step) for step in steps))

    run = Run(workflow, durable=durable)
    while await run.attempt() is None:
        run.answer(f"answer to {run.asked[-1]}")
    assert sorted(set(run.asked)) == ["Charge left?", "Charge right?"] == sorted(run.asked)
    assert set(used) == {(side, f"answer to Charge {side}?") for side in fails}


@pytest.mark.parametrize("asks_before", [False, True])
async def test_steps_of_one_name_that_swap_places_dont_swap_results(asks_before):
    """Nothing says which is which, so they run again, as they did before. A
    question asked elsewhere in the step changes nothing."""
    got, tries, current = [], [], []

    async def check(item, wait):
        await asyncio.sleep(wait)
        got.append((item, await current[-1].step("check", lambda: item)))

    async def body():
        if asks_before:
            await current[-1].wait_for_user("Go on?")
        tries.append(1)
        first = len(tries) == 1
        await together(check("a", 0 if first else 0.02), check("b", 0.02 if first else 0))
        if first:
            raise ConnectionError("down")
        return "done"

    step = retried(body)

    async def workflow(context):
        current.append(context)
        return await context.step(step)

    run = Run(workflow, durable=False)
    if asks_before:
        assert await run.attempt() is None
        run.answer("yes")
    assert await run.attempt() == "done"
    assert sorted(got) == [("a", "a"), ("a", "a"), ("b", "b"), ("b", "b")]


def by_function(ask, item):
    return (lambda: ask(item),)


def by_argument(ask, item):
    return ask, item


def by_coroutine(ask, item):
    return (ask(item),)


def by_partial(ask, item):
    return (partial(ask, item),)


def by_method(ask, item):
    return (Shipment(ask, item).confirm,)


@dataclass
class Shipment:
    ask: Any
    item: str

    async def confirm(self):
        return await self.ask(self.item)


GIVEN = [by_function, by_argument, by_coroutine, by_partial, by_method]


async def confirmed(first_try, later_try, given=by_function, *, asks_later=False, one_by_one=False):
    """Steps of one name that ask, each for an item. The first try fails once it
    has the answers. In parallel, each item comes with how long it waits."""
    current, used, tries = [], [], []

    async def ask(item):
        return await current[-1].wait_for_user(f"Ship {item}?")

    async def confirm(item, wait=0):
        await asyncio.sleep(wait)
        used.append((item, await current[-1].step("confirm", *given(ask, item))))

    async def body():
        branches = later_try if tries else first_try
        if one_by_one:
            for branch in branches:
                # Each still in a task of its own.
                await asyncio.create_task(confirm(*branch))
        else:
            await together(*(confirm(*branch) for branch in branches))
        if asks_later:
            await current[-1].wait_for_user("Go on?")
        tries.append(1)
        if len(tries) == 1:
            raise ConnectionError("down")
        return "done"

    step = retried(body)

    async def workflow(context):
        current.append(context)
        return await context.step(step)

    run = Run(workflow, durable=False)
    try:
        while await run.attempt() is None:
            run.answer(f"answer to {run.asked[-1]}")
    finally:
        assert set(used) <= {("a", "answer to Ship a?"), ("b", "answer to Ship b?")}
    return run.asked


A, B, LATE_A = ("a", 0), ("b", 0.01), ("a", 0.02)


@pytest.mark.parametrize("given", GIVEN)
@pytest.mark.parametrize("asks_later", [False, True])
@pytest.mark.parametrize("later_try", [(A, B), (LATE_A, B)])
async def test_steps_of_one_name_keep_their_own_answers_in_any_order(later_try, asks_later, given):
    """Also when the run paused again since, and those steps didn't run."""
    asked = await confirmed((A, B), later_try, given, asks_later=asks_later)
    assert sorted(asked) == [*["Go on?"] * asks_later, "Ship a?", "Ship b?"]


@pytest.mark.parametrize("one_by_one", [True, False])
async def test_steps_of_one_name_are_asked_once_each_one_after_the_other(one_by_one):
    asked = await confirmed((A, B), (B, A), one_by_one=one_by_one)
    assert sorted(asked) == ["Ship a?", "Ship b?"]


@pytest.mark.parametrize("one_by_one", [True, False])
@pytest.mark.parametrize("given", GIVEN)
async def test_a_step_that_a_later_try_adds_never_gets_the_answer_of_another(given, one_by_one):
    """It asks its own question, and a resumed run would mix them up."""
    with pytest.raises(ActivationError, match="another input") as caught:
        await confirmed((A,), (B, LATE_A), given, one_by_one=one_by_one)
    assert caught.value.code is ActivationErrorCode.NON_DETERMINISTIC_REPLAY


async def test_a_step_that_a_later_try_adds_at_the_end_goes_on():
    assert await confirmed((A,), (A, B)) == ["Ship a?", "Ship b?"]


# Another input for a step inside.


class Plan:
    """Says nothing about what is in it."""

    def __init__(self, amount) -> None:
        self.amount = amount

    def __str__(self) -> str:
        return str(self.amount)


@dataclass
class Charge:
    amount: Any

    def __str__(self) -> str:
        return str(self.amount)


class Model(BaseModel):
    amount: int = Field(exclude=True)

    def __init__(self, amount) -> None:
        super().__init__(amount=amount)

    def __str__(self) -> str:
        return str(self.amount)


SHARED = Plan(0)


def changed(amount):
    SHARED.amount = amount
    return SHARED


INPUTS = {
    "int": int,
    "decimal": Decimal,
    "own class": Plan,
    "own class, one object": changed,
    "dataclass": Charge,
    "own class in a dataclass": lambda amount: Charge(Plan(amount)),
    "model": Model,
}


def amounts(as_function, key=None, given_as=int, captured=False):
    """A first try that asks to charge 10, and later ones to charge 1000."""
    current = {}

    async def confirm(amount):
        return await current["context"].wait_for_user(f"Charge {amount}?")

    declared = once(confirm)

    def ask(context, order):
        current["context"] = context
        amount = 10 if order.tries < 3 else 1000
        given = {"key": f"{key}-{amount}"} if key else {}
        if as_function:
            return context.step(declared, given_as(amount), **given)
        if captured:
            value = given_as(amount)
            return context.step("confirm", lambda: confirm(value))
        return context.step("confirm", confirm, given_as(amount), **given)

    return ask


# The other inputs can't be saved, which a function step needs.
@pytest.mark.parametrize(
    ("as_function", "given_as"),
    [
        *((False, name) for name in INPUTS),
        *((True, name) for name in ("int", "dataclass", "model")),
    ],
)
async def test_a_yes_to_another_input_is_never_used(as_function, given_as):
    await asks_twice_and_stops(amounts(as_function, given_as=INPUTS[given_as]))


@pytest.mark.parametrize("given_as", INPUTS)
async def test_a_yes_to_something_else_that_was_captured_is_never_used(given_as):
    await asks_twice_and_stops(amounts(False, given_as=INPUTS[given_as], captured=True))


async def test_a_yes_to_something_else_that_an_inner_function_captured_is_never_used():
    current = {}

    def ask(context, order):
        current.update(context=context, amount=10 if order.tries < 3 else 1000)
        return context.step(declared)

    declared = once(lambda: current["context"].wait_for_user(f"Charge {current['amount']}?"))
    await asks_twice_and_stops(ask)


async def asks_twice_and_stops(ask):
    order = Order(ask, durable=False)
    for answer in ("yes", "no"):
        assert await order.run.attempt() is None
        order.run.answer(answer)
    assert order.run.asked == ["Charge 10?", "Charge 1000?"]
    with pytest.raises(ActivationError, match="another input") as caught:
        await order.run.attempt()
    assert caught.value.code is ActivationErrorCode.NON_DETERMINISTIC_REPLAY
    assert order.charged == ["yes"]


@pytest.mark.parametrize("given", [10, Decimal(10), {"a": [b"x"]}, Charge(date(2027, 1, 1)), "ctx"])
async def test_a_question_of_a_step_with_the_same_input_is_asked_once(given):
    def ask(context, order):
        # Made again for each try.
        same = context if given == "ctx" else copy.deepcopy(given)
        return context.step("confirm", lambda _: context.wait_for_user("Charge?"), same)

    order = Order(ask, durable=False)
    assert await order.finish("yes") == "charged"
    assert order.run.asked == ["Charge?"]


class Text(str):
    pass


class OwnPath(type(Path())):
    pass


class OwnPartial(partial):
    pass


class Size(Enum):
    BIG = 1


@dataclass
class Row(list):
    name: str = "a"


def owned(value, owner):
    value.owner = owner
    return value


def row(*items):
    value = Row()
    value.extend(items)
    return value


@pytest.mark.parametrize(
    ("one", "other"),
    [
        (1, "1"),
        (1, True),
        ({1: "a"}, {"1": "a"}),
        (b"\xff", b"\xfe"),
        ({1, 2}, {1, 3}),
        (date(2027, 1, 1), date(2027, 1, 2)),
        (Path("a"), Path("b")),
        (owned(Text("a"), 1), owned(Text("a"), 2)),
        (owned(OwnPath("a"), 1), owned(OwnPath("a"), 2)),
        (owned(OwnPartial(print), 1), owned(OwnPartial(print), 2)),
        (row(1), row(2)),
        ([Plan(1)], [Plan(1)]),
    ],
)
async def test_inputs_that_are_not_certainly_the_same_are_different(one, other):
    inputs = _Inputs()
    assert inputs.shown(None, one) != inputs.shown(None, other)


async def test_a_member_that_changed_is_different():
    inputs = _Inputs()
    before = inputs.shown(None, Size.BIG)
    assert before == inputs.shown(None, Size.BIG)
    Size.BIG.owner = 1
    assert before != inputs.shown(None, Size.BIG)


async def test_the_same_input_is_the_same_in_another_order():
    inputs, one, other = _Inputs(), {"a": {1, "b"}, "c": 2}, {"c": 2, "a": {"b", 1}}
    assert inputs.shown(None, one) == inputs.shown(None, other)


async def test_a_function_that_calls_itself_is_the_same_one():
    def count(n):
        def down():
            return down if n else None

        return down

    inputs = _Inputs()
    assert inputs.shown(count(1)) == inputs.shown(count(1)) != inputs.shown(count(2))


@pytest.mark.parametrize("as_function", [True, False])
async def test_a_key_that_names_the_input_finds_its_answer(as_function):
    order = Order(amounts(as_function, key="confirm"), durable=False)
    assert await order.finish("yes", "no") == "not charged: no"
    assert order.run.asked == ["Charge 10?", "Charge 1000?"]


# Runs that began on an earlier version.


def before_this_version(run: Run) -> None:
    """Take out what earlier versions with names don't save in a pause."""
    events = json.loads(run.pause["step_events"])
    events = [event for event in events if not event["step_name"].endswith("/question")]
    for event in events:
        event.pop("found_again", None)
        event.pop("asked_in", None)
    run.pause["step_events"] = json.dumps(events)


def work_name(*path: str) -> str:
    joined = ""
    for part in path:
        joined = "".join(f"{len(p)}:{p}" for p in (joined, *part))
    return hashlib.sha256(joined.encode()).hexdigest()


@durable_or_not
async def test_a_run_whose_answers_have_names_goes_on(durable):
    order = Order(question(lambda tries: f"Charge? Try {tries}"), durable=durable)
    for answer in ("yes", "no"):
        assert await order.run.attempt() is None
        before_this_version(order.run)
        order.run.answer(answer)
    assert await order.run.attempt() == "not charged: no"
    assert order.charged == ["yes"]


async def test_a_run_that_asked_beside_a_finished_step_goes_on():
    """The finished step asked nothing: the names say who asked."""

    async def ask(context, order):
        await context.step("reserve", lambda: "reserved")
        return await context.wait_for_user(f"Charge? Try {order.tries}")

    order = Order(ask, durable=False)
    for answer in ("yes", "no"):
        assert await order.run.attempt() is None
        before_this_version(order.run)
        order.run.answer(answer)
    assert await order.run.attempt() == "not charged: no"


async def test_a_run_with_durable_steps_and_names_goes_on():
    """Steps inside were numbered from the start on each try there already."""
    replies = iter(["yes", "no"])
    order = Order(None, durable=True, fails=1)

    async def ask(context, _):
        first = await context.step("confirm", lambda: context.wait_for_user("Charge?"))
        return await context.step("again", lambda: context.wait_for_user("Sure?")) and first

    order.ask = ask
    for reply in replies:
        assert await order.run.attempt() is None
        before_this_version(order.run)
        order.run.answer(reply)
    assert await order.run.attempt() == "charged"
    assert order.run.asked == ["Charge?", "Sure?"]


@pytest.mark.parametrize("finished", [True, False])
@pytest.mark.parametrize("answers", [["yes"], ["yes", "no"]])
async def test_a_run_whose_inner_steps_were_numbered_on(answers, finished):
    """The second try asked in a step of its own, and a resumed run would use the
    yes of the first one. With one answer there is no doubt."""
    order = Order(in_a_step(question("Charge?")), durable=False)
    assert await order.run.attempt() is None
    before_this_version(order.run)
    function_work = ("function", f"function:{order.step._agnt5_config.name}#0")
    [asked] = json.loads(order.run.pause["step_events"])
    assert asked["result"] == f"{work_name(function_work, ('step', 'confirm'))}:0"
    if len(answers) == 2:
        second = f"{work_name(function_work, ('step', 'confirm#1'))}:0"
        events = [asked, {"step_name": "user_response:run-1:0", "result": "yes"}]
        if finished:
            events += [
                {"step_name": "__agnt5__/step@confirm", "result": 0},
                {"step_name": "confirm", "result": "yes"},
            ]
        events.append({**asked, "step_name": f"{NAME}1", "result": second})
        order.run.pause.update(pause_index="1", step_events=json.dumps(events))
        order.run.answer("no")
        await stops(order.run)
        assert order.charged == []
        return
    order.run.answer("yes")
    assert await order.run.attempt() == "charged"
    assert order.run.asked == ["Charge?"]


def tried_before(order: Order) -> None:
    """The runtime saw the step start, as any that paused or failed."""
    order.run.journal.saved(f"step:{order.step._agnt5_config.name}:0", finished=False)


@durable_or_not
async def test_a_0_20_1_run_with_two_answers_in_a_retried_step_stops(durable):
    order = Order(question("Charge?"), durable=durable)
    order.run.saved_by_an_earlier_version("yes", "no")
    tried_before(order)
    await stops(order.run)
    assert order.charged == []


@durable_or_not
async def test_a_0_20_1_run_with_one_answer_in_a_retried_step_goes_on(durable):
    order = Order(question("Charge?"), durable=durable)
    order.run.saved_by_an_earlier_version("yes")
    tried_before(order)
    assert await order.run.attempt() == "charged"
    assert order.run.asked == []


async def test_a_0_20_1_run_goes_on_when_the_step_wasnt_tried_before():
    order = Order(question("Charge?"), durable=True)
    order.run.saved_by_an_earlier_version("yes", "no")
    assert await order.run.attempt() == "not charged: no"
    assert order.charged == ["yes"]


async def test_a_0_20_1_run_whose_second_try_asked_in_an_inner_step_stops():
    order = Order(in_a_step(question("Charge?")), durable=True)
    order.run.saved_by_an_earlier_version("yes", "no")
    tried_before(order)
    order.run.journal.saved("step:confirm:1", "yes")
    order.run.journal.saved("step:confirm:2", finished=False)
    await stops(order.run)
    assert order.charged == []


async def test_a_0_20_1_run_whose_second_try_asked_in_a_function_stops():
    order = Order(in_a_function(question("Charge?")), durable=False)
    order.run.saved_by_an_earlier_version("yes", "no")
    name = order.ask.name
    events = json.loads(order.run.pause["step_events"])
    events.append({"step_name": f"{name}_1", "handler_name": name, "result": "yes"})
    order.run.pause["step_events"] = json.dumps(events)
    await stops(order.run)
    assert order.charged == []


async def test_answers_given_outside_steps_dont_stop_an_old_run():
    async def workflow(context):
        a, b = await context.wait_for_user("A"), await context.wait_for_user("B")

        async def body():
            return await context.step("work", lambda: f"{a} {b}")

        return await context.step(retried(body))

    run = Run(workflow, durable=False)
    for answer in ("one", "two"):
        assert await run.attempt() is None
        await unnamed(run)
        run.answer(answer)
    assert await run.attempt() == "one two"


# A step without retries that the workflow calls again by itself.


@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("where", ["serverless", "durable", "not durable"])
async def test_a_failed_step_isnt_repeated_once_the_next_call_has_asked(where, nested):
    """A resumed run did the first call again, with its yes, after a no."""
    charged = []

    async def workflow(context):
        for number in range(3):

            async def charge(number=number):
                async def ask():
                    return await context.wait_for_user(f"Charge? Try {number}")

                answer = await (context.step("confirm", ask) if nested else ask())
                if answer == "yes":
                    charged.append(number)
                    raise ConnectionError("card network down")
                return f"not charged: {answer}"

            try:
                return await context.step("charge", charge)
            except ConnectionError:
                pass

    run = (
        Serverless(workflow) if where == "serverless" else Run(workflow, durable=where == "durable")
    )
    for answer in ("yes", "no"):
        assert await run.attempt() is None
        (run.metadata if where == "serverless" else run.pause)["user_response"] = answer
    assert await run.attempt() == "not charged: no"
    assert run.asked == ["Charge? Try 0", "Charge? Try 1"]
    assert charged == [0]
