"""Questions in a step with retries: which answer each try gets, also when the
run is resumed and the step starts from the top.

A person approves a charge, the charge fails, and the step is tried again. What
counts then is the answer to the question that this try asks.
"""

from __future__ import annotations

import asyncio
import hashlib
import json

import pytest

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


def in_a_step(ask):
    return lambda context, order: context.step("confirm", lambda: ask(context, order))


def in_a_function(ask):
    # One function for the whole run, as an app has.
    current = {}
    confirm = once(lambda: ask(current["context"], current["order"]))

    def nested(context, order):
        current.update(context=context, order=order)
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


@pytest.mark.parametrize("fails", [1, 2])
@pytest.mark.parametrize("nested", NESTED)
async def test_a_question_inside_an_inner_step_is_asked_once(fails, nested):
    order = Order(NESTED[nested](question("Charge?")), durable=True, fails=fails)
    assert await order.finish("yes") == "charged"
    assert order.run.asked == ["Charge?"]


@pytest.mark.parametrize("text", ["Charge?", lambda tries: f"Charge? Try {tries}"])
@pytest.mark.parametrize("nested", NESTED)
async def test_without_durable_steps_an_inner_step_never_asks_again(nested, text):
    """A resumed run would use the yes of the first try, whatever is said now."""
    order = Order(NESTED[nested](question(text)), durable=False)
    assert await order.run.attempt() is None
    order.run.answer("yes")
    if text == "Charge?" and nested in ("a function", "a retried step"):
        # An inner function has the same place on each try, and so its answer.
        assert await order.run.attempt() == "charged"
        assert order.run.asked == ["Charge?"]
        return
    await stops_unasked(order.run, asked=1)
    assert order.charged == ["yes"]


@pytest.mark.parametrize("nested", NESTED)
async def test_an_inner_step_can_ask_on_the_first_try_that_gets_there(nested):
    """Nothing was asked or finished there before."""
    inner = NESTED[nested](question("Charge?"))

    def ask(context, order):
        if order.tries == 1:
            raise ConnectionError("no route")
        return inner(context, order)

    order = Order(ask, durable=False, fails=0)
    assert await order.finish("yes") == "charged"
    assert order.run.asked == ["Charge?"]


@pytest.mark.parametrize("nested", NESTED)
async def test_a_question_after_an_inner_step_failed_is_asked_once(nested):
    """A resumed run fails there again, and then finds the answer."""

    async def ask(context, order):
        if order.tries == 1:
            raise ConnectionError("no route")
        return await context.wait_for_user("Charge?")

    order = Order(NESTED[nested](ask), durable=False, fails=0)
    assert await order.finish("yes") == "charged"
    assert order.run.asked == ["Charge?"]


async def test_an_inner_step_that_finished_unasked_doesnt_ask_later():
    """The resumed run would take what it returned then, and never the no."""

    async def confirm(context, order):
        if order.tries == 1:
            return "yes"
        return await context.wait_for_user("Charge 1000?")

    order = Order(in_a_step(confirm), durable=False)
    await stops_unasked(order.run, asked=0)
    assert order.charged == ["yes"]


async def test_an_answer_in_another_inner_step_stops_it_too():
    async def ask(context, order):
        name = "first" if order.tries < 3 else "other"
        return await context.step(name, lambda: context.wait_for_user(f"Charge {name}?"))

    order = Order(ask, durable=False)
    assert await order.run.attempt() is None
    order.run.answer("yes")
    await stops_unasked(order.run, asked=1)


async def test_an_inner_step_that_finished_before_the_pause_stops_it_too():
    """The first try only reads its result."""

    async def ask(context, order):
        answer = await context.step("confirm", lambda: context.wait_for_user("Charge?"))
        return await context.wait_for_user("Sure?") and answer

    order = Order(ask, durable=False)
    for _ in range(2):
        assert await order.run.attempt() is None
        order.run.answer("yes")
    await stops_unasked(order.run, asked=2)


async def test_answers_elsewhere_dont_stop_an_inner_step():
    async def ask(context, order):
        await context.step("look up", lambda: 1)
        if order.tries < 3:
            raise ConnectionError("down")
        return await context.step("confirm", lambda: context.wait_for_user("Inside?"))

    order = Order(ask, durable=False, fails=0)
    charge = order.workflow

    async def workflow(context):
        await context.step("before", lambda: context.wait_for_user("Before?"))
        await context.wait_for_user("Outside?")
        return await charge(context)

    order.run = Run(workflow, durable=False)
    assert await order.finish("yes", "yes", "yes") == "charged"
    assert order.run.asked == ["Before?", "Outside?", "Inside?"]


async def stops_unasked(run: Run, asked: int) -> None:
    with pytest.raises(ActivationError, match="nobody was asked.*key.*durable steps") as caught:
        await run.attempt()
    assert caught.value.code is ActivationErrorCode.NON_DETERMINISTIC_REPLAY
    assert len(run.asked) == asked


# The run pauses for something else between the failed try and its next question.


def after(first, then):
    """Asks with ``first`` before a charge fails, and pauses before ``then`` after it."""

    async def ask(context, order):
        if not order.charged:
            return await first(context, order)
        for number in range(order.pauses):
            card = f"card {number}"
            await context.step(card, lambda: context.wait_for_user("Which card?"), key=card)
        return await then(context, order)

    return ask


def order_after(first, then, *, durable, pauses=1, **how):
    order = Order(after(first, then), durable=durable, **how)
    order.pauses = pauses
    return order


@durable_or_not
@pytest.mark.parametrize("last, result", [("no", "not charged: no"), ("yes", "charged")])
@pytest.mark.parametrize("pauses", [1, 2])
async def test_an_old_yes_answers_no_new_question_after_another_pause(
    durable, last, result, pauses
):
    order = order_after(
        question("Charge 10?"), question("Charge 1000?"), durable=durable, pauses=pauses
    )
    assert await order.finish("yes", *["visa"] * pauses, last) == result
    assert order.run.asked == ["Charge 10?", *["Which card?"] * pauses, "Charge 1000?"]


@durable_or_not
async def test_the_same_question_after_another_pause_keeps_its_yes(durable):
    order = order_after(question("Charge 10?"), question("Charge 10?"), durable=durable)
    assert await order.finish("yes", "visa") == "charged"
    assert order.run.asked == ["Charge 10?", "Which card?"]


@pytest.mark.parametrize("nested", NESTED)
async def test_an_old_yes_from_an_inner_step_that_failed_is_not_used_either(nested):
    """The inner step asks and charges, so its own try is the one that fails."""

    async def confirm(context, order):
        amount = 1000 if order.charged else 10
        answer = await context.wait_for_user(f"Charge {amount}?", "approval")
        if answer == "yes" and amount == 10:
            order.charged.append(amount)
            raise ConnectionError("card network down")
        return answer

    ask = NESTED[nested](confirm)
    order = order_after(ask, ask, durable=True, fails=0)
    # A retried inner step asks again before the one around it is tried again.
    result = await order.finish("yes", *(["no", "visa"] if "retried" in nested else ["visa", "no"]))
    assert result == "not charged: no"
    assert order.charged == [10]


@durable_or_not
@pytest.mark.parametrize("inner", [False, True])
@pytest.mark.parametrize("price, answers", [(1000, ["visa", "no"]), (10, ["visa"])])
async def test_a_try_that_fails_before_it_reads_the_yes_counts_too(durable, inner, price, answers):
    """The yes was for the try before, whether or not this one got that far."""

    async def ask(context, order):
        if order.tries == 2:
            raise ConnectionError("down")
        if order.tries > 2:
            await context.step("card", lambda: context.wait_for_user("Which card?"), key="card")
        amount = price if order.tries > 2 else 10
        confirm = question(f"Charge {amount}?")
        if inner:
            return await context.step("confirm", lambda: confirm(context, order), key="confirm")
        return await confirm(context, order)

    order = Order(ask, durable=durable, fails=0)
    result = await order.finish("yes", *answers)
    assert result == ("charged" if price == 10 else "not charged: no")
    assert order.run.asked == ["Charge 10?", "Which card?", "Charge 1000?"][: len(answers) + 1]


@pytest.mark.parametrize(
    "amount, asked", [(1000, ["Charge 10?", "Charge 1000?"]), (10, ["Charge 10?"])]
)
@pytest.mark.parametrize("reads", [True, False])
async def test_a_failed_try_counts_after_a_sleep_too(amount, asked, reads):
    """The timer's dispatch has the answer as it was before the try failed,
    beside the sleep's copy, which knows that it did."""
    tries, charged = [], []

    async def body():
        tries.append(1)
        if len(tries) == 2 and not reads:
            raise ConnectionError("down")
        if len(tries) > 2:
            await run.last.sleep(60, name="cool off")
        price = amount if len(tries) > 2 else 10
        if await run.last.wait_for_user(f"Charge {price}?", "approval") != "yes":
            return "not charged"
        if len(tries) == 2:
            raise ConnectionError("card network down")
        charged.append(price)
        return "charged"

    pay = retried(body)
    run = Run(lambda context: context.step(pay), durable_suspension_v1="true")
    assert await run.attempt() is None
    run.answer("yes")
    assert await run.attempt() is None
    assert run.slept == 1
    result = await run.attempt()
    if amount == 1000:
        assert result is None
        run.answer("no")
        result = await run.attempt()
    assert (result, charged) == (("charged", [10]) if amount == 10 else ("not charged", []))
    assert run.asked == asked


@durable_or_not
async def test_a_failed_try_leaves_the_answers_of_other_steps_alone(durable):
    """A text with a time isn't asked again when only a step beside or inside failed."""
    times = iter(range(1000))
    failed = []

    async def fails():
        await run.last.wait_for_user("Beside?")
        if "beside" not in failed:
            failed.append("beside")
            raise ConnectionError("down")

    async def fails_inside():
        if "inside" not in failed:
            failed.append("inside")
            raise ConnectionError("down")

    beside, inside = retried(fails), retried(fails_inside)

    async def ship():
        answer = await run.last.wait_for_user(f"Ship at {next(times)}?")
        await run.last.step(inside, key="inside")
        await run.last.wait_for_user("Which card?")
        await run.last.wait_for_user("Which address?")
        return answer

    asks = retried(ship)

    async def workflow(context):
        return (await asyncio.gather(context.step(asks), context.step(beside)))[0]

    run = Run(workflow, durable=durable)
    answers = {"Beside?": "ok", "Which card?": "visa", "Which address?": "home"}
    for _ in answers:
        assert await run.attempt() is None
        run.answer(answers.get(run.asked[-1], "yes"))
    assert await run.attempt() is None
    run.answer(answers.get(run.asked[-1], "yes"))
    assert await run.attempt() == "yes"
    assert sorted(run.asked) == ["Beside?", "Ship at 0?", "Which address?", "Which card?"]
    assert sorted(failed) == ["beside", "inside"]


@durable_or_not
@pytest.mark.parametrize("pauses", [0, 1])
@pytest.mark.parametrize("fails", [0, 1, 3])
async def test_a_text_with_a_time_is_asked_once_for_each_failure(durable, pauses, fails):
    """No attempt shows the time that the one before it showed."""
    times = iter(range(1000))
    ask = question(lambda _: f"Charge at {next(times)}?")
    order = order_after(ask, ask, durable=durable, pauses=pauses, fails=fails)
    result = await order.finish(*["yes"] * (1 + fails + (pauses if fails else 0)))
    assert result == "charged"
    assert len(order.charged) == fails + 1
    asked = [text for text in order.run.asked if text != "Which card?"]
    assert len(asked) == fails + 1


@durable_or_not
async def test_a_text_with_a_time_keeps_its_answer_when_no_try_failed(durable):
    """Another pause isn't a failure, so the question is still known by its place."""
    times = iter(range(1000))

    async def ask(context, order):
        answer = await context.wait_for_user(f"Charge at {next(times)}?")
        await context.wait_for_user("Which card?")
        await context.wait_for_user("Which address?")
        return answer

    order = Order(ask, durable=durable, fails=0)
    assert await order.finish("yes", "visa", "home") == "charged"
    assert order.run.asked == ["Charge at 0?", "Which card?", "Which address?"]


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
async def test_a_text_with_a_time_outside_steps_with_retries_is_asked_once_more(durable):
    asked = []

    async def workflow(context):
        async def body():
            asked.append(1)
            return await context.wait_for_user(f"Go on at 12:0{len(asked)}?")

        return await context.step("ask", body)

    run = Run(workflow, durable=durable)
    for _ in range(2):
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
            ask = lambda: current.wait_for_user(f"Charge {side}?")  # noqa: E731
            answer = await current.step("confirm", ask, key=side)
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


@durable_or_not
@pytest.mark.parametrize("as_function", [True, False])
async def test_a_key_that_names_the_input_finds_its_answer(durable, as_function):
    """A first try that asks to charge 10, and later ones to charge 1000."""
    current = {}

    async def confirm(amount):
        return await current["context"].wait_for_user(f"Charge {amount}?")

    declared = once(confirm)

    def ask(context, order):
        current["context"] = context
        amount = 10 if order.tries < 3 else 1000
        given = (declared, amount) if as_function else ("confirm", confirm, amount)
        return context.step(*given, key=f"confirm-{amount}")

    order = Order(ask, durable=durable)
    assert await order.finish("yes", "no") == "not charged: no"
    assert order.run.asked == ["Charge 10?", "Charge 1000?"]


# Runs that began on an earlier version.


def before_this_version(run: Run) -> None:
    """Take out what earlier versions with names don't save in a pause."""
    events = json.loads(run.pause["step_events"])
    events = [event for event in events if not event["step_name"].endswith("/question")]
    for event in events:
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
    order = Order(in_a_step(question("Charge?")), durable=False, fails=0)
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
