"""An answer is only ever used for the question it was given to.

Code that runs side by side can reach its questions in another order in a
resumed run, and a question that is skipped moves the next one into its place.
Each answer here names its question, so a mix-up shows.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime
import enum
import hashlib
import json
import random
import sys
import time
from unittest.mock import create_autospec

import pydantic
import pytest

from agnt5 import Agent, tool
from agnt5.activation import ActivationWriteOutcome, ActivationWriteResult, activation_id
from agnt5.context import _current_context, set_current_context
from agnt5.exceptions import ActivationError, ActivationErrorCode
from agnt5.lm import Message
from agnt5.serverless import WorkerlessSuspension
from agnt5.tool import AskUserTool, RequestApprovalTool
from agnt5.workflow import WorkflowContext, WorkflowState

from .test_questions import NAME, Run, Serverless, Turns, kept_results, unnamed  # noqa: F401
from .test_step_numbers import Journal

pytestmark = pytest.mark.asyncio

# The module. In the package, its name is the decorator.
WORKFLOW = sys.modules["agnt5.workflow"]

# The number of the first question that is asked again in its place.
AGAIN = 1_000_000


def to(question: str) -> str:
    return f"answer to {question}"


class Lost(BaseException):
    """The worker is gone."""


class Remote(Journal):
    """A runtime that takes a moment to answer, so another branch gets its turn."""

    async def begin(self, request):
        await asyncio.sleep(0)
        return await super().begin(request)


class OneWrite(Remote):
    """A runtime that records a step of a first attempt with one write."""

    async def write(self, write):
        request = write.request
        identity = activation_id(
            request.project_id,
            request.run_id,
            request.parent_activation_id,
            request.kind,
            request.stable_key,
        )
        self.attempts[identity] = write.attempt
        status = "ACTIVE"
        if write.completed is not None:
            self.committed[identity] = write.completed.output
            self.finished.add(request.stable_key)
            status = "COMPLETED"
        elif write.failed is not None:
            status = "RETRY_READY" if write.failed.retryable else "FAILED"
        return ActivationWriteResult(
            outcome=ActivationWriteOutcome.WRITTEN,
            activation_id=identity,
            attempt=write.attempt,
            accepted_journal_offset=40,
            status=status,
            fence_token=b"late" if status == "ACTIVE" else b"",
        )


async def in_context(workflow, context, run):
    """Runs the workflow as the SDK does, with its context as the current one."""
    token = set_current_context(context)
    try:
        return await workflow(context, run)
    finally:
        _current_context.reset(token)


class Worker(Run):
    """Runs a workflow that gets the context and this, to the end."""

    def __init__(self, workflow, mode="durable", **metadata):
        super().__init__(
            lambda context: in_context(workflow, context, self),
            durable=mode != "not durable",
            **metadata,
        )
        self.passes = 0
        self.answers = to
        self.journal = Remote()
        if mode == "one write":
            self.journal = OneWrite()
            self.metadata |= {"activation_writes_v1": "true", "activations_recorded": "none"}

    def context(self):
        context = super().context()
        context._worker.emit_event_sync = lambda *_args, **_kwargs: None
        # The state comes back with the resumed run, as the worker loads it.
        metadata = context._trace_metadata
        if metadata.get("workflow_state"):
            entity = context._workflow_entity
            entity._state = WorkflowState(json.loads(metadata["workflow_state"]), entity)
        return context

    async def attempt(self):
        self.passes += 1
        try:
            return await super().attempt()
        finally:
            if "activations_recorded" in self.metadata:
                self.metadata["activations_recorded"] = "some"

    async def finish(self, limit=12):
        for _ in range(limit):
            result = await self.attempt()
            if result is not None:
                return result
            if not self.sleeping:
                self.answer(self.answers(self.asked[-1]))
        raise AssertionError(f"still asking: {self.asked}")


class Hosted(Serverless):
    """The same for a serverless workflow."""

    def __init__(self, workflow):
        super().__init__(lambda context: in_context(workflow, context, self))
        self.passes = 0
        self.numbers: list[int] = []
        self.answers = to

    async def attempt(self):
        self.passes += 1
        try:
            result = await super().attempt()
        except WorkerlessSuspension as pause:
            self.checkpoint, self.metadata = pause.checkpoint, {}
            return None
        if result is None:
            self.numbers.append(int(self.metadata["pause_index"]))
            self.metadata["user_response"] = self.answers(self.asked[-1])
        return result

    async def finish(self, limit=12):
        for _ in range(limit):
            result = await self.attempt()
            if result is not None:
                return result
        raise AssertionError(f"still asking: {self.asked}")


WORKERS = {
    "durable": lambda workflow: Worker(workflow),
    "one write": lambda workflow: Worker(workflow, "one write"),
    "not durable": lambda workflow: Worker(workflow, "not durable"),
    "serverless": Hosted,
}
on_each = pytest.mark.parametrize("start", WORKERS.values(), ids=WORKERS)
on_workers = pytest.mark.parametrize("mode", ["durable", "one write", "not durable"])


def own(answers: dict[str, str]) -> bool:
    return all(answer == to(question) for question, answer in answers.items())


async def after_steps(context, times: dict[str, float]) -> dict[str, str]:
    """A branch for each question, which asks it after a step of this length."""

    async def branch(question):
        await context.step(f"before {question}", lambda: asyncio.sleep(times[question], "ready"))
        return await context.wait_for_user(question)

    return dict(zip(times, await asyncio.gather(*map(branch, times))))


@on_each
@pytest.mark.parametrize(
    "times",
    [
        {"Refund order 1?": 0.08, "Delete account 2?": 0.005},
        {"Refund order 1?": 0.005, "Delete account 2?": 0.08},
        {"Refund order 1?": 0.08, "Delete account 2?": 0.005, "Close ticket 3?": 0.04},
        {"Refund order 1?": 0.04, "Delete account 2?": 0.08, "Close ticket 3?": 0.005},
    ],
    ids=["last first", "first first", "three", "three, last first"],
)
async def test_branches_that_ask_after_a_step_get_their_own_answers(start, times):
    run = start(lambda context, _run: after_steps(context, times))
    result = await run.finish()
    assert own(result) and len(result) == len(times)
    assert sorted(run.asked) == sorted(times), "each was asked once"


async def in_this_order(context, orders, run) -> dict[str, str]:
    """A branch for each question. They come in another order in each pass."""
    order = orders[min(run.passes, len(orders)) - 1]

    async def branch(question):
        if question not in order:
            await asyncio.sleep(0.15)
        else:
            await asyncio.sleep(0.01 * order.index(question))
        return await context.wait_for_user(question)

    names = sorted(orders[-1])
    return dict(zip(names, await asyncio.gather(*map(branch, names))))


@on_each
@pytest.mark.parametrize(
    "orders", [["A", "BA", "CBA"], ["A", "BA", "CAB"], ["A", "BA", "CBA", "DCBA"], ["B", "AB"]]
)
async def test_another_branch_asks_first_in_each_pass(start, orders):
    run = start(lambda context, run: in_this_order(context, orders, run))
    result = await run.finish()
    assert own(result) and "".join(result) == "".join(sorted(orders[-1]))
    assert sorted(run.asked) == sorted(orders[-1])


@on_each
@pytest.mark.parametrize("seed", range(6))
async def test_branches_in_any_order(start, seed):
    pick = random.Random(seed)
    orders = ["".join(pick.sample("ABCD", 4)) for _ in range(7)]
    run = start(lambda context, run: in_this_order(context, orders, run))
    assert own(await run.finish())
    assert sorted(run.asked) == list("ABCD")


def sleeps(workflow, mode="durable") -> Worker:
    return Worker(workflow, mode, durable_suspension_v1="true")


async def test_a_question_behind_a_skipped_one_is_asked():
    seen = []

    async def workflow(context, _run):
        for question in ("Page 0 ok?", "Refund 500?"):
            if not context.state.get(question):
                seen.append((question, await context.wait_for_user(question)))
                context.state.set(question, True)
                await context.sleep(60, name=f"after {question}")
        return "done"

    run = sleeps(workflow)
    assert await run.finish() == "done"
    assert run.asked == ["Page 0 ok?", "Refund 500?"]
    assert all(answer == to(question) for question, answer in seen)


@pytest.mark.parametrize("sleep", [True, False])
async def test_a_loop_over_pages_asks_about_each(sleep):
    seen = []

    async def workflow(context, _run):
        for page in range(context.state.get("next", 0), 5):
            question = f"Page {page} ok?"
            seen.append((question, await context.wait_for_user(question)))
            context.state.set("next", page + 1)
            if sleep:
                await context.sleep(60, name=f"nap {page}")
        return "done"

    run = sleeps(workflow)
    assert await run.finish() == "done"
    assert run.asked == [f"Page {page} ok?" for page in range(5)]
    assert all(answer == to(question) for question, answer in seen)


async def test_a_question_behind_a_skipped_one_with_a_time_in_it():
    seen = []

    async def workflow(context, run):
        if not context.state.get("ok"):
            await context.wait_for_user(f"At 12:0{run.passes} ok?")
            context.state.set("ok", True)
        await context.sleep(60, name="nap")
        seen.append(await context.wait_for_user("Refund 500?"))
        return "done"

    run = sleeps(workflow)
    # The time is asked about twice, and neither answer is for the refund. Its
    # own isn't certain then, so the run stops or uses only that.
    try:
        await run.finish()
    except ActivationError as error:
        assert error.code is ActivationErrorCode.NON_DETERMINISTIC_REPLAY
    assert run.asked[:2] == ["At 12:01 ok?", "At 12:02 ok?"]
    assert all(answer == to("Refund 500?") for answer in seen)


def timed(run) -> str:
    return f"Pay by 12:{run.passes:02}?"


@on_each
async def test_a_text_with_a_time_is_asked_once_more(start):
    async def workflow(context, run):
        pay = await context.wait_for_user(timed(run))
        return {"pay": pay, "B": await context.wait_for_user("B"), "last": run.asked[:]}

    run = start(workflow)
    result = await run.finish()
    assert run.asked == ["Pay by 12:01?", "Pay by 12:02?", "B"]
    assert result["pay"] == to("Pay by 12:02?"), "the latest answer given there"
    assert result["B"] == to("B")
    assert run.numbers == [0, AGAIN, 1]


@on_each
async def test_a_text_with_a_time_beside_another_question_stops_the_run(start):
    used = []

    async def workflow(context, run):
        async def branch(text):
            answer = await context.wait_for_user(text)
            used.append((text, answer))
            return answer

        return await asyncio.gather(branch(timed(run)), branch("B"))

    run = start(workflow)
    with pytest.raises(ActivationError) as stopped:
        await run.finish()
    assert stopped.value.code is ActivationErrorCode.NON_DETERMINISTIC_REPLAY
    for part in ("text that doesn't change", "question 1", "start this run again"):
        assert part in str(stopped.value)
    assert "Pay by" not in str(stopped.value) and "answer to" not in str(stopped.value)
    assert all(answer == to(question) for question, answer in used)
    assert len([text for text in run.asked if text != "B"]) == 2


@on_each
async def test_a_text_whose_words_change_stops_the_run(start):
    days = ["Monday", "Tuesday", "Friday"]

    async def workflow(context, run):
        return await context.wait_for_user(f"Pay on {days[run.passes - 1]}?")

    run = start(workflow)
    with pytest.raises(ActivationError, match="text that doesn't change"):
        await run.finish()
    assert run.asked == ["Pay on Monday?", "Pay on Tuesday?"]


INPUTS = {
    "text": {},
    "approval": {"input_type": "approval", "options": [{"id": "yes", "label": "Yes"}]},
    "select": {"input_type": "select", "options": [{"id": "yes", "label": "Yes"}]},
    "multiselect": {"input_type": "multiselect", "options": [{"id": "yes", "label": "Yes"}]},
}


@pytest.fixture
def quick(monkeypatch):
    """Nothing runs beside these questions, so there is nothing to wait for."""
    monkeypatch.setattr("agnt5.activation._SUSPEND_QUIET_SECONDS", 0.01)
    monkeypatch.setattr("agnt5.workflow_activation._SUSPEND_QUIET_SECONDS", 0.01)
    monkeypatch.setattr(WORKFLOW, "TURN_SECONDS", 0.01, raising=False)
    monkeypatch.setattr("agnt5._questions.TURN_SECONDS", 0.01, raising=False)


def asks_each(texts, used, **options):
    """Asks with the next of these texts each time the run goes on."""

    async def workflow(context, run):
        text = texts[min(run.passes, len(texts)) - 1]
        answer = await context.wait_for_user(text, **options)
        used.append((text, answer))
        return "done"

    return workflow


@on_each
@pytest.mark.parametrize("input_type", INPUTS)
@pytest.mark.parametrize(
    "texts",
    [
        ["Pay $10?", "Pay $20?", "Pay $999999?"],
        ["Pay on 2027-01-01?", "Pay on 2027-01-02?", "Pay on 2027-01-03?"],
        ["Delete account 17?", "Delete account 18?", "Delete account 19?"],
        ["Delete a1f:02?", "Delete a1f:03?", "Delete a1f:04?"],
        ["Order #12:01?", "Order #12:02?", "Order #12:03?"],
        ["Split 10:90?", "Split 20:80?", "Split 30:70?"],
        ["Pay $10 by 12:01?", "Pay $20 by 12:02?", "Pay $999999 by 12:03?"],
        ["Pay $12:01?", "Pay $12:02?", "Pay $12:03?"],
        ["Pay at 12:01?", "Pay at 12:02?", "Pay in 12:03?"],
        ["At 2027-01-01T14:05:01Z?", "At 2027-01-02T14:05:02Z?", "At 2027-01-03T14:05:03Z?"],
        ["At 2027-01-01T14:05:01Z?", "At 2027-01-01T14:05:02Z?", "At 2027-01-01T14:05:02+09:00?"],
        ["At 14:05:01+00:00?", "At 14:05:02+00:00?", "At 14:05:03-08:00?"],
        ["At 14:05:01+00:00?", "At 14:05:02+00:00?", "At 14:05:03?"],
    ],
    ids=[
        "amount",
        "date",
        "ID",
        "mixed ID",
        "marked ID",
        "ratio",
        "time beside",
        "price",
        "words",
        "timestamp's date",
        "timestamp's zone",
        "clock's zone",
        "no zone",
    ],
)
async def test_an_answer_is_for_no_other_amount_date_or_id(start, texts, input_type, quick):
    used = []
    run = start(asks_each(texts, used, **INPUTS[input_type]))
    run.answers = lambda _question: "yes"
    with pytest.raises(ActivationError, match="in a step") as stopped:
        await run.finish()
    assert stopped.value.code is ActivationErrorCode.NON_DETERMINISTIC_REPLAY
    assert run.asked == texts[:2] and used == []


@on_each
@pytest.mark.parametrize("input_type", INPUTS)
@pytest.mark.parametrize(
    "time",
    [
        "3:0{}",
        "14:05:0{}",
        "2:0{}pm",
        "2:0{} PM",
        "(14:0{})",
        "14:05:03.12345{}",
        "14:05:0{}.5+00:00",
        "2027-01-01T14:05:0{}Z",
        "2027-01-01T14:05:03.12{}+02:00",
    ],
)
async def test_only_the_time_of_day_can_change_and_never_in_an_approval(
    start, time, input_type, quick
):
    used = []
    texts = [f"It is {time.format(n)}. Pay $20?" for n in (1, 2, 3)]
    run = start(asks_each(texts, used, **INPUTS[input_type]))
    run.answers = lambda _question: "yes"
    if input_type == "approval":
        with pytest.raises(ActivationError, match="in a step"):
            await run.finish()
        assert used == []
    else:
        assert await run.finish() == "done"
        assert [text for text, _ in used] == [texts[2]]
    assert run.asked == texts[:2]


@on_each
async def test_the_same_text_in_two_places_is_asked_twice(start):
    async def workflow(context, _run):
        first = await context.wait_for_user("Go on?")
        return [first, await context.wait_for_user("Go on?")]

    run = start(workflow)
    given = iter(["yes", "no"])
    run.answers = lambda _question: next(given)
    assert await run.finish() == ["yes", "no"]
    assert run.numbers == [0, 1]


@on_each
async def test_the_same_text_in_a_finished_step_answers_no_question_outside(start):
    async def workflow(context, _run):
        first = await context.step("a", lambda: context.wait_for_user("Go on?"))
        return [first, await context.wait_for_user("Go on?")]

    run = start(workflow)
    given = iter(["yes", "no"])
    run.answers = lambda _question: next(given)
    assert await run.finish() == ["yes", "no"]
    assert run.numbers == [0, 1]


@on_each
async def test_branches_that_ask_the_same_text_each_get_an_answer(start):
    """Which one gets which can't be told."""

    async def workflow(context, _run):
        return await asyncio.gather(*(context.wait_for_user("Go on?") for _ in range(2)))

    run = start(workflow)
    given = iter(["yes", "no"])
    run.answers = lambda _question: next(given)
    assert sorted(await run.finish()) == ["no", "yes"]


@on_each
async def test_other_options_are_another_question(start):
    def options(*names):
        return {"input_type": "select", "options": [{"id": name, "label": name} for name in names]}

    async def workflow(context, run):
        async def branch(first, *names):
            await asyncio.sleep(0.02 if (run.passes > 1) is first else 0)
            return await context.wait_for_user("Which?", **options(*names))

        return await asyncio.gather(branch(True, "a", "b"), branch(False, "c", "d"))

    run = start(workflow)
    given = iter(["a", "c"])
    run.answers = lambda _question: next(given)
    assert await run.finish() == ["a", "c"]


@on_each
async def test_steps_of_one_name_in_two_branches_never_swap_answers(start):
    """Which of them is the first call of the name can change between passes.
    Asking once more is fine."""

    async def workflow(context, run):
        async def branch(question, first):
            await asyncio.sleep(0.02 if (run.passes % 2 == 1) is first else 0)
            return question, await context.step("ask", lambda: with_name(context, question))

        async def with_name(context, question):
            return [question, await context.wait_for_user(question)]

        return [asked for _, asked in await asyncio.gather(branch("A", True), branch("B", False))]

    run = start(workflow)
    for question, answer in await run.finish():
        assert answer == to(question)
    assert len(run.asked) <= 4


@on_each
async def test_steps_of_one_name_in_three_branches_never_swap_answers(start):
    """The texts differ in a number only, as the ones of a text with a time do."""
    got = []

    async def workflow(context, run):
        async def branch(order):
            await asyncio.sleep(0.01 * ((order + run.passes) % 3))
            question = f"Pay order {order}?"

            async def body():
                got.append((question, await context.wait_for_user(question)))

            await context.step("ask", body)

        await asyncio.gather(*map(branch, range(3)))
        return "done"

    run = start(workflow)
    try:
        await run.finish()
    except ActivationError as stopped:
        assert "a key of their own" in str(stopped)
    assert all(answer == to(question) for question, answer in got)


# Agents


def one_text(context, got, *calls):
    """An agent whose tool asks the same text in each call."""

    @tool(name="charge")
    async def charge(ctx, order: int) -> str:
        """Charge an order."""
        answer = await context.wait_for_user("Approve?")
        got[order] = answer
        return f"answered {answer}"

    turns = [[("charge", {"order": order}) for order in turn] for turn in calls]
    return Agent(name="desk", model=Turns(*turns), instructions="Ask.", tools=[charge])


@pytest.mark.parametrize("mode", ["durable", "not durable"])
@pytest.mark.parametrize("calls", [([1], [2]), ([1, 2],)], ids=["in order", "side by side"])
async def test_two_calls_that_ask_the_same_text_keep_their_answers(mode, calls, kept_results):  # noqa: F811
    got, given = {}, []

    async def workflow(context, _run):
        await one_text(context, got, *calls).run("go", context=context)
        return "done"

    run = Worker(workflow, mode)
    answers = iter(["yes", "no"])
    run.answers = lambda _question: given.append(next(answers)) or given[-1]
    assert await run.finish() == "done"
    assert got == {1: "yes", 2: "no"}
    assert run.asked == ["Approve?"] * 2


@on_workers
async def test_agents_in_branches_that_ask_the_user(mode, kept_results):  # noqa: F811
    got = {}

    class Ask(AskUserTool):
        async def _handler(self, ctx, question: str) -> str:
            got[question] = await super()._handler(ctx, question)
            return f"answered {question}"

    async def workflow(context, run):
        async def branch(question, late):
            await asyncio.sleep(0.02 if (run.passes % 2 == 1) is late else 0)
            model = Turns([("ask_user", {"question": question})])
            agent = Agent(name=f"desk {question}", model=model, instructions="Ask.", tools=[Ask()])
            await agent.run("go", context=context)

        await asyncio.gather(branch("A", True), branch("B", False))
        return "done"

    run = Worker(workflow, mode)
    assert await run.finish() == "done"
    assert got == {"A": to("A"), "B": to("B")}


def words(run, model_says, got, tools, **options):
    """An agent whose model asks in the words of this pass, and answers with what
    it is told."""

    class Says(Turns):
        async def generate(self, request):
            turns = model_says(run.passes)
            self.turns = [[turn] for turn in turns]
            results = [m.content for m in request.messages if m.tool_call_id is not None]
            got.extend(json.loads(result) for result in results)
            return await super().generate(request)

    return Agent(name="desk", model=Says(), instructions="Ask.", tools=tools, **options)


@on_workers
async def test_a_model_that_asks_in_other_words_is_told_what_was_asked(mode):
    got = []

    async def workflow(context, run):
        def says(number):
            asks = {1: "Which city?", 2: "What city is it?", 3: "Your city, please?"}[number]
            return [("ask_user", {"question": asks}), ("ask_user", {"question": "B"})]

        await words(run, says, got, [AskUserTool()]).run("go", context=context)
        return "done"

    run = Worker(workflow, mode)
    assert await run.finish() == "done"
    assert run.asked == ["Which city?", "B"]
    told = f'The user was asked "Which city?" and answered "{to("Which city?")}".'
    assert set(got) == {told, to("B")}


@on_workers
async def test_a_model_that_asks_for_an_approval_in_other_words(mode):
    got = []

    async def workflow(context, run):
        def says(number):
            return [("request_approval", {"action": f"{'delete' if number == 1 else 'drop'} x"})]

        await words(run, says, got, [RequestApprovalTool()]).run("go", context=context)
        return "done"

    run = Worker(workflow, mode)
    run.answers = lambda _question: "approve"
    assert await run.finish() == "done"
    assert got == [
        'The user was asked "Action: delete x\n\nDo you approve?" and answered "approve".'
    ]


@on_workers
async def test_a_model_that_finds_other_words_after_a_later_question(mode):
    """The answer was used for the same words once, and is still for this call."""
    got = []

    async def workflow(context, run):
        def says(number):
            action = "delete x" if number < 3 else "drop x"
            return [
                ("request_approval", {"action": action}),
                ("ask_user", {"question": "B"}),
                ("ask_user", {"question": "C"}),
            ]

        tools = [RequestApprovalTool(), AskUserTool()]
        await words(run, says, got, tools).run("go", context=context)
        return "done"

    run = Worker(workflow, mode)
    assert await run.finish() == "done"
    first = "Action: delete x\n\nDo you approve?"
    assert run.asked == [first, "B", "C"]
    told = f'The user was asked "{first}" and answered "{to(first)}".'
    assert set(got) == {to(first), told, to("B"), to("C")}


@pytest.mark.parametrize("mode", ["durable", "one write"])
async def test_an_agent_with_another_task_asks_its_own_question(mode):
    got = []

    async def workflow(context, run):
        item = context.state.get("item", 1)

        def says(_number):
            return [("request_approval", {"action": f"delete {item}"})]

        while item < 3:
            agent = words(run, says, got, [RequestApprovalTool()])
            await agent.run("go", context=context, prompt_context={"item": item})
            await context.wait_for_user(f"Done with {item}?")
            item += 1
            context.state.set("item", item)
            await context.sleep(60, name=f"after {item}")
        return "done"

    run = sleeps(workflow, mode)
    assert await run.finish() == "done"
    approve = "Action: delete {}\n\nDo you approve?".format
    assert run.asked == [approve(1), "Done with 1?", approve(2), "Done with 2?"]
    assert set(got) == {to(approve(1)), to(approve(2))}


class Plain:
    """Says nothing of what it holds."""

    def __init__(self, item):
        self.item = item

    def __repr__(self):
        return "Plain"


def _cycle(item):
    cycle = {"item": item}
    cycle["self"] = cycle
    return cycle


@pytest.mark.parametrize(
    "given",
    [Plain, _cycle, lambda item: {Plain(item)}, lambda _item: float("nan"), lambda n: {n: "x"}],
    ids=["object", "cycle", "set", "NaN", "number as key"],
)
async def test_an_agent_given_what_cannot_be_compared_asks_again(given):
    got = []

    async def workflow(context, run):
        def says(number):
            action = "delete x" if number < 3 else "drop x"
            return [("request_approval", {"action": action}), ("ask_user", {"question": "B"})]

        agent = words(run, says, got, [RequestApprovalTool(), AskUserTool()])
        await agent.run("go", context=context, prompt_context={"given": given(run.passes)})
        return "done"

    run = Worker(workflow)
    with_first = ["Action: delete x\n\nDo you approve?", "B"]
    assert await run.finish() == "done"
    assert run.asked == [*with_first, "Action: drop x\n\nDo you approve?"]
    assert set(got) == {to(question) for question in run.asked}


async def test_an_agent_given_messages_and_bytes_is_told_what_was_asked():
    got = []

    async def workflow(context, run):
        def says(number):
            action = "delete x" if number < 3 else "drop x"
            return [("request_approval", {"action": action}), ("ask_user", {"question": "B"})]

        agent = words(run, says, got, [RequestApprovalTool(), AskUserTool()])
        history = [Message.user("Hello"), {"role": "user", "content": "there"}]
        await agent.run("go", context=context, history=history, prompt_context={"key": b"1"})
        return "done"

    run = Worker(workflow)
    assert await run.finish() == "done"
    assert run.asked == ["Action: delete x\n\nDo you approve?", "B"]


@on_workers
async def test_a_confirmed_call_with_an_object_without_a_text_is_not_run(mode):
    """Its text is an address, and another object can have that one later."""
    ran = []

    class Order:
        pass

    order = Order()

    @tool(name="pay", confirmation=True)
    async def pay(ctx, orders: list) -> str:
        """Pay."""
        ran.append(orders)
        return "paid"

    run = Worker(lambda context, _run: pay.invoke(context, orders=[order]), mode)
    run.answers = lambda _question: "approve"
    assert "can't be told apart" in await run.finish()
    assert ran == [] and run.asked == []


async def test_a_confirmed_call_with_a_date_runs_without_durable_steps():
    """Nor does the address in a text that the model wrote stop it."""

    @tool(name="pay", confirmation=True)
    async def pay(ctx, day, note: str) -> str:
        """Pay."""
        return f"paid on {day}"

    day, note = datetime.date(2027, 1, 1), "<Order at 0x7f00>"
    run = Worker(lambda context, _run: pay.invoke(context, day=day, note=note), "not durable")
    run.answers = lambda _question: "approve"
    assert await run.finish() == "paid on 2027-01-01"
    assert len(run.asked) == 1


@pytest.mark.parametrize("words_change", [False, True])
async def test_a_step_that_waits_for_the_answer_does_not_hold_it_up(words_change, monkeypatch):
    """Other work gets its turn first, but not for ever."""
    monkeypatch.setattr(WORKFLOW, "SETTLE_SECONDS", 0.3, raising=False)
    texts = ["Pay by 12:01?", "Pay by 12:02?", "Pay in 12:03?" if words_change else "Pay by 12:03?"]

    async def workflow(context, run):
        if run.passes < 3:
            return await context.wait_for_user(texts[run.passes - 1])
        answer = asyncio.get_running_loop().create_future()

        async def uses_it():
            return await answer

        step = asyncio.ensure_future(context.step("uses it", uses_it))
        await asyncio.sleep(0.01)
        try:
            answer.set_result(await context.wait_for_user(texts[2]))
        finally:
            if not answer.done():
                step.cancel()
        return await step

    run = Worker(workflow)
    if words_change:
        with pytest.raises(ActivationError, match="in a step"):
            await asyncio.wait_for(run.finish(), 10)
    else:
        assert await asyncio.wait_for(run.finish(), 10) == to(texts[1])
    assert run.asked == texts[:2]


@pytest.mark.parametrize("how", ["a callback", "a subclass", "a tool", "the workflow"])
async def test_code_never_gets_the_answer_to_other_words(how):
    """It is asked again, and then the run stops: code could take it for a yes."""
    got = []

    class Asks(RequestApprovalTool):
        async def _handler(self, ctx, action: str) -> str:
            got.append(await super()._handler(ctx, action))
            return got[-1]

    async def workflow(context, run):
        action = {1: "delete x", 2: "drop x", 3: "remove x"}[run.passes]
        if how == "the workflow":
            got.append(await RequestApprovalTool().invoke(context, action=action))
            return "done"

        @tool(name="check", durable=False)
        async def check(ctx) -> str:
            """Ask."""
            got.append(await RequestApprovalTool().invoke(ctx, action=action))
            return "checked"

        calls = [("request_approval", {"action": action})]
        options = {}
        tools = [Asks() if how == "a subclass" else RequestApprovalTool()]
        if how == "a tool":
            calls, tools = [("check", {})], [check]
        elif how == "a callback":
            options = {"after_tool_callback": lambda _call, result: got.append(result)}
        await words(run, lambda _pass: calls, [], tools, **options).run("go", context=context)
        return "done"

    run = Worker(workflow)
    run.answers = lambda _question: "approve"
    with pytest.raises(ActivationError, match="text that doesn't change"):
        await run.finish()
    assert got == []
    assert len(run.asked) == 2


@on_workers
async def test_nobody_is_asked_about_a_call_that_will_be_refused(mode):
    got = []

    @tool(name="pay", confirmation=True)
    async def pay(ctx, order: int) -> str:
        """Pay."""
        raise AssertionError("nobody approved this")

    async def workflow(context, run):
        def says(number):
            return [("pay", {"order": number}), ("ask_user", {"question": "B"})]

        await words(run, says, got, [pay, AskUserTool()]).run("go", context=context)
        return "done"

    run = Worker(workflow, mode)
    run.answers = lambda question: "approve" if "pay" in question else to(question)
    assert await run.finish() == "done"
    assert len(run.asked) == 2 and run.asked[1] == "B"
    assert "differs from the one the user was asked to approve" in got[0] and got[-1] == to("B")


@on_workers
async def test_confirmed_tools_in_branches_run_only_on_their_own_yes(mode):
    ran = []

    async def workflow(context, run):
        @tool(name="pay", confirmation=True)
        async def pay(ctx, order: int) -> str:
            """Pay."""
            ran.append(order)
            return f"paid {order}"

        async def branch(order):
            first = (run.passes % 2 == 1) is (order == 1)
            await asyncio.sleep(0 if first else 0.02)
            return await pay.invoke(context, order=order)

        return await asyncio.gather(branch(1), branch(2))

    run = Worker(workflow, mode)
    run.answers = lambda question: "approve" if '"order": 2' in question else "reject"
    await run.finish()
    assert set(ran) <= {2}


# What a step returned, in the text of a question


class Model(pydantic.BaseModel):
    id: int


@dataclasses.dataclass
class Data:
    id: int


class Kind(enum.Enum):
    LATE = "late"


TYPED = {
    "model": lambda: Model(id=7),
    "dataclass": lambda: Data(7),
    "tuple": lambda: (1, 2),
    "datetime": lambda: datetime.datetime(2027, 1, 1, 10, 0),
    "date": lambda: datetime.date(2027, 1, 1),
    "enum": lambda: Kind.LATE,
    "set": lambda: {7},
    "models": lambda: [Model(id=7), Model(id=8)],
    "model in a dict": lambda: {"order": Model(id=7), "count": 1},
    "all in one": lambda: {"at": datetime.date(2027, 1, 1), "of": [(Kind.LATE, Data(7)), {8}]},
}


def after_a_pause(start, value):
    """The value, or what is left of it where a pause keeps only its text."""
    if start is not WORKERS["not durable"]:
        return value
    return json.loads(json.dumps(WORKFLOW._sanitize_for_json(value)))


@on_each
@pytest.mark.parametrize("input_type", INPUTS)
@pytest.mark.parametrize("returned", TYPED.values(), ids=TYPED)
@pytest.mark.parametrize("show", [str, repr, lambda value: f"{value}, or {[value]}"])
async def test_what_a_step_returned_prints_another_way_after_a_pause(
    start, returned, show, input_type, quick
):
    """Also when the answer was used before."""
    got = []

    async def workflow(context, _run):
        value = await context.step("load", returned)
        got.append(await context.wait_for_user(f"Approve {show(value)}?", **INPUTS[input_type]))
        await context.wait_for_user("B")
        await context.wait_for_user("C")
        return "done"

    run = start(workflow)
    assert await run.finish() == "done"
    first, later = (f"Approve {show(v)}?" for v in (returned(), after_a_pause(start, returned())))
    # Without durable steps it is asked once more when it reads another way.
    assert run.asked == [*dict.fromkeys([first, later]), "B", "C"]
    assert set(got) == {to(later)}


@on_each
@pytest.mark.parametrize("name", ["datetime", "tuple", "model"])
async def test_what_is_in_a_value_that_a_step_returned(start, name, quick):
    async def workflow(context, _run):
        value = await context.step("load", lambda: {"item": [TYPED[name]()]})
        return await context.wait_for_user(f"Approve {value['item'][0]}?", "approval")

    if start is Hosted:
        workflow_ = workflow

        async def workflow(context, run):
            context.wait_for_user = lambda text, kind, ask=context.wait_for_user: ask(
                text, input_type=kind
            )
            return await workflow_(context, run)

    run = start(workflow)
    first, later = (f"Approve {v}?" for v in (TYPED[name](), after_a_pause(start, TYPED[name]())))
    assert await run.finish() == to(later)
    assert run.asked == [*dict.fromkeys([first, later])]


@on_each
async def test_two_values_that_print_the_same_until_a_pause_saves_them(start, quick):
    """An approval for one would be found by the other's text."""

    class Order(Model):
        amount: int = pydantic.Field(repr=False)

    used = []

    async def workflow(context, run):
        orders = [
            await context.step(f"load {amount}", lambda: Order(id=7, amount=amount))
            for amount in (10, 9000)
        ]
        # The first one isn't asked about any more when the run goes on.
        order = orders[min(run.passes, 2) - 1]
        text = f"Pay {order}?"
        used.append((text, await context.wait_for_user(text)))
        return "done"

    run = start(workflow)
    run.answers = lambda _question: f"answer {len(run.asked)}"
    assert await run.finish() == "done"
    assert len(run.asked) == 2 and [answer for _, answer in used] == ["answer 2"]


@dataclasses.dataclass
class Delete(Data):
    pass


class Target(pydantic.BaseModel):
    id: int
    where: str = pydantic.Field(exclude=True)


@on_each
@pytest.mark.parametrize("beside", [False, True])
@pytest.mark.parametrize(
    "approved, other",
    [
        (lambda: Data(7), lambda: Delete(7)),
        (lambda: [Data(7)], lambda: [Delete(7)]),
        (lambda: {"on": Target(id=7, where="test")}, lambda: {"on": Target(id=7, where="live")}),
        (lambda: Kind.LATE, lambda: "late"),
    ],
    ids=["class", "in a list", "left out", "enum"],
)
async def test_an_approval_isnt_for_another_value_that_a_pause_saves_the_same(
    start, approved, other, beside, quick
):
    """The person saw two texts, and the pause leaves one of them both."""
    ran = []

    async def one(context, number, value, ask=True):
        await context.step(f"wait {number}", lambda: asyncio.sleep(0.05 if number == 0 else 0))
        text = f"Approve {value}?"
        if ask and await context.wait_for_user(text, "approval") == to(text):
            ran.append(number)

    async def workflow(context, run):
        ask, context.wait_for_user = context.wait_for_user, None
        context.wait_for_user = lambda text, kind: ask(text, input_type=kind)
        values = [await context.step("a", approved), await context.step("b", other)]
        if beside:
            await asyncio.gather(*(one(context, n, value) for n, value in enumerate(values)))
        else:
            await one(context, 0, values[0], ask=run.passes == 1)
            await one(context, 1, values[1])
        return "done"

    run = start(workflow)
    texts = [f"Approve {value}?" for value in (approved(), other())]
    # Only the first is approved, in the words that the person saw.
    run.answers = lambda text: to(text) if text == texts[0] else "no"
    try:
        await run.finish()
    except ActivationError as error:
        assert error.code == ActivationErrorCode.NON_DETERMINISTIC_REPLAY
    assert 1 not in ran


DATA = [
    ('{"id":"a:b"}', '{"id":"a,b"}'),
    ("1,2", "1 2"),
    ("1.5", "1,5"),
    ("1.5", "15"),
    ("1 2", "12"),
    ("-5", "5"),
    ("A1", "a1"),
    ("[1, 2]", "[2, 1]"),
    ("(1, 2)", "[1, 2]"),
    ("id=7", "{'id': 7}"),
    ("a .", "a."),
    ("a", "'a'"),
]


@on_each
@pytest.mark.parametrize("input_type", INPUTS)
@pytest.mark.parametrize("one, other", DATA)
async def test_every_character_is_part_of_the_question(start, one, other, input_type, quick):
    used = []

    async def workflow(context, run):
        # The first one is skipped when the run goes on.
        text = f"Close {one if run.passes == 1 else other}?"
        used.append((text, await context.wait_for_user(text, **INPUTS[input_type])))
        return "done"

    run = start(workflow)
    assert await run.finish() == "done"
    assert run.asked == [f"Close {one}?", f"Close {other}?"]
    assert used == [(f"Close {other}?", to(f"Close {other}?"))]


@on_workers
@pytest.mark.parametrize("one, other", DATA)
async def test_every_character_is_part_of_a_confirmed_call(mode, one, other, quick):
    ran = []

    @tool(name="close", confirmation=True)
    async def close(ctx, item: str) -> str:
        """Close."""
        ran.append(item)
        return item

    async def workflow(context, run):
        return await close.invoke(context, item=one if run.passes == 1 else other)

    run = Worker(workflow, mode)
    run.answers = lambda _question: "approve"
    await run.finish()
    assert ran == [], "the person approved another call"


@on_workers
@pytest.mark.parametrize("one, other", DATA[:3])
async def test_confirmed_calls_that_differ_in_a_mark_in_branches(mode, one, other, quick):
    ran = []

    async def workflow(context, run):
        @tool(name="close", confirmation=True)
        async def close(ctx, item: str) -> str:
            """Close."""
            ran.append(item)
            return item

        async def branch(item):
            await asyncio.sleep(0 if (run.passes % 2 == 1) is (item == one) else 0.02)
            return await close.invoke(context, item=item)

        return await asyncio.gather(branch(one), branch(other))

    run = Worker(workflow, mode)
    run.answers = lambda question: "approve" if json.dumps(one) in question else "reject"
    try:
        await run.finish()
    except ActivationError as error:
        assert error.code is ActivationErrorCode.NON_DETERMINISTIC_REPLAY
    assert set(ran) <= {one}


@on_each
async def test_an_option_that_differs_in_a_mark_is_another_one(start, quick):
    used = []
    offered = [[{"id": "a", "label": "1,2"}], [{"id": "a", "label": "1 2"}]]
    run = start(chooses(offered, used))
    run.answers = lambda _question: "a"
    assert await run.finish() == "done"
    assert run.asked == ["Which?"] * 2


async def test_finding_what_steps_returned_is_quick():
    async def workflow(context, _run):
        for number in range(1000):
            context._workflow_entity._completed_steps[f"load {number}"] = {
                "orders": [Model(id=number), Model(id=number + 1)]
            }
        started = time.perf_counter()
        await context.wait_for_user(f"Approve {Model(id=3)}?")
        return time.perf_counter() - started

    questions = []

    async def timed_(context, run):
        started = time.perf_counter()
        try:
            return await workflow(context, run)
        finally:
            questions.append(time.perf_counter() - started)

    await Worker(timed_, "durable").attempt()
    assert questions[0] < 1


@pytest.mark.parametrize("mode", ["durable", "one write"])
async def test_a_loop_over_what_steps_returned_asks_about_each_once(mode):
    class Order(pydantic.BaseModel):
        id: int

    async def workflow(context, _run):
        answers = []
        for number in range(3):
            order = await context.step(f"load {number}", lambda: Order(id=number))
            answers.append(await context.wait_for_user(f"Approve {order}?", "approval"))
        return answers

    run = Worker(workflow, mode)
    texts = [f"Approve id={number}?" for number in range(3)]
    assert await run.finish() == [to(text) for text in texts]
    assert run.asked == texts


# Options


def choice(*names, **more):
    return [{"id": name, "label": name.upper(), **more} for name in names]


def chooses(offered, used, input_type="select", last=False):
    """Asks with the next of these lists of options each time the run goes on."""

    async def workflow(context, run):
        options = offered[min(run.passes, len(offered)) - 1]
        given = {"input_type": input_type, "options": options}
        used.append(await context.wait_for_user("Which?", **given))
        if last:
            await context.wait_for_user("Notes?")
        return "done"

    return workflow


@on_each
async def test_options_in_another_order_are_the_same_question(start, quick):
    used = []
    offered = [choice("a", "b", "c"), choice("c", "a", "b"), choice("b", "c", "a")]
    run = start(chooses(offered, used, last=True))
    run.answers = lambda question: "b" if question == "Which?" else "none"
    assert await run.finish() == "done"
    assert run.asked == ["Which?", "Notes?"] and set(used) == {"b"}


@on_each
async def test_options_in_another_order_in_branches(start):
    async def workflow(context, run):
        async def branch(late, *names):
            await asyncio.sleep(0.02 if (run.passes > 1) is late else 0)
            names = names[:: 1 if run.passes == 1 else -1]
            return await context.wait_for_user(
                "Which?", input_type="select", options=choice(*names)
            )

        return await asyncio.gather(branch(True, "a", "b"), branch(False, "c", "d"))

    run = start(workflow)
    given = iter(["a", "c"])
    run.answers = lambda _question: next(given)
    assert await run.finish() == ["a", "c"]


@on_each
@pytest.mark.parametrize(
    "input_type, answer",
    [("select", "b"), ("multiselect", '["b", "c"]'), ("approval", "b")],
)
async def test_an_answer_counts_while_its_option_is_offered(start, input_type, answer, quick):
    used = []
    run = start(chooses([choice("a", "b", "c"), choice("b", "c", "d")], used, input_type))
    run.answers = lambda _question: answer
    assert await run.finish() == "done"
    assert run.asked == ["Which?"] and used == [answer]


@on_each
@pytest.mark.parametrize(
    "later, input_type, answer",
    [
        (choice("a", "c"), "select", "b"),
        (choice("a", "b", price=2), "select", "b"),
        (choice("b"), "multiselect", '["a", "b"]'),
        (choice("b"), "select", "__custom__:b"),
        (choice("b"), "select", "__skipped__"),
        (choice("b"), "multiselect", "[]"),
    ],
    ids=["gone", "changed", "one of two gone", "custom", "skipped", "none chosen"],
)
async def test_another_option_is_another_question(start, later, input_type, answer, quick):
    used = []
    offered = [choice("a", "b", price=1), later, [*later, *choice("z")]]
    run = start(chooses(offered, used, input_type))
    run.answers = lambda _question: answer if len(run.asked) == 1 else "__custom__:mine"
    with pytest.raises(ActivationError, match="options"):
        await run.finish()
    assert run.asked == ["Which?"] * 2 and used == []


async def test_a_loop_asks_each_of_its_choices_though_the_last_one_is_offered_again():
    """The answer was used for the day before, and that day is skipped now."""
    used = []

    async def workflow(context, _run):
        for day in range(context.state.get("day", 0), 3):
            used.append(await context.wait_for_user("Which?", "select", choice("a", f"b{day}")))
            context.state.set("day", day + 1)
            await context.sleep(60, name=f"after {day}")
        return "done"

    run = sleeps(workflow)
    given = iter(["a", "b1", "b2"])
    run.answers = lambda _question: next(given)
    assert await run.finish() == "done"
    assert used == ["a", "b1", "b2"]


# A model's words beside other work


@on_workers
async def test_a_model_that_finds_other_words_beside_a_step(mode):
    got = []

    async def workflow(context, run):
        def says(number):
            return [("ask_user", {"question": f"City, in words {'abcdef'[number]}?"})]

        agent = words(run, says, got, [AskUserTool()])
        await asyncio.gather(
            agent.run("go", context=context),
            context.step("load", lambda: asyncio.sleep(0.01, "ready")),
        )
        return "done"

    run = Worker(workflow, mode)
    assert await run.finish() == "done"
    first = "City, in words b?"
    assert run.asked == [first]
    assert set(got) == {f'The user was asked "{first}" and answered "{to(first)}".'}


# A call that a person confirmed


@on_workers
async def test_a_confirmed_call_with_its_arguments_in_another_order_runs(mode):
    got, ran = [], []

    @tool(name="pay", confirmation=True)
    async def pay(ctx, order: dict, amount: int) -> str:
        """Pay."""
        ran.append((order, amount))
        return "paid"

    async def workflow(context, run):
        def says(number):
            order = {"id": 1, "to": "Ann"}
            if number == 1:
                return [("pay", {"order": order, "amount": 5})]
            return [("pay", {"amount": 5, "order": dict(reversed(order.items()))})]

        await words(run, says, got, [pay]).run("go", context=context)
        return "done"

    run = Worker(workflow, mode)
    run.answers = lambda _question: "approve"
    assert await run.finish() == "done"
    assert len(run.asked) == 1 and ran == [({"id": 1, "to": "Ann"}, 5)]


# Steps of one name that ask


def refunds(times, used, *, before=None, key=False, names=False, after=None, late=None):
    """A branch for each order: what comes before, and then a step that asks.

    ``late`` is how long the first one waits before that in the first two passes.
    """

    async def workflow(context, run):
        async def one(order, seconds):
            def step(name, body):
                keyed = {"key": str(order)} if key else {}
                return context.step(f"{name} {order}" if names else name, body, **keyed)

            if before is not None:
                await before(context, run, order)
            if seconds is not None:
                seconds = seconds[min(run.passes, len(seconds)) - 1]
                await step("load", lambda: asyncio.sleep(seconds, order))
            if late and order == 1 and run.passes < 3:
                await asyncio.sleep(late)
            question = f"Refund {order}?"
            answer = await step("approve", lambda: context.wait_for_user(question))
            used.append((question, answer))
            if after is not None:
                await after(context, run, order)
            return answer

        await asyncio.gather(*(one(*item) for item in enumerate(times, 1)))
        return "done"

    return workflow


async def ends_or_stops(run) -> str:
    """Runs to the end, or to the error about steps of one name."""
    try:
        return await run.finish()
    except ActivationError as stopped:
        assert stopped.code is ActivationErrorCode.NON_DETERMINISTIC_REPLAY
        assert "a key" in str(stopped) and "different names" in str(stopped)
        assert "Refund" not in str(stopped)
        return "stopped"


SLOW, FAST = [0.06, 0.03], [0.005]


@on_each
async def test_the_result_of_a_step_that_asked_is_for_no_other_branch(start):
    used = []
    run = start(refunds([SLOW, FAST], used))
    end = await ends_or_stops(run)
    assert all(answer == to(question) for question, answer in used)
    if start in (WORKERS["not durable"], WORKERS["serverless"]):
        assert end == "stopped"


@on_each
async def test_the_result_of_a_step_when_no_other_of_its_name_asked_yet(start):
    used = []

    async def more(context, _run, order):
        await asyncio.sleep(0.03)
        await context.wait_for_user(f"More {order}?")

    run = start(refunds([[0.01], [0.001]], used, after=more, late=0.5))
    assert await ends_or_stops(run) == "stopped"
    assert all(answer == to(question) for question, answer in used)
    assert run.asked[0] == "Refund 2?" and "Refund 1?" not in run.asked


async def _steps_together(context, _run, order):
    seconds = {1: 0.03, 2: 0.001}[order]
    await asyncio.gather(
        *(context.step(name, lambda: asyncio.sleep(seconds, 1)) for name in ("read", "look"))
    )


async def _another_step(context, _run, order):
    await context.step(f"read {order}", lambda: asyncio.sleep({1: 0.03, 2: 0.001}[order], 1))


async def _an_answer(context, run, order):
    await asyncio.sleep(0.03 if order == 1 and run.passes < 3 else 0)
    await context.wait_for_user(f"City {order}?")


async def _a_nap(context, _run, order):
    if order == 1:
        await context.sleep(0.03, name="nap")


async def _a_tool(context, _run, order):
    @tool(name="look up")
    async def look_up(ctx, order: int) -> int:
        """Look it up."""
        await asyncio.sleep({1: 0.03, 2: 0.001}[order])
        return order

    await look_up.invoke(context, order=order)


async def _an_agent(context, _run, order):
    class Slow(Turns):
        async def generate(self, request):
            await asyncio.sleep({1: 0.03, 2: 0.001}[order])
            return await super().generate(request)

    agent = Agent(name=f"desk {order}", model=Slow(), instructions="Ask.", tools=[AskUserTool()])
    await agent.run("go", context=context)


@on_workers
@pytest.mark.parametrize(
    "before", [_steps_together, _another_step, _an_answer, _a_nap, _a_tool, _an_agent]
)
async def test_every_call_of_a_branch_tells_its_steps_apart(mode, before, kept_results):  # noqa: F811
    used = []
    if before is _a_nap and mode != "not durable":
        pytest.skip("a durable pause ends the pass")

    async def workflow(context, run):
        result = await refunds([None, None], used, before=before)(context, run)
        await context.wait_for_user("Last?")
        return result

    await ends_or_stops(Worker(workflow, mode))
    assert all(answer == to(question) for question, answer in used)
    assert len({question for question, _ in used}) >= 1


@pytest.mark.parametrize("mode", ["durable", "one write"])
async def test_the_result_of_a_step_that_ended_before_the_worker_was_lost(mode):
    used = []

    async def lose(_context, run, _order):
        if run.passes == 2:
            raise Lost

    run = Worker(refunds([[0.01], [0.001]], used, after=lose, late=0.5), mode)
    await run.attempt()
    run.answer(to(run.asked[-1]))
    with pytest.raises(Lost):
        await run.attempt()
    run.metadata["lease_attempt"] = "1"
    await ends_or_stops(run)
    assert all(answer == to(question) for question, answer in used)


async def _ask_in_any_words(context, run, order):
    got = []
    said = [("ask_user", {"question": f"City {order}, in words {'abcdefgh'[run.passes]}?"})]
    agent = words(run, lambda _pass: said, got, [AskUserTool()])
    agent.name = f"desk {order}"
    await agent.run("go", context=context)


async def _ask_with_options(context, run, order):
    names = ["a", "b", f"c{order}"]
    options = choice(*names[:: (-1) ** run.passes])
    await context.wait_for_user("Which?", input_type="select", options=options)


async def _load_side_by_side(context, run, order):
    first = run.passes % 2 == 1
    await asyncio.gather(
        context.step("read", lambda: asyncio.sleep(0.005 if first else 0, 1)),
        context.step("look", lambda: asyncio.sleep(0 if first else 0.005, 2)),
    )


async def _load_beside(context, _run, _order):
    """Something that goes on while the order is approved."""
    asyncio.ensure_future(context.step("note", lambda: asyncio.sleep(0.02)))
    await context.step("look", lambda: asyncio.sleep(0.001))


@on_each
@pytest.mark.parametrize(
    "how",
    [
        {"times": [None, None, None]},
        {"times": [FAST, SLOW]},
        {"times": [FAST, SLOW], "before": _load_side_by_side},
        {"times": [None, SLOW], "before": _load_side_by_side},
        {"times": [FAST, SLOW], "before": _ask_with_options},
        {"times": [None, SLOW], "before": _load_beside},
        {"times": [SLOW, FAST], "names": True},
        {"times": [SLOW, FAST], "key": True},
    ],
    ids=[
        "only steps",
        "in order",
        "inner branches",
        "only inner branches",
        "options",
        "beside",
        "names",
        "keys",
    ],
)
async def test_steps_of_one_name_that_come_in_order_keep_their_results(start, how):
    if how.get("key") and start is Hosted:
        pytest.skip("a serverless step has no key")
    used = []
    run = start(refunds(how["times"], used, **{k: v for k, v in how.items() if k != "times"}))
    run.answers = lambda question: "a" if question == "Which?" else to(question)
    assert await run.finish() == "done"
    assert all(answer == to(question) for question, answer in used)


@pytest.mark.parametrize("lost", [False, True], ids=["", "worker lost"])
@pytest.mark.parametrize("alone", [False, True], ids=["", "in a task of its own"])
@on_workers
async def test_a_step_that_asked_after_one_that_is_skipped_now(mode, alone, lost):
    """Nothing ran beside it, so its result is its own whatever came before."""

    async def one_after_another(context, run):
        if not context.state.get("notified"):
            await context.step("notify", lambda: "sent")
            context.state.set("notified", True)
        answers = [await context.step("approve", lambda: context.wait_for_user("Refund?"))]
        if lost and run.passes == 2:
            raise Lost
        answers.append(await context.wait_for_user("B"))
        if mode != "not durable":
            await context.sleep(60, name="nap")
        return [*answers, await context.wait_for_user("C")]

    async def workflow(context, run):
        running = one_after_another(context, run)
        return await (asyncio.create_task(running) if alone else running)

    run = Worker(workflow, mode) if mode == "not durable" else sleeps(workflow, mode)
    for _ in range(8):
        try:
            result = await run.attempt()
        except Lost:
            run.metadata["lease_attempt"] = "1"
            continue
        if result is not None:
            break
        if not run.sleeping:
            run.answer(to(run.asked[-1]))
    assert result == [to("Refund?"), to("B"), to("C")]
    # A durable step without a key is numbered with the one that is skipped now, so
    # it runs again under its new number.
    assert list(dict.fromkeys(run.asked)) == ["Refund?", "B", "C"]


@pytest.mark.parametrize("steps", [["approve"] * 3, ["approve", "approve 2", "approve 3"]])
@on_each
async def test_a_plain_gather_of_steps_that_ask(start, steps):
    async def workflow(context, _run):
        asks = [lambda text=f"Refund {n}?": context.wait_for_user(text) for n in range(3)]
        return await asyncio.gather(*map(context.step, steps, asks))

    run = start(workflow)
    texts = [f"Refund {number}?" for number in range(3)]
    assert await run.finish() == [to(text) for text in texts]
    assert sorted(run.asked) == texts


@pytest.mark.skipif(sys.version_info < (3, 12), reason="a task can't tell its run there")
@on_each
async def test_a_step_that_asked_beside_a_branch_that_had_called_nothing(start):
    """Each branch has a step of its own before the one that asks."""
    got = {}

    async def workflow(context, run):
        async def one(tag, seconds):
            await asyncio.sleep(seconds)
            await context.step(f"load {tag}", lambda: tag)
            text = f"Pay {tag}?"
            got.setdefault(text, []).append(
                await context.step("approve", lambda: context.wait_for_user(text))
            )

        # Requests that aren't steps, so they take their time again.
        await asyncio.gather(one("A", 0.4 if run.passes > 2 else 0.01), one("B", 0.2))
        return "done"

    await ends_or_stops(start(workflow))
    assert all(answer == to(text) for text, answers in got.items() for answer in answers)


async def test_a_step_can_be_mocked():
    """A mock with the class's interface gives something that can be awaited."""
    context = create_autospec(WorkflowContext, instance=True)
    context.step.return_value = 1
    assert await context.step("load", lambda: 1) == 1


# Without durable steps, one that is running when the run pauses runs again, as before.
@pytest.mark.parametrize("mode", ["durable", "one write"])
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
async def test_an_approved_call_beside_a_question_runs_once(mode, order):
    ran = []

    async def workflow(context, _run):
        async def pay():
            if await context.wait_for_user("Pay?") == to("Pay?"):
                await context.step("pay", charge)

        async def charge():
            ran.append("pay")
            await asyncio.sleep(0.03)

        branches = [pay(), context.wait_for_user("B?")]
        await asyncio.gather(*(branches[n] for n in order))
        return "done"

    assert await Worker(workflow, mode).finish() == "done"
    await asyncio.sleep(0.05)
    assert ran == ["pay"]


@on_workers
async def test_a_step_after_an_agent_that_found_other_words(mode, kept_results):  # noqa: F811
    used = []
    run = Worker(refunds([FAST, SLOW], used, before=_ask_in_any_words), mode)
    assert await ends_or_stops(run) == "done"
    assert all(answer == to(question) for question, answer in used)
    assert sum("City" in text for text in run.asked) == 2


@on_each
async def test_a_step_in_branches_after_a_question_with_a_time(start):
    used = []
    inner = refunds([FAST, SLOW], used)

    async def workflow(context, run):
        await context.wait_for_user(timed(run))
        return await inner(context, run)

    run = start(workflow)
    assert await run.finish() == "done"
    assert all(answer == to(question) for question, answer in used)


@on_workers
async def test_a_step_that_0_21_0_finished_goes_on_by_its_number(mode):
    """Nothing saved says which branch it was of."""

    async def workflow(context, run):
        async def one(order):
            await context.step("load", lambda: asyncio.sleep(0.01 * order, order))
            return await context.step("approve", lambda: context.wait_for_user(f"Refund {order}?"))

        first = await asyncio.gather(one(1), one(2))
        return [*first, await context.wait_for_user("B")]

    run = Worker(workflow, mode)
    while len(run.asked) < 3:
        as_0_21_0_saves_it(run)
        await run.attempt()
        run.answer(to(run.asked[-1]))
    as_0_21_0_saves_it(run)
    result = await run.finish()
    assert sorted(result) == sorted(map(to, set(run.asked)))


# What a pause saved by another version holds.


def as_0_21_0_saves_it(run: Worker) -> None:
    """Take out of the pause what 0.21.0 doesn't save."""
    events = json.loads(run.pause.get("step_events", "[]"))
    for event in events:
        for name in (
            "timeless",
            "matched",
            "in_branch",
            "unordered",
            "words",
            "printed",
            "options",
            "before",
            "read",
            "beside",
        ):
            event.pop(name, None)
    run.pause["step_events"] = json.dumps(events)


@on_workers
async def test_branches_of_a_run_that_0_21_0_paused(mode):
    orders = ["A", "BA", "CBA"]
    run = Worker(lambda context, run: in_this_order(context, orders, run), mode)
    await run.attempt()
    as_0_21_0_saves_it(run)
    run.answer(to("A"))
    assert own(await run.finish())
    assert sorted(run.asked) == ["A", "B", "C"]


@on_workers
async def test_0_21_0_saved_the_first_text_of_a_place_with_a_later_question(mode):
    """What the pause asked counts, not the hash beside it."""
    orders = ["A", "BA"]
    run = Worker(lambda context, run: in_this_order(context, orders, run), mode)
    await run.attempt()
    as_0_21_0_saves_it(run)
    events = json.loads(run.pause["step_events"])
    for event in events:
        if event["step_name"] == f"{NAME}{run.pause['pause_index']}":
            event["asked"] = hashlib.sha256(json.dumps(["B", "text", None]).encode()).hexdigest()
    run.pause["step_events"] = json.dumps(events)
    run.answer(to("A"))
    assert own(await run.finish())
    assert sorted(run.asked) == ["A", "B"]


@on_workers
async def test_a_text_with_a_time_in_a_run_that_0_21_0_paused(mode):
    async def workflow(context, run):
        return [await context.wait_for_user(timed(run)), await context.wait_for_user("B")]

    run = Worker(workflow, mode)
    await run.attempt()
    as_0_21_0_saves_it(run)
    run.answer(to("first"))
    assert await run.finish() == [to("Pay by 12:02?"), to("B")]


@on_workers
async def test_a_run_that_0_20_1_paused_goes_on_by_its_places(mode):
    async def workflow(context, run):
        return [await context.wait_for_user(timed(run)), await context.wait_for_user("B")]

    run = Worker(workflow, mode)
    await run.attempt()
    await unnamed(run)
    run.answer(to("first"))
    await run.attempt()
    assert run.asked[1:] == ["B"]


async def test_a_serverless_run_paused_before_goes_on_by_its_places():
    async def workflow(context, run):
        return [await context.wait_for_user(timed(run)), await context.wait_for_user("B")]

    run = Hosted(workflow)
    await run.attempt()
    run.checkpoint = {k: v for k, v in run.checkpoint.items() if "place@" not in k}
    await run.attempt()
    assert run.asked[1:] == ["B"]


@on_workers
async def test_the_pause_saves_no_text_and_no_answer_with_the_question(mode):
    run = Worker(lambda context, run: context.wait_for_user(timed(run)), mode)
    await run.attempt()
    [event] = [e for e in json.loads(run.pause["step_events"]) if NAME in e["step_name"]]
    assert "Pay" not in json.dumps(event)


# A worker that is lost


@on_workers
@pytest.mark.parametrize("call", range(1, 12))
async def test_a_worker_lost_at_any_call_mixes_up_no_answers(mode, call):
    """The attempt is sent again with what the last pause saved."""
    calls = 0

    async def workflow(context, run):
        def lose(name, wrapped):
            async def counted(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == call:
                    raise Lost(name)
                return await wrapped(*args, **kwargs)

            return counted

        context.step = lose("step", context.step)
        context.wait_for_user = lose("ask", context.wait_for_user)
        return await after_steps(context, {"A": 0.03, "B": 0.005, "C": 0.015})

    run = Worker(workflow, mode)
    for _ in range(14):
        try:
            result = await run.attempt()
        except Lost:
            run.metadata["lease_attempt"] = "1"
            continue
        if result is not None:
            break
        run.answer(to(run.asked[-1]))
    assert own(result)
    assert sorted(run.asked) == ["A", "B", "C"]
