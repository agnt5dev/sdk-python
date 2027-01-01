"""Which answer belongs to which question, also when a finished step asked one.

``Run`` plays the runtime and the worker: every attempt starts from what the
last pause saved, and a finished step is replayed without running its body.
"""

from __future__ import annotations

import asyncio
import base64
import json
from types import SimpleNamespace

import pytest

from agnt5 import Agent, tool
from agnt5._serialization import deserialize, serialize
from agnt5.activation import ActivationClient
from agnt5.context import set_current_context
from agnt5.exceptions import (
    ActivationError,
    ActivationErrorCode,
    DurableSleepSuspension,
    WaitingForUserInputException,
)
from agnt5.function import function
from agnt5.lm import GenerateResponse, LanguageModel
from agnt5.serverless import WorkerlessContext, WorkerlessWaitingForUserInput
from agnt5.tool import AskUserTool
from agnt5.worker._executors import _recorded_steps, _workflow_dispatch_metadata
from agnt5.workflow import WorkflowContext, WorkflowEntity

from .test_step import CheckpointProbe
from .test_step_numbers import Journal

ANSWERS = {"A": "one", "B": "two", "C": "three", "D": "four"}
NAME = "__agnt5__/question@"

pytestmark = pytest.mark.asyncio


class Run:
    def __init__(self, workflow, *, durable=True, **metadata):
        self.workflow, self.durable, self.metadata = workflow, durable, metadata
        self.journal = Journal()
        self.pause: dict[str, str] = {}
        self.asked: list[str] = []
        self.numbers: list[int] = []
        self.slept = 0
        self.sleeping = False

    def context(self) -> WorkflowContext:
        metadata = {
            "project_id": "project-1",
            "worker_session_id": "worker-session",
            "lease_id": "lease-1",
            "lease_attempt": "0",
            "activation_artifact_sha256": "YWFhYWFhYWFhYWFhYWFhYWFhYWFhYWFhYWFhYWFhYWE=",
            "activation_definition_version": "v1",
            "component_name": "workflow",
            "dispatch_mode": "pull",
            **({"durable_activation_v1": "true"} if self.durable else {}),
            **self.pause,
            **self.metadata,
        }
        metadata = _workflow_dispatch_metadata(
            SimpleNamespace(invocation_id="run-1", metadata=metadata)
        )
        entity = WorkflowEntity(run_id="run-1", component_name="workflow")
        entity._completed_steps, entity._step_events = _recorded_steps(metadata)
        if "user_response" in metadata:
            entity._pause_index = int(metadata["pause_index"])
            entity.inject_user_response(metadata["user_response"])
            entity._resumed_pause_index = entity._pause_index
            entity._pause_index = 0
        probe = CheckpointProbe()
        probe.queue_event = lambda **event: None
        context = WorkflowContext(
            workflow_entity=entity,
            run_id="run-1",
            worker=probe,
            activation_client=ActivationClient(self.journal) if self.durable else None,
            trace_metadata=metadata,
        )
        context._memo = None
        return context

    async def attempt(self):
        """Run until the workflow ends or asks, and return its result or None."""
        self.last = context = self.context()
        token = set_current_context(context)
        try:
            return await self.workflow(context)
        except WaitingForUserInputException as pause:
            # Through JSON, as the runtime keeps it, on top of what the run had.
            self.pause.pop("user_response", None)
            self.pause.update(json.loads(json.dumps(pause.checkpoint_metadata)))
            self.sleeping = False
            self.asked.append(pause.question)
            self.numbers.append(pause.pause_index)
            return None
        except DurableSleepSuspension as sleep:
            # The timer's dispatch still has what the last question saved.
            self.pause.pop("user_response", None)
            self.pause.update(
                continuation_b64=base64.urlsafe_b64encode(sleep.continuation).decode(),
                timer_key=sleep.timer_key,
                activation_id=sleep.activation_id,
                workerless_resume_reason="timer",
            )
            self.sleeping = True
            self.slept += 1
            return None
        finally:
            from agnt5.context import _current_context

            _current_context.reset(token)

    def answer(self, text: str) -> None:
        self.pause["user_response"] = text

    async def finish(self):
        """Answer every question by its name until the workflow ends."""
        for _ in range(10):
            result = await self.attempt()
            if result is not None:
                return result
            if not self.sleeping:
                self.answer(ANSWERS[self.asked[-1]])
        raise AssertionError(f"still asking: {self.asked}")

    def saved_by_an_earlier_version(self, *answers: str) -> None:
        """A pause as 0.20.1 saves it: answers by number, no names."""
        events = [
            {
                "step_name": f"user_response:run-1:{index}",
                "handler_name": "user_response",
                "result": answer,
            }
            for index, answer in enumerate(answers[:-1])
        ]
        self.pause = {
            "pause_index": str(len(answers) - 1),
            "user_response": answers[-1],
            "question": "?",
            "input_type": "text",
            "step_correlation_id": "step-1",
            "step_name": f"wait_for_user_{len(answers) - 1}",
            "workflow_correlation_id": "wf",
            "step_events": json.dumps(events),
        }


def ask(context, name, **kwargs):
    async def body():
        return await context.wait_for_user(name, **kwargs)

    return body


async def in_a_step_then_outside(context):
    a = await context.step("sa", ask(context, "A"))
    return {"A": a, "B": await context.wait_for_user("B")}


async def in_two_steps(context):
    a = await context.step("sa", ask(context, "A"))
    return {"A": a, "B": await context.step("sb", ask(context, "B"))}


async def two_in_a_step_then_outside(context):
    async def both():
        return [await context.wait_for_user("A"), await context.wait_for_user("B")]

    a, b = await context.step("sab", both)
    return {"A": a, "B": b, "C": await context.wait_for_user("C")}


async def in_a_step_inside_a_step(context):
    async def outer():
        a = await context.step("inner", ask(context, "A"))
        return [a, await context.wait_for_user("B")]

    a, b = await context.step("outer", outer)
    return {"A": a, "B": b, "C": await context.wait_for_user("C")}


async def outside_around_a_step(context):
    a = await context.wait_for_user("A")
    b = await context.step("sb", ask(context, "B"))
    return {"A": a, "B": b, "C": await context.wait_for_user("C")}


async def in_a_step_called_in_a_loop(context):
    asked = [await context.step("ask", ask(context, name)) for name in "ABC"]
    return dict(zip("ABC", asked))


async def in_a_tool(context):
    @tool(name="asks_inside", auto_schema=True)
    async def asks_inside(ctx) -> str:
        """Ask."""
        return await context.wait_for_user("A")

    a = await asks_inside.invoke(context)
    return {"A": a, "B": await context.wait_for_user("B")}


ORDERS = [
    in_a_step_then_outside,
    in_two_steps,
    two_in_a_step_then_outside,
    in_a_step_inside_a_step,
    outside_around_a_step,
    in_a_step_called_in_a_loop,
]


@pytest.mark.parametrize("durable", [True, False])
@pytest.mark.parametrize("workflow", ORDERS)
async def test_every_question_gets_its_own_answer(workflow, durable):
    run = Run(workflow, durable=durable)
    result = await run.finish()
    assert result == {name: ANSWERS[name] for name in result}
    assert run.asked == sorted(result)
    assert run.numbers == list(range(len(result)))


async def test_a_question_inside_a_durable_tool_doesnt_shift_the_next_one():
    run = Run(in_a_tool)
    assert await run.finish() == {"A": "one", "B": "two"}


async def test_a_question_inside_a_remembered_tool_doesnt_shift_the_next_one():
    class Memo:
        results: dict = {}

        def tool_call_key(self, name, _arguments):
            return f"tool.{name}.0", "hash"

        async def get_cached_tool_result(self, key, _hash):
            return key in self.results, self.results.get(key)

        async def cache_tool_result(self, key, _hash, result):
            self.results[key] = result

    class Remembers(Run):
        memo = Memo()

        def context(self):
            context = super().context()
            context._memo = self.memo
            return context

    run = Remembers(in_a_tool, durable=False)
    assert await run.finish() == {"A": "one", "B": "two"}


class CallsInTurn(LanguageModel):
    """Calls these tools, one a turn, then ends the turn."""

    def __init__(self, *calls):
        self.calls = calls

    async def generate(self, request):
        # A resumed run can find its earlier attempts in the conversation, so
        # only the results after the latest input count.
        texts = [str(message.content) for message in request.messages]
        latest = len(texts) - texts[::-1].index("go")
        done = sum("answered" in text for text in texts[latest:])
        if done == len(self.calls):
            return GenerateResponse(text="done")
        name, arguments = self.calls[done]
        call = {"id": f"call-{done}", "name": name, "arguments": json.dumps(arguments)}
        return GenerateResponse(text="", tool_calls=[call])

    async def stream(self, request):
        raise NotImplementedError


class AsksInAgent:
    """An agent whose tools ask, and then the workflow does.

    A finished tool with ``durable=False`` doesn't run again: the agent keeps
    its result, and a resumed run uses that.
    """

    def __init__(self, *calls):
        self.calls = calls
        self.read: list[tuple[str, str]] = []
        self.finished: list[str] = []

    async def __call__(self, context):
        async def ask(question):
            answer = await context.wait_for_user(question)
            self.read.append((question, answer))
            return answer

        @tool(durable=False)
        async def ask_one(ctx, question: str) -> str:
            """Ask one question."""
            await ask(question)
            self.finished.append(question)
            return f"answered {question}"

        @tool(durable=False)
        async def ask_two(ctx, first: str, second: str) -> str:
            """Ask two questions."""
            await ask(first)
            await ask(second)
            self.finished.append(first + second)
            return f"answered {first} and {second}"

        class Built(AskUserTool):
            async def _handler(self, ctx, question: str) -> str:
                answer = await super()._handler(ctx, question)
                asked.read.append((question, answer))
                return f"answered {question}"

        asked = self
        model = CallsInTurn(*self.calls)
        await Agent(
            name="desk", model=model, instructions="Ask.", tools=[ask_one, ask_two, Built()]
        ).run("go", context=context)
        await ask("C")
        return "done"


@pytest.fixture
def kept_results(monkeypatch):
    """What the runtime keeps of an agent's tool calls, from one attempt to the next."""
    kept: dict[str, bytes] = {}

    class Checkpoints:
        async def connect(self):
            pass

        async def get_memoized_step(self, _project, _run, key):
            return kept.get(key)

        async def step_completed(self, *, step_key, output_payload, **_):
            kept[step_key] = output_payload

    monkeypatch.setattr("agnt5.checkpoint.CheckpointClient", Checkpoints)
    monkeypatch.setattr("agnt5.memoization._BACKEND_DISABLED", False)
    return kept


ONE_A, ONE_B = ("ask_one", {"question": "A"}), ("ask_one", {"question": "B"})


@pytest.mark.parametrize("durable", [True, False])
@pytest.mark.parametrize(
    "calls, finished",
    [
        ([("ask_two", {"first": "A", "second": "B"})], ["AB"]),
        ([ONE_A, ONE_B], ["A", "B"]),
        ([ONE_A, ("ask_user", {"question": "B"})], ["A"]),
        ([("ask_user", {"question": "A"}), ONE_B], ["B"]),
    ],
    ids=["two in one call", "two calls", "then ask_user", "after ask_user"],
)
async def test_questions_of_an_agents_own_tools_keep_their_answers(
    calls, finished, durable, kept_results
):
    workflow = AsksInAgent(*calls)
    run = Run(workflow, durable=durable)

    assert await run.finish() == "done"

    assert run.asked == ["A", "B", "C"]
    assert [pair for pair in workflow.read if pair[1] != ANSWERS[pair[0]]] == []
    assert workflow.read[-1] == ("C", "three")
    # Each finished once: a resumed run used its result, which is the case
    # where its question could go uncounted.
    assert workflow.finished == finished
    assert any(".tool.ask_" in key for key in kept_results)


@pytest.mark.parametrize("durable", [True, False])
async def test_the_pause_saves_which_question_each_number_is_of(durable):
    run = Run(in_a_step_then_outside, durable=durable)
    await run.finish()
    events = {e["step_name"]: e["result"] for e in json.loads(run.pause["step_events"])}
    assert events[f"{NAME}1"] == "0"
    step, _, number = events[f"{NAME}0"].partition(":")
    assert number == "0"
    # The whole hash, so nobody can make two steps with the same name.
    assert len(step) == 64 and int(step, 16)


async def test_a_steps_name_cant_be_made_to_look_like_another_step():
    seen = []

    async def nested(context):
        async def outer():
            return await context.step("b", ask(context, "A"))

        return await context.step("a", outer)

    async def flat(context):
        return await context.step("a/b", ask(context, "A"))

    async def joined(context):
        return await context.step("a4:step1:b", ask(context, "A"))

    for workflow in (nested, flat, joined):
        run = Run(workflow, durable=False)
        await run.attempt()
        seen += [
            e["result"] for e in json.loads(run.pause["step_events"]) if NAME in e["step_name"]
        ]
    assert len(seen) == 3 == len(set(seen))


@pytest.mark.parametrize("times", [1, 2])
async def test_a_function_that_is_tried_again_asks_once(times):
    tries = []

    @function(
        name=f"questions_retried_{times}", retries={"max_attempts": 3, "initial_interval_ms": 0}
    )
    async def retried(ctx):
        answer = await ctx.parent.wait_for_user("A")
        tries.append(answer)
        if len(tries) <= times:
            raise ValueError("again")
        return answer

    async def workflow(context):
        async def handler(ctx):
            ctx.parent = context
            return await original(ctx)

        from agnt5.function import FunctionRegistry

        config = FunctionRegistry.get(f"questions_retried_{times}")
        original, config.handler = config.handler, handler
        try:
            a = await context.step(retried)
        finally:
            config.handler = original
        return {"A": a, "B": await context.wait_for_user("B")}

    run = Run(workflow, durable=False)
    assert await run.finish() == {"A": "one", "B": "two"}
    assert run.asked == ["A", "B"]


@pytest.mark.parametrize("first_try", ["asks again", "asks nothing", "runs no more"])
@pytest.mark.parametrize("durable", [True, False])
async def test_a_try_that_asks_something_else_gets_an_answer_of_its_own(durable, first_try):
    """A person who approved the first plan didn't approve the next one."""
    name = f"questions_replanned_{durable}_{first_try}"
    current = {"tries": 0, "asked": False}

    @function(name=name, retries={"max_attempts": 9, "initial_interval_ms": 0})
    async def replanned(ctx):
        context = current["context"]
        if not current["tries"]:
            if first_try != "asks nothing" or not current["asked"]:
                current["asked"] = True
                await context.wait_for_user("A", "approval")
            current["tries"] += 1
            raise ValueError("this plan failed")
        return [await context.wait_for_user(question, "approval") for question in "BC"]

    async def workflow(context):
        current["context"] = context
        if first_try != "runs no more":
            current["tries"] = 0
        b, c = await context.step(replanned)
        return {"B": b, "C": c, "D": await context.wait_for_user("D")}

    run = Run(workflow, durable=durable)
    assert await run.finish() == {"B": "two", "C": "three", "D": "four"}
    assert run.asked == ["A", "B", "C", "D"]


async def test_functions_and_keys_cant_be_joined_into_one_name():
    async def body(ctx):
        return await current["context"].wait_for_user(current["question"])

    current = {}
    first = function(name="questions_a@b")(body)
    second = function(name="questions_a")(body)

    async def workflow(context):
        current.update(context=context, question="A")
        a = await context.step(first, key="c")
        current["question"] = "B"
        return {"A": a, "B": await context.step(second, key="b@c")}

    run = Run(workflow, durable=False)
    assert await run.finish() == {"A": "one", "B": "two"}


async def test_an_approval_after_a_step_that_asked_still_holds():
    ran = []

    @tool(name="refund_once", confirmation=True, auto_schema=True)
    async def refund_once(ctx) -> str:
        """Refund."""
        ran.append("refund")
        return "refunded"

    async def workflow(context):
        await context.step("sa", ask(context, "A"))
        return await refund_once.invoke(context)

    run = Run(workflow, durable=False)
    await run.attempt()
    run.answer("one")
    await run.attempt()
    assert run.asked[-1].startswith("Allow `refund_once`")
    run.answer("approve")
    assert await run.attempt() == "refunded"
    assert ran == ["refund"]


# Runs that began on an earlier version.


async def unnamed(run: Run) -> Run:
    """Take the names out of the pause, which is what 0.20.1 saved."""
    events = [
        e for e in json.loads(run.pause.get("step_events", "[]")) if NAME not in e["step_name"]
    ]
    run.pause["step_events"] = json.dumps(events)
    return run


async def until(run: Run, question: str) -> Run:
    """Run to this question on the new version, then make the pause an old one.

    The numbers are the same in both when nothing was skipped before.
    """
    while True:
        assert await run.attempt() is None
        if run.asked[-1] == question:
            return await unnamed(run)
        run.answer(ANSWERS[run.asked[-1]])


async def stops(run: Run) -> None:
    with pytest.raises(ActivationError) as caught:
        await run.attempt()
    assert caught.value.code is ActivationErrorCode.NON_DETERMINISTIC_REPLAY
    for part in ("earlier version", "which question", "Start this run again"):
        assert part in str(caught.value)


async def three_outside_with_steps(context):
    await context.step("first", lambda: 1)
    a = await context.wait_for_user("A")
    await context.step("second", lambda: 2)
    b = await context.wait_for_user("B")
    await context.step("third", lambda: 3)
    return {"A": a, "B": b, "C": await context.wait_for_user("C")}


@pytest.mark.parametrize("durable", [True, False])
@pytest.mark.parametrize("redelivered", ["0", "1"])
@pytest.mark.parametrize("question", ["A", "B", "C"])
async def test_an_old_run_that_asks_outside_steps_goes_on(durable, redelivered, question):
    run = await until(Run(three_outside_with_steps, durable=durable), question)
    run.metadata["lease_attempt"] = redelivered
    run.answer(ANSWERS[question])
    assert await run.finish() == {"A": "one", "B": "two", "C": "three"}
    assert run.asked == ["A", "B", "C"]


@pytest.mark.parametrize("durable", [True, False])
@pytest.mark.parametrize(
    "workflow, question",
    [(in_a_step_then_outside, "A"), (two_in_a_step_then_outside, "B"), (in_two_steps, "A")],
)
async def test_an_old_question_inside_a_step_keeps_its_answer(workflow, question, durable):
    run = await until(Run(workflow, durable=durable), question)
    run.answer(ANSWERS[question])
    result = await run.finish()
    assert result == {name: ANSWERS[name] for name in result}
    assert run.asked == sorted(result)


@pytest.mark.parametrize("durable", [True, False])
@pytest.mark.parametrize("by_reference", ["true", "false"])
@pytest.mark.parametrize(
    "workflow, question",
    [(in_a_step_then_outside, "B"), (two_in_a_step_then_outside, "C"), (in_two_steps, "B")],
)
async def test_an_old_run_stops_after_a_finished_step_that_asked(
    workflow, question, durable, by_reference
):
    run = Run(workflow, durable=durable, resume_state_by_reference_v1=by_reference)
    await until(run, question)
    run.answer(ANSWERS[question])
    await stops(run)


async def test_a_workflow_that_catches_the_stop_cant_go_on():
    async def workflow(context):
        await context.step("sa", ask(context, "A"))
        try:
            await context.wait_for_user("B")
        except ActivationError:
            pass
        return await context.step("pay", lambda: paid.append(1))

    paid: list[int] = []
    run = await until(Run(workflow), "B")
    run.answer("two")
    await stops(run)
    assert paid == []


async def test_an_old_run_stops_when_the_step_finished_in_a_lost_attempt():
    # The worker died after the step that asked finished, before the next pause.
    async def workflow(context):
        a = await context.step("sa", ask(context, "A"))
        if lost.pop(0) if lost else False:
            raise ConnectionError("the worker died here")
        return {"A": a, "B": await context.wait_for_user("B")}

    lost = [True]
    run = await until(Run(workflow), "A")
    run.answer("one")
    with pytest.raises(ConnectionError):
        await run.attempt()
    run.metadata["lease_attempt"] = "1"
    await stops(run)


async def test_a_new_run_goes_on_after_a_lost_attempt():
    async def workflow(context):
        a = await context.step("sa", ask(context, "A"))
        if lost.pop(0) if lost else False:
            raise ConnectionError("the worker died here")
        return {"A": a, "B": await context.wait_for_user("B")}

    lost = [True]
    run = Run(workflow)
    await run.attempt()
    run.answer("one")
    with pytest.raises(ConnectionError):
        await run.attempt()
    run.metadata["lease_attempt"] = "1"
    assert await run.finish() == {"A": "one", "B": "two"}


async def test_a_steps_first_attempt_doesnt_prove_that_it_asked_nothing():
    # A step recorded with one write leaves no attempt when it pauses.
    async def workflow(context):
        await context.step("sa", lambda: "done")
        return await context.wait_for_user("B")

    run = Run(workflow, resume_state_by_reference_v1="true")
    run.journal.saved("step:sa:0", "done")
    run.saved_by_an_earlier_version("one", "two")
    await stops(run)


@pytest.mark.parametrize("attempts, stopped", [(1, False), (2, True)])
async def test_an_old_tool_that_ran_more_than_once_may_have_asked(attempts, stopped):
    @tool(name=f"looks_up_{attempts}", auto_schema=True)
    async def looks_up(ctx) -> str:
        """Look up."""
        return "found"

    async def workflow(context):
        await looks_up.invoke(context)
        return [await context.wait_for_user("A"), await context.wait_for_user("B")]

    run = await until(Run(workflow), "B")
    for identity in run.journal.attempts:
        run.journal.attempts[identity] = attempts
    run.answer("two")
    if stopped:
        await stops(run)
    else:
        assert await run.attempt() == ["one", "two"]


@pytest.mark.parametrize("durable", [True, False])
@pytest.mark.parametrize(
    "calls, question, stopped",
    [
        ([("ask_two", {"first": "A", "second": "B"})], "A", False),
        ([("ask_two", {"first": "A", "second": "B"})], "B", False),
        ([("ask_two", {"first": "A", "second": "B"})], "C", True),
        ([ONE_A, ONE_B], "A", False),
        ([ONE_A, ONE_B], "B", True),
        ([ONE_A, ONE_B], "C", True),
    ],
)
async def test_an_old_run_stops_after_an_agents_own_tool_that_asked(
    calls, question, stopped, durable, kept_results
):
    # The earlier version kept the tool's result, and nothing says which of the
    # answers it used.
    workflow = AsksInAgent(*calls)
    run = await until(Run(workflow, durable=durable), question)
    run.answer(ANSWERS[question])
    if stopped:
        await stops(run)
    else:
        assert await run.finish() == "done"
        assert run.asked == ["A", "B", "C"]
    assert [pair for pair in workflow.read if pair[1] != ANSWERS[pair[0]]] == []


def ask_then_fail(context):
    async def body():
        await context.wait_for_user("A")
        raise ConnectionError("no route")

    return body


async def test_an_old_step_that_failed_after_asking_stops_the_run():
    async def workflow(context):
        try:
            await context.step("sa", ask_then_fail(context))
        except ConnectionError:
            pass
        return await context.wait_for_user("B")

    run = await until(Run(workflow), "B")
    run.answer("two")
    await stops(run)


async def in_branches(context):
    async def branch(name):
        await context.step(f"before {name}", lambda: name)
        return await context.wait_for_user(name)

    return await asyncio.gather(branch("A"), branch("B"))


async def test_a_branchs_old_answer_is_used_when_the_text_is_the_same():
    run = await until(Run(in_branches), "A")
    run.answer("one")
    assert await run.finish() == ["one", "two"]
    assert run.asked == ["A", "B"]


@pytest.mark.parametrize("durable", [True, False])
async def test_a_branchs_old_answer_stops_the_run_when_the_text_differs(durable):
    run = await until(Run(in_branches, durable=durable), "A")
    # The other branch was first when the run paused.
    run.pause["question"] = "B"
    run.answer("two")
    await stops(run)


async def test_an_old_run_stops_when_its_branches_have_several_answers():
    run = await until(Run(in_branches), "B")
    run.answer("two")
    await stops(run)


async def test_the_workflow_can_ask_beside_a_branch():
    async def workflow(context):
        async def branch():
            await context.step("slow", lambda: 1)
            await asyncio.sleep(0.05)
            return await context.wait_for_user("A")

        beside = asyncio.ensure_future(branch())
        await asyncio.sleep(0.001)
        try:
            return await context.wait_for_user("B")
        finally:
            beside.cancel()

    run = Run(workflow)
    await run.attempt()
    await unnamed(run)
    run.pause["question"] = "A"
    run.answer("one")
    await stops(run)


async def test_a_question_that_changes_its_text_still_gets_its_answer():
    asked = []

    async def workflow(context):
        asked.append(1)
        return await context.wait_for_user(f"Approve? (try {len(asked)})")

    run = Run(workflow)
    await run.attempt()
    await unnamed(run)
    run.answer("yes")
    assert await run.attempt() == "yes"


async def test_an_old_run_is_named_from_its_next_pause_on():
    async def workflow(context):
        a = await context.wait_for_user("A")
        b = await context.step("sb", ask(context, "B"))
        return {"A": a, "B": b, "C": await context.wait_for_user("C")}

    run = await until(Run(workflow), "A")
    run.answer("one")
    assert await run.finish() == {"A": "one", "B": "two", "C": "three"}


async def test_an_earlier_version_can_read_the_pause():
    # 0.20.1 loads every entry as a finished step and looks answers up by number.
    run = Run(in_a_step_then_outside)
    await run.attempt()
    run.answer("one")
    await run.attempt()
    completed, _ = _recorded_steps(run.pause)
    assert completed["user_response:run-1:0"] == "one"
    assert run.pause["pause_index"] == "1"
    assert run.pause["step_name"] == "wait_for_user_1"


# Serverless: a dispatch brings the latest answer only, and the checkpoint.


class Serverless:
    def __init__(self, workflow):
        self.workflow, self.checkpoint, self.metadata = workflow, {}, {}
        self.asked: list[str] = []

    async def attempt(self):
        context = WorkerlessContext(
            invocation_id="invocation-1",
            run_id="run-1",
            attempt=0,
            component_name="workflow",
            checkpoints=deserialize(serialize(self.checkpoint)),
            metadata=self.metadata,
        )
        try:
            return await self.workflow(context)
        except WorkerlessWaitingForUserInput as pause:
            self.checkpoint = pause.checkpoint
            self.asked.append(pause.question)
            self.metadata = {"pause_index": str(pause.pause_index), "input_type": "text"}
            return None

    async def finish(self):
        for _ in range(10):
            result = await self.attempt()
            if result is not None:
                return result
            self.metadata["user_response"] = ANSWERS[self.asked[-1]]
        raise AssertionError(f"still asking: {self.asked}")


async def outside_steps(context):
    return {"A": await context.wait_for_user("A"), "B": await context.wait_for_user("B")}


@pytest.mark.parametrize("workflow", [*ORDERS, outside_steps])
async def test_serverless_asks_each_question_once(workflow):
    run = Serverless(workflow)
    result = await run.finish()
    assert result == {name: ANSWERS[name] for name in result}
    assert run.asked == sorted(result)


async def test_serverless_questions_asked_together_keep_their_own_answers():
    used = []

    async def workflow(context):
        await context.step("sa", ask(context, "A"))

        async def branch(name):
            used.append((name, await context.wait_for_user(name)))

        for done in await asyncio.gather(branch("B"), branch("D"), return_exceptions=True):
            if isinstance(done, BaseException):
                raise done
        return "done"

    assert await Serverless(workflow).finish() == "done"
    assert set(used) == {("B", "two"), ("D", "four")}


@pytest.mark.parametrize(
    "workflow, pause_index, asked",
    [
        (in_a_step_then_outside, 0, ["B"]),
        # The question inside the step moved this one, so it is asked again.
        (in_a_step_then_outside, 1, ["B"]),
        (outside_steps, 0, ["B"]),
        # An earlier version didn't keep the first answer.
        (outside_steps, 1, ["A", "B"]),
    ],
)
async def test_an_old_serverless_run_goes_on(workflow, pause_index, asked):
    run = Serverless(workflow)
    run.metadata = {
        "pause_index": str(pause_index),
        "input_type": "text",
        "user_response": ["one", "two"][pause_index],
    }
    if pause_index and workflow is in_a_step_then_outside:
        run.checkpoint = {"step:sa": "one", "__agnt5__/step@sa": 0}
    result = await run.finish()
    assert result == {"A": "one", "B": "two"}
    assert run.asked == asked


class Turns(LanguageModel):
    """Gives these calls, a list a turn, then ends with a text."""

    def __init__(self, *turns, text="ok"):
        self.turns, self.text = turns, text

    async def generate(self, request):
        messages = request.messages
        latest = max(n for n, message in enumerate(messages) if message.content == "go")
        results = sum(message.tool_call_id is not None for message in messages[latest:])
        for turn, calls in enumerate(self.turns):
            if not results:
                return GenerateResponse(
                    text="",
                    tool_calls=[
                        {"id": f"{turn}-{n}", "name": name, "arguments": json.dumps(arguments)}
                        for n, (name, arguments) in enumerate(calls)
                    ],
                )
            results -= len(calls)
        return GenerateResponse(text=self.text)

    async def stream(self, request):
        raise NotImplementedError
        yield  # pragma: no cover


async def test_a_step_can_ask_after_its_agent_ran_a_child_alone_and_then_two_together():
    call = ("ask_helper", {"message": "go"})

    @tool(name="noop")
    async def noop(ctx) -> str:
        """Do nothing."""
        return ""

    async def workflow(context):
        async def body():
            helper = Agent(name="helper", model=Turns(), instructions="Help.", tools=[noop])
            lead = Agent(
                name="lead", model=Turns([call], [call, call]), instructions="Ask.", tools=[helper]
            )
            result = await lead.run("go", context=context)
            assert result.output == "ok" and len(result.tool_calls) == 3
            return await context.wait_for_user("A")

        return await context.step("work", body)

    assert await Run(workflow).finish() == "one"


async def ask_elsewhere(context, question):
    return await context.wait_for_user(question)


def asking_together(ran, *questions, name="check"):
    """A workflow whose agent calls one tool for each question in one reply."""

    async def workflow(context):
        @tool(name="check")
        async def check(ctx, question: str) -> str:
            """Look something up, then ask about it."""
            ran.append(question)
            return await context.wait_for_user(question)

        @tool(name="check_elsewhere")
        async def check_elsewhere(ctx, question: str) -> str:
            """Look something up, then have a function ask about it."""
            ran.append(question)
            return await ask_elsewhere(context, question)

        calls = [(name, {"question": question}) for question in questions]
        tools = [check, check_elsewhere]
        lead = Agent(name="lead", model=Turns(calls), instructions="Ask.", tools=tools)
        await lead.run("go", context=context)
        return "done"

    return workflow


async def test_tools_of_one_reply_that_ask_dont_ask_at_once():
    ran = []
    run = Run(asking_together(ran, "A", "B", "C"))
    assert await run.finish() == "done"
    assert run.asked == ["A", "B", "C"]
    # Each runs up to its question, and again with the answer.
    assert ran == ["A", "A", "B", "B", "C", "C"]


async def test_a_tool_known_to_ask_only_once_it_has_asks_at_once_only_the_first_time():
    ran = []
    run = Run(asking_together(ran, "A", "B", "C", name="check_elsewhere"))
    assert await run.finish() == "done"
    assert run.asked == ["A", "B", "C"]
    assert ran[:3] == ["A", "B", "C"], "nothing in its own code says that it asks"
    assert ran[3:] == ["A", "B", "B", "C", "C"]


async def test_child_agents_of_one_reply_whose_tools_ask_dont_ask_at_once():
    ran = []

    async def workflow(context):
        def child(question):
            @tool(name="check")
            async def check(ctx) -> str:
                """Look something up, then ask about it."""
                ran.append(question)
                return await context.wait_for_user(question)

            return Agent(
                name=f"child_{question}",
                model=Turns([("check", {})]),
                instructions="Ask.",
                tools=[check],
            )

        calls = [(f"ask_child_{question}", {"message": "go"}) for question in "AB"]
        lead = Agent(name="lead", model=Turns(calls), instructions="Ask.", tools=[*map(child, "AB")])
        await lead.run("go", context=context)
        return "done"

    run = Run(workflow)
    assert await run.finish() == "done"
    assert run.asked == ["A", "B"]
    assert ran == ["A", "A", "B", "B"]


async def test_an_old_run_makes_the_calls_of_one_reply_one_at_a_time():
    """Its answers are matched by position, which calls run together can change."""
    ran = []
    workflow = asking_together(ran, "A", "B")
    run = Run(workflow)
    run.saved_by_an_earlier_version("one")
    assert await run.finish() == "done"
    assert run.asked == ["B"]
