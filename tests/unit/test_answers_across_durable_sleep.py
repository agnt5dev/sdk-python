"""Answers survive a durable sleep between two questions.

A workflow that asks, sleeps durably, then asks again is dispatched four times:
the first run pauses, the first answer resumes it into the sleep, the timer
resumes it from the sleep continuation, and the second answer finishes it.
The timer dispatch carries no answer of its own, so the first answer has to
reach the second pause through the continuation, or the last resume asks the
first question again.
"""

import base64
import json
from types import SimpleNamespace

import pytest

from agnt5 import tool
from agnt5._serialization import serialize
from agnt5._state_adapter import StateAdapter
from agnt5.activation import (
    ActivationClient,
    ActivationCompletionReceipt,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationKind,
    ActivationRecoveryPolicy,
    activation_id,
)
from agnt5.context import Context
from agnt5.worker._executors import ExecutorMixin, _workflow_dispatch_metadata

SLEEP_KEY = "sleep:between_answers"
PAUSE_KEYS = (
    "step_events",
    "workflow_state",
    "pause_index",
    "step_name",
    "step_correlation_id",
    "workflow_correlation_id",
    "step_numbering",
)


class Runtime:
    """Keeps completed activations across dispatches, as the runtime does.

    A timer that suspended the run stays suspended after it fires, so a later
    begin for it waits rather than replays. Work that a pause left unfinished
    runs again only if its recovery policy says that is safe.
    """

    RUNS_AGAIN = (ActivationRecoveryPolicy.IDEMPOTENT_RETRY, ActivationRecoveryPolicy.DURABLE_STEPS)

    def __init__(self):
        self.completed = {}
        self.suspended = set()
        self.executed = []
        self._keys = {}

    async def begin(self, request):
        key = request.stable_key
        aid = activation_id(
            request.project_id,
            request.run_id,
            request.parent_activation_id,
            request.kind,
            key,
        )
        self._keys[aid] = key
        if key in self.completed:
            kind, output, fence = ActivationDecisionKind.REPLAY, self.completed[key], b""
        elif key in self.suspended:
            kind, output, fence = ActivationDecisionKind.WAIT, None, b""
        elif key in self.executed and request.recovery_policy not in self.RUNS_AGAIN:
            kind, output, fence = ActivationDecisionKind.UNKNOWN_OUTCOME, None, b""
        else:
            self.executed.append(key)
            kind, output, fence = ActivationDecisionKind.EXECUTE, None, b"fence"
        return ActivationDecision(
            kind=kind,
            activation_id=aid,
            attempt=1,
            accepted_journal_offset=1,
            fence_token=fence,
            replay_output=output,
        )

    async def complete(self, **request):
        self.completed[self._keys[request["activation_id"]]] = request["output"]
        return ActivationCompletionReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=2,
        )


class _Executor(ExecutorMixin):
    def __init__(self, runtime):
        self._entity_state_adapter = StateAdapter()
        self._checkpoint_client = None
        self._rust_worker = None
        self.service_name = "test"
        self._runtime = runtime

    def _activation_client_for_metadata(self, metadata):
        durable = "durable_activation_v1" in metadata
        return ActivationClient(self._runtime) if durable else None


@pytest.fixture(autouse=True)
def quiet_events(monkeypatch):
    async def ignore(self, _event):
        return None

    monkeypatch.setattr(Context, "emit_async", ignore)
    monkeypatch.setattr(Context, "emit_batch_async", ignore)


def base_metadata(capability):
    metadata = {
        "project_id": "project-1",
        "worker_session_id": "session-1",
        "lease_id": "lease-1",
        "activation_artifact_sha256": base64.b64encode(b"a" * 32).decode(),
        "activation_definition_version": "v1",
        "activation_definition_config": '["object",[]]',
        "component_name": "workflow",
        "durable_suspension_v1": "true",
        "durable_activation_v1": "true",
        "dispatch_mode": "pull",
    }
    if capability:
        metadata["resume_state_by_reference_v1"] = "true"
    return metadata


async def ask_sleep_ask(ctx):
    research = await ctx.step("research", lambda: "findings")
    first = await ctx.wait_for_user("First answer?")
    await ctx.sleep(1, name="between_answers")
    second = await ctx.wait_for_user("Second answer?")
    return {"research": research, "first": first, "second": second}


async def dispatch(runtime, metadata, handler=ask_sleep_ask):
    request = SimpleNamespace(
        invocation_id="run-1",
        input_data=serialize({}),
        runtime_context=None,
        metadata=metadata,
        session_id="",
        user_id="",
        attempt=0,
        is_streaming=False,
        component_name="workflow",
    )
    return await _Executor(runtime)._execute_workflow(
        SimpleNamespace(name="workflow", handler=handler), request.input_data, request
    )


def saved_by(paused):
    return {key: paused.metadata[key] for key in PAUSE_KEYS if key in paused.metadata}


def answer(base, paused, response, **extra):
    return {**base, **saved_by(paused), "user_response": response, **extra}


def timer(base, paused, slept, key=SLEEP_KEY):
    """What the runtime dispatches when the sleep of ``slept`` is over. The
    run's metadata still has what the question before the sleep saved."""
    return {
        **base,
        **saved_by(paused),
        "timer_key": key,
        "workerless_timer_key": key,
        "workerless_resume_reason": "timer",
        "activation_id": activation_id("project-1", "run-1", "", ActivationKind.TIMER, key),
        "continuation_b64": continuation_b64(slept),
    }


def continuation_b64(slept):
    continuation = slept.worker_suspension.continuation
    if isinstance(continuation, str):
        continuation = continuation.encode()
    return base64.urlsafe_b64encode(continuation).decode()


async def run_to_second_pause(runtime, base):
    first_pause = await dispatch(runtime, dict(base))
    assert first_pause.metadata["pause_index"] == "0"

    slept = await dispatch(runtime, answer(base, first_pause, "first"))
    assert slept.worker_suspension is not None, slept.error_message
    runtime.suspended.add(SLEEP_KEY)

    after_sleep = timer(base, first_pause, slept)
    second_pause = await dispatch(runtime, after_sleep)
    assert second_pause.metadata.get("pause_index") == "1", second_pause.error_message
    return second_pause, after_sleep


def saved_step_names(paused):
    return [event["step_name"] for event in json.loads(paused.metadata["step_events"])]


@pytest.mark.asyncio
@pytest.mark.parametrize("capability", [True, False], ids=["by-reference", "legacy"])
async def test_the_pause_after_a_sleep_keeps_the_earlier_answer(capability):
    runtime = Runtime()
    second_pause, _ = await run_to_second_pause(runtime, base_metadata(capability))

    assert "user_response:run-1:0" in saved_step_names(second_pause)


@pytest.mark.asyncio
@pytest.mark.parametrize("capability", [True, False], ids=["by-reference", "legacy"])
async def test_a_workflow_finishes_after_answers_on_both_sides_of_a_sleep(capability):
    runtime = Runtime()
    base = base_metadata(capability)
    second_pause, _ = await run_to_second_pause(runtime, base)

    finished = await dispatch(runtime, answer(base, second_pause, "second"))

    assert finished.event_type == "run.completed", finished.error_message
    assert json.loads(finished.output_data) == {
        "research": "findings",
        "first": "first",
        "second": "second",
    }
    assert runtime.executed.count("step:research:0") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("pull", [True, False])
@pytest.mark.parametrize("capability", [True, False], ids=["by-reference", "legacy"])
async def test_an_answer_resume_that_also_carries_the_sleep_continuation_finishes(capability, pull):
    # The sleep's continuation was saved before the timer fired. A later answer's
    # dispatch carries it too, for a pull worker with all the timer left on the
    # run. Its steps must not hide the newer pause's, which hold the fired timer;
    # without it the timer's begin would wait.
    runtime = Runtime()
    base = base_metadata(capability)
    second_pause, after_sleep = await run_to_second_pause(runtime, base)

    left = after_sleep if pull else {**base, "continuation_b64": after_sleep["continuation_b64"]}
    finished = await dispatch(runtime, answer(left, second_pause, "second"))

    assert finished.event_type == "run.completed", finished.error_message
    assert json.loads(finished.output_data)["first"] == "first"
    assert json.loads(finished.output_data)["second"] == "second"
    # Nor its note that the run's steps have this version's numbers.
    request = SimpleNamespace(invocation_id="run-1", metadata=answer(left, second_pause, "second"))
    assert _workflow_dispatch_metadata(request)["step_numbering"] == (
        f"pause:{second_pause.metadata['step_correlation_id']}"
    )


@pytest.fixture
def journal(monkeypatch):
    """Record each dispatch's lifecycle events in the order the worker emits them."""
    events = []

    async def record(self, event):
        events.append(event)

    async def record_batch(self, batch):
        events.extend(batch)

    monkeypatch.setattr(Context, "emit_async", record)
    monkeypatch.setattr(Context, "emit_batch_async", record_batch)
    return events


def lifecycle(events):
    return [
        (event.event_type, event.correlation_id, event.parent_correlation_id)
        for event in events
        if event.event_type.startswith(("run.", "workflow."))
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("capability", [True, False], ids=["by-reference", "legacy"])
async def test_a_timer_resume_starts_the_workflow_again_before_its_next_step(capability, journal):
    # The sleep's workflow.paused settles the workflow. The steps after the
    # sleep need it running again first, under the same correlation ID, or
    # the history shows a step starting under a paused workflow.
    runtime = Runtime()
    base = base_metadata(capability)

    first_pause = await dispatch(runtime, dict(base))
    workflow_cid = first_pause.metadata["workflow_correlation_id"]
    run_cid = "run-1"[:8]

    journal.clear()
    slept = await dispatch(runtime, answer(base, first_pause, "first"))
    after_answer = lifecycle(journal)

    journal.clear()
    second_pause = await dispatch(runtime, timer(base, first_pause, slept))
    assert second_pause.metadata.get("pause_index") == "1", second_pause.error_message
    after_timer = lifecycle(journal)

    journal.clear()
    finished = await dispatch(runtime, answer(base, second_pause, "second"))
    assert finished.event_type == "run.completed", finished.error_message
    after_last_answer = lifecycle(journal)

    # The timer resume announces the workflow before the second question's step.
    # The run isn't announced again: the runtime records its resume.
    assert [event[0] for event in after_timer[:2]] == [
        "workflow.started",
        "workflow.step.started",
    ], after_timer
    assert after_timer[0] == ("workflow.started", workflow_cid, run_cid)
    assert after_timer[1][2] == workflow_cid
    assert "run.started" not in [event[0] for event in after_timer]
    # An answered pause still reports workflow.resumed and starts nothing.
    for resumed in (after_answer, after_last_answer):
        assert resumed[0] == ("workflow.resumed", workflow_cid, run_cid)
        assert not [event for event in resumed if event[0].endswith(".started")]


async def pay_then_ship(ctx):
    # In steps, so a resumed run doesn't do it again.
    order = ctx.state
    await ctx.step("place", lambda: order.set("order", "placed"))
    answers = [await ctx.wait_for_user("Pay?")]
    await ctx.step("pay", lambda: order.set("order", "paid"))
    await ctx.sleep(1, name="between_answers")
    await ctx.step("ship", lambda: order.set("order", f"{order.get('order')} and shipped"))
    answers.append(await ctx.wait_for_user("Arrived?"))
    return [*answers, order.get("order")]


@pytest.mark.asyncio
@pytest.mark.parametrize("pull", [True, False])
@pytest.mark.parametrize("capability", [True, False], ids=["by-reference", "legacy"])
async def test_state_set_between_a_question_and_a_sleep_is_kept(capability, pull):
    runtime = Runtime()
    base = base_metadata(capability)
    first_pause = await dispatch(runtime, dict(base), pay_then_ship)
    slept = await dispatch(runtime, answer(base, first_pause, "yes"), pay_then_ship)
    runtime.suspended.add(SLEEP_KEY)
    after_sleep = timer(base, first_pause, slept)
    second_pause = await dispatch(runtime, after_sleep, pay_then_ship)
    assert json.loads(second_pause.metadata["workflow_state"]) == {"order": "paid and shipped"}

    # The state that the second question saved is newer than the sleep's.
    left = after_sleep if pull else {**base, "continuation_b64": after_sleep["continuation_b64"]}
    finished = await dispatch(runtime, answer(left, second_pause, "no"), pay_then_ship)
    assert json.loads(finished.output_data) == ["yes", "no", "paid and shipped"]


@pytest.mark.asyncio
@pytest.mark.parametrize("capability", [True, False], ids=["by-reference", "legacy"])
async def test_a_timer_that_repeats_the_last_answer_is_still_a_timer(capability, journal):
    """Older runtimes left the last answer in the timer's dispatch."""
    runtime = Runtime()
    base = base_metadata(capability)
    first_pause = await dispatch(runtime, dict(base))
    slept = await dispatch(runtime, answer(base, first_pause, "first"))

    journal.clear()
    repeated = {**timer(base, first_pause, slept), "user_response": "first"}
    second_pause = await dispatch(runtime, repeated)

    assert second_pause.metadata.get("pause_index") == "1", second_pause.error_message
    assert "user_response:run-1:0" in saved_step_names(second_pause)
    assert lifecycle(journal)[0][0] == "workflow.started"


@pytest.mark.asyncio
async def test_each_sleep_keeps_what_was_saved_since_the_last_question():
    async def ask_sleep_twice_ask(ctx):
        first = await ctx.wait_for_user("First answer?")
        await ctx.sleep(1, name="one")
        await ctx.sleep(1, name="two")
        return [first, await ctx.wait_for_user("Second answer?")]

    runtime = Runtime()
    base = base_metadata(True)
    paused = await dispatch(runtime, dict(base), ask_sleep_twice_ask)
    metadata = answer(base, paused, "first")
    for name in ("one", "two"):
        slept = await dispatch(runtime, metadata, ask_sleep_twice_ask)
        runtime.suspended.add(f"sleep:{name}")
        metadata = timer(base, paused, slept, f"sleep:{name}")
    second_pause = await dispatch(runtime, metadata, ask_sleep_twice_ask)
    assert {"user_response:run-1:0", "sleep:one", "sleep:two"} <= set(
        saved_step_names(second_pause)
    )

    finished = await dispatch(runtime, answer(base, second_pause, "second"), ask_sleep_twice_ask)
    assert json.loads(finished.output_data) == ["first", "second"]


async def run_to_end(handler, *, pull, durable=True, send=dispatch, reply="yes"):
    """Answer every question and end every sleep, as the runtime does.

    The run keeps what each pause sent on top of what it had. A pull worker gets
    all of it with an answer, a push worker the pause's own and the last sleep.
    """
    runtime, base = Runtime(), base_metadata(True)
    if not durable:
        del base["durable_activation_v1"], base["durable_suspension_v1"]
    row, sent, pauses = base, base, []
    for _ in range(12):
        result = await send(runtime, dict(sent), handler)
        assert result.success, result.error_message
        if result.event_type == "run.completed":
            return json.loads(result.output_data), pauses
        sleep = result.worker_suspension
        if sleep is not None:
            runtime.suspended.add(sleep.timer_key)
            row = {key: value for key, value in row.items() if key != "user_response"}
            row = sent = timer(row, result, result, sleep.timer_key)
            continue
        pauses.append(result.metadata)
        row = answer(row, result, reply)
        kept = {key: row[key] for key in ("continuation_b64",) if key in row}
        sent = row if pull else answer({**base, **kept}, result, reply)
    raise AssertionError("still pausing")


@pytest.mark.asyncio
@pytest.mark.parametrize("pull", [True, False])
@pytest.mark.parametrize("empty", ["clear", "delete"])
@pytest.mark.parametrize(
    "before, after",
    [("ask", "ask"), ("ask", "sleep"), ("ask", "sleep ask"), ("ask", "ask sleep ask")]
    + [("sleep ask", "ask ask"), ("ask sleep", "ask ask"), ("ask sleep", "sleep ask ask")],
)
async def test_state_that_a_run_emptied_stays_empty(before, after, empty, pull):
    seen = []

    async def handler(ctx):
        async def pause(kinds, part):
            for number, kind in enumerate(kinds.split()):
                name = f"{part}_{number}"
                await (ctx.wait_for_user(name) if kind == "ask" else ctx.sleep(1, name=name))

        def drop():
            ctx.state.clear() if empty == "clear" else ctx.state.delete("order")

        await ctx.step("place", lambda: ctx.state.set("order", "placed"))
        await pause(before, "before")
        await ctx.step("drop", drop)
        await pause(after, "after")
        seen.append(ctx.state.get("order"))
        return ctx.state.get("order")

    result, _ = await run_to_end(handler, pull=pull)
    assert (result, seen) == (None, [None])


@pytest.mark.asyncio
@pytest.mark.parametrize("pull", [True, False])
async def test_state_set_after_a_sleep_with_none_is_kept(pull):
    """The sleep saved an empty state, and a later answer still carries it."""

    async def handler(ctx):
        ctx.state.get("order")
        await ctx.sleep(1, name="first")
        await ctx.step("place", lambda: ctx.state.set("order", "placed"))
        await ctx.wait_for_user("Pay?")
        await ctx.wait_for_user("Sure?")
        return ctx.state.get("order")

    assert (await run_to_end(handler, pull=pull))[0] == "placed"


@pytest.mark.asyncio
async def test_a_run_that_uses_no_state_saves_none():
    async def handler(ctx):
        await ctx.wait_for_user("First?")
        await ctx.sleep(1, name="between_answers")
        return await ctx.wait_for_user("Second?")

    result, pauses = await run_to_end(handler, pull=True)
    assert result == "yes"
    assert len(pauses) == 2
    assert not [pause for pause in pauses if "workflow_state" in pause]


async def dispatch_tool(runtime, metadata, probe):
    request = SimpleNamespace(
        invocation_id="run-1",
        input_data=serialize({}),
        runtime_context=None,
        metadata=metadata,
        session_id="",
        user_id="",
        attempt=0,
        is_streaming=False,
        component_name=probe.name,
    )
    return await _Executor(runtime)._execute_tool(probe, request.input_data, request)


def pay_out_tool(policy, empty=False):
    @tool(confirmation=True, **({"recovery_policy": policy} if policy else {}))
    async def pay_out(ctx: Context) -> str:
        """Pay the money out."""
        await ctx.step("look up", lambda: ctx.state.set("account", "acc-1"))
        await ctx.wait_for_user("Second look?")
        if empty:
            await ctx.step("forget", lambda: ctx.state.clear())
        await ctx.wait_for_user("Third look?")
        return f"paid to {ctx.state.get('account')}"

    return pay_out


@pytest.mark.asyncio
@pytest.mark.parametrize("pull", [True, False])
@pytest.mark.parametrize("durable", [True, False])
@pytest.mark.parametrize("empty", [True, False])
@pytest.mark.parametrize("policy", ["idempotent_retry", "durable_steps"])
async def test_a_tool_run_directly_keeps_its_state(policy, empty, durable, pull):
    result, pauses = await run_to_end(
        pay_out_tool(policy, empty), pull=pull, durable=durable, send=dispatch_tool, reply="approve"
    )
    assert len(pauses) == 3
    assert result == ("paid to None" if empty else "paid to acc-1")


@pytest.mark.asyncio
@pytest.mark.parametrize("pull", [True, False])
@pytest.mark.parametrize("policy", [None, "unknown_outcome", "compensate", "fail"])
async def test_a_tool_with_another_policy_fails_after_a_pause_partway(policy, pull):
    with pytest.raises(AssertionError, match="UNKNOWN_OUTCOME"):
        await run_to_end(pay_out_tool(policy), pull=pull, send=dispatch_tool, reply="approve")


@pytest.mark.asyncio
@pytest.mark.parametrize("pull", [True, False])
async def test_without_durable_steps_a_tool_goes_on_with_any_policy(pull):
    result, _ = await run_to_end(
        pay_out_tool(None), pull=pull, durable=False, send=dispatch_tool, reply="approve"
    )
    assert result == "paid to acc-1"
