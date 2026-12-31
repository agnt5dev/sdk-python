"""Pauses on a session that negotiated resume_state_by_reference_v1.

The runtime records every step a durable activation runs or replays, and a
resumed run asks it for them again. A runtime that offers this capability
counts on that, so a pause and a sleep continuation leave those steps out:
saving them again made pauses fail once earlier results passed about 175 KB.
Without the capability, a pause saves what it always has.
"""

import asyncio
import base64
import json
from types import SimpleNamespace

import pytest

from agnt5._serialization import serialize
from agnt5.activation import (
    ActivationClient,
    ActivationCompletionReceipt,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationKind,
    activation_id,
)
from agnt5.context import Context
from agnt5.exceptions import DurableSleepSuspension, WaitingForUserInputException
from agnt5.function import FunctionContext, FunctionRegistry, function
from agnt5.worker._executors import ExecutorMixin
from agnt5.workflow import WorkflowContext, WorkflowEntity

BY_REFERENCE = {"resume_state_by_reference_v1": "true"}


@pytest.fixture(autouse=True)
def clear_function_registry():
    FunctionRegistry.clear()
    yield
    FunctionRegistry.clear()


class Transport:
    """A runtime that replays the steps named in `replays` and runs the rest."""

    def __init__(self, replays=None):
        self.replays = dict(replays or {})
        self.begin_requests = []

    async def begin(self, request):
        self.begin_requests.append(request)
        replay = self.replays.get(request.stable_key)
        return ActivationDecision(
            kind=(
                ActivationDecisionKind.REPLAY
                if replay is not None
                else ActivationDecisionKind.EXECUTE
            ),
            activation_id=activation_id(
                request.project_id,
                request.run_id,
                request.parent_activation_id,
                request.kind,
                request.stable_key,
            ),
            attempt=1,
            accepted_journal_offset=11,
            fence_token=b"" if replay is not None else b"fence-1",
            replay_output=replay,
        )

    async def complete(self, **request):
        return ActivationCompletionReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=12,
        )


def workflow_context(transport, *, capability, trace_metadata=None):
    entity = WorkflowEntity(run_id="run-1", component_name="workflow")
    context = WorkflowContext(
        workflow_entity=entity,
        run_id="run-1",
        activation_client=ActivationClient(transport),
        trace_metadata={
            "project_id": "project-1",
            "worker_session_id": "session-1",
            "lease_id": "lease-1",
            "activation_artifact_sha256": base64.b64encode(b"a" * 32).decode(),
            "activation_definition_version": "v1",
            "activation_definition_config": '["object",[]]',
            "component_name": "workflow",
            "durable_suspension_v1": "true",
            **(BY_REFERENCE if capability else {}),
            **(trace_metadata or {}),
        },
    )
    context.emit = lambda _event: None

    async def ignore(_event):
        return None

    context._emit_checkpoint_async = ignore
    return context, entity


async def pause(context, question="Continue?"):
    with pytest.raises(WaitingForUserInputException) as caught:
        await context.wait_for_user(question)
    return caught.value.checkpoint_metadata


def saved_steps(metadata):
    """What the pause saved, without the entries that name its questions."""
    events = json.loads(metadata["step_events"])
    return [event for event in events if event["handler_name"] != "question"]


def saved_step_names(metadata):
    return [event["step_name"] for event in saved_steps(metadata)]


@pytest.fixture
def research():
    @function
    async def research(_ctx: FunctionContext, topic: str) -> dict:
        return {"topic": topic, "notes": "n" * 1000}

    return research


@pytest.mark.asyncio
async def test_pause_leaves_out_steps_the_runtime_recorded(research):
    transport = Transport(replays={"step:research:0": b'{"topic":"old","notes":"cached"}'})
    context, entity = workflow_context(transport, capability=True)

    # Replayed from the runtime, then run for the first time.
    await context.step(research, "old")
    await context.step(research, "new")
    # A step the runtime never saw: the legacy path without an activation.
    entity.record_step_completion("legacy", "checkpoint", None, "kept")

    metadata = await pause(context)

    assert saved_step_names(metadata) == ["legacy"]


@pytest.mark.asyncio
async def test_pause_still_saves_earlier_answers(research):
    # Answers are not activations; they ride the pause until the runtime can
    # return them.
    transport = Transport()
    context, entity = workflow_context(transport, capability=True)
    entity.inject_user_response("yes")
    assert await context.wait_for_user("Start?") == "yes"
    await context.step(research, "topic")

    metadata = await pause(context)

    assert saved_steps(metadata) == [
        {"step_name": "user_response:run-1:0", "handler_name": "user_response", "result": "yes"},
    ]


@pytest.mark.asyncio
async def test_pause_with_only_recorded_steps_saves_no_steps(research):
    transport = Transport()
    context, _entity = workflow_context(transport, capability=True)
    await context.step(research, "topic")

    metadata = await pause(context)

    assert saved_step_names(metadata) == []


@pytest.mark.asyncio
async def test_pause_without_the_capability_saves_every_step(research):
    transport = Transport(replays={"step:research:0": b'{"topic":"old","notes":"cached"}'})
    context, entity = workflow_context(transport, capability=False)
    await context.step(research, "old")
    await context.step(research, "new")
    entity.record_step_completion("legacy", "checkpoint", None, "kept")

    metadata = await pause(context)

    assert saved_step_names(metadata) == ["step:research:0", "step:research:1", "legacy"]


@pytest.mark.asyncio
async def test_pause_after_more_than_a_megabyte_of_step_results_stays_small():
    @function
    async def produce(_ctx: FunctionContext, index: int) -> str:
        return str(index) * 200_000

    transport = Transport()
    context, _entity = workflow_context(transport, capability=True)
    for index in range(8):
        await context.step(produce, index)

    metadata = await pause(context)

    assert len(json.dumps(metadata)) < 10_000


@pytest.mark.asyncio
async def test_a_step_still_running_at_the_pause_is_left_out_once_it_finishes():
    release = asyncio.Event()

    @function
    async def slow(_ctx: FunctionContext) -> str:
        await release.wait()
        return "done"

    transport = Transport()
    context, entity = workflow_context(transport, capability=True)
    running = asyncio.create_task(context.step(slow))
    await asyncio.sleep(0)
    pausing = asyncio.create_task(pause(context))
    await asyncio.sleep(0.05)
    release.set()
    await running

    metadata = await asyncio.wait_for(pausing, timeout=2)

    assert entity.has_completed_step("step:slow:0")
    assert saved_step_names(metadata) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("recorded", [None, "", [], {}])
async def test_a_resumed_step_returns_its_recorded_result_without_running(recorded):
    # On resume the pause holds no step results, so the value comes only from
    # the runtime's record of the step.
    runs = []

    @function
    async def produce(_ctx: FunctionContext):
        runs.append(True)
        return "fresh"

    transport = Transport(replays={"step:produce:0": serialize(recorded)})
    context, _entity = workflow_context(
        transport, capability=True, trace_metadata={"user_response": "yes"}
    )

    assert await context.step(produce) == recorded
    assert runs == []


@pytest.mark.asyncio
async def test_sleep_continuation_leaves_out_steps_the_runtime_recorded(research):
    transport = Transport(replays={"sleep:first": serialize(None)})
    context, entity = workflow_context(transport, capability=True)
    await context.step(research, "topic")
    await context.sleep(1, name="first")
    entity.record_step_completion("legacy", "checkpoint", None, "kept")

    with pytest.raises(DurableSleepSuspension) as caught:
        await context.sleep(1, name="second")

    continuation = json.loads(caught.value.continuation)
    # The open pause's note says which call of its name it is.
    assert continuation["completed_steps"] == {"legacy": "kept", "__agnt5__/step@sleep:second": 0}
    assert [event["step_name"] for event in continuation["step_events"]] == [
        "legacy",
        "__agnt5__/step@sleep:second",
    ]


@pytest.mark.asyncio
async def test_a_timer_resumed_by_its_fire_stays_in_the_pause():
    # The runtime leaves a fired timer's activation suspended, so a begin for
    # it on a later resume would wait instead of replaying. The pause keeps it.
    timer_id = activation_id("project-1", "run-1", "", ActivationKind.TIMER, "sleep:first")
    transport = Transport()
    context, _entity = workflow_context(
        transport,
        capability=True,
        trace_metadata={"timer_key": "sleep:first", "activation_id": timer_id},
    )
    await context.sleep(1, name="first")

    with pytest.raises(DurableSleepSuspension) as caught:
        await context.sleep(1, name="second")
    metadata = await pause(context)

    continuation = json.loads(caught.value.continuation)
    assert continuation["completed_steps"] == {
        "sleep:first": None,
        "__agnt5__/step@sleep:second": 0,
    }
    assert saved_step_names(metadata) == ["sleep:first", "__agnt5__/step@sleep:second"]
    assert transport.begin_requests[0].stable_key == "sleep:second"


@pytest.mark.asyncio
async def test_sleep_continuation_without_the_capability_keeps_every_step(research):
    transport = Transport(replays={"sleep:first": serialize(None)})
    context, _entity = workflow_context(transport, capability=False)
    await context.step(research, "topic")
    await context.sleep(1, name="first")

    with pytest.raises(DurableSleepSuspension) as caught:
        await context.sleep(1, name="second")

    continuation = json.loads(caught.value.continuation)
    assert set(continuation["completed_steps"]) == {
        "step:research:0",
        "sleep:first",
        "__agnt5__/step@sleep:second",
    }


# A resumed dispatch no longer carries recorded steps, so the worker can't tell
# a resume from a fresh run by them. A resumed run announcing a fresh start
# would show twice in Studio and the run events API.


class _Executor(ExecutorMixin):
    def __init__(self) -> None:
        self._entity_state_adapter = object()
        self._checkpoint_client = None
        self._rust_worker = None
        self.service_name = "test"


@pytest.fixture
def emitted(monkeypatch):
    events = []

    async def capture(self, event):
        events.append(event.event_type)

    async def capture_batch(self, batch):
        events.extend(event.event_type for event in batch)

    monkeypatch.setattr(Context, "emit_async", capture)
    monkeypatch.setattr(Context, "emit_batch_async", capture_batch)
    return events


async def _dispatch_workflow(metadata):
    async def handler(ctx):
        return {"ok": True}

    request = SimpleNamespace(
        invocation_id="run-1",
        input_data=serialize({}),
        runtime_context=None,
        metadata=dict(metadata),
        session_id="",
        user_id="",
        attempt=0,
        is_streaming=False,
        component_name="workflow",
    )
    await _Executor()._execute_workflow(
        SimpleNamespace(name="workflow", handler=handler), request.input_data, request
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resume",
    [
        {"user_response": "yes", "pause_index": "0"},
        {"agnt5_resume_source_id": "pause-1", "signal_name": "go"},
        {"timer_key": "sleep:first", "continuation_b64": ""},
    ],
)
async def test_a_resume_with_no_saved_steps_does_not_announce_a_fresh_start(emitted, resume):
    await _dispatch_workflow({**BY_REFERENCE, **resume})

    assert "run.started" not in emitted
    assert "workflow.started" not in emitted


@pytest.mark.asyncio
async def test_a_fresh_run_with_the_capability_still_announces_its_start(emitted):
    await _dispatch_workflow(BY_REFERENCE)

    assert emitted[:2] == ["run.started", "workflow.started"]


@pytest.mark.asyncio
async def test_a_resume_without_the_capability_is_told_apart_by_its_saved_steps(emitted):
    step_events = [{"step_name": "step:a:0", "handler_name": "a", "result": 1}]
    await _dispatch_workflow({"user_response": "yes", "step_events": json.dumps(step_events)})

    assert "run.started" not in emitted


# A run that asks several questions is dispatched once per answer. Each resume
# replays the earlier steps from the runtime and then pauses again, so every
# pause after the first is built by a resumed run.


class RecordingRuntime:
    """Keeps what each activation returned across dispatches, as the runtime does."""

    def __init__(self):
        self.completed = {}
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
        replay = key in self.completed
        if not replay:
            self.executed.append(key)
        return ActivationDecision(
            kind=ActivationDecisionKind.REPLAY if replay else ActivationDecisionKind.EXECUTE,
            activation_id=aid,
            attempt=1,
            accepted_journal_offset=1,
            fence_token=b"" if replay else b"fence",
            replay_output=self.completed.get(key),
        )

    async def complete(self, **request):
        self.completed[self._keys[request["activation_id"]]] = request["output"]
        return ActivationCompletionReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=2,
        )


PAUSE_KEYS = (
    "step_events",
    "workflow_state",
    "pause_index",
    "step_name",
    "step_correlation_id",
    "workflow_correlation_id",
    "step_numbering",
)


async def three_questions(ctx):
    answers = []
    for index in range(3):
        await ctx.step(f"draft_{index}", lambda index=index: str(index) * 50_000)
        answers.append(await ctx.wait_for_user(f"Question {index}?"))
    return {"answers": answers}


async def _dispatch_three_questions(runtime, metadata):
    class Executor(_Executor):
        def _activation_client_for_metadata(self, _metadata):
            return ActivationClient(runtime)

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
    return await Executor()._execute_workflow(
        SimpleNamespace(name="workflow", handler=three_questions), request.input_data, request
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("capability", [True, False], ids=["by-reference", "legacy"])
async def test_each_resume_pauses_again_with_every_earlier_answer(emitted, capability):
    runtime = RecordingRuntime()
    base = {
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
        **(BY_REFERENCE if capability else {}),
    }

    response = await _dispatch_three_questions(runtime, dict(base))
    for index in range(3):
        assert response.metadata["pause_index"] == str(index), response.error_message
        saved = saved_step_names(response.metadata)
        answers = [f"user_response:run-1:{earlier}" for earlier in range(index)]
        drafts = [f"step:draft_{earlier}:{earlier}" for earlier in range(index + 1)]
        if capability:
            # Only the answers ride the pause; the runtime holds the drafts.
            assert saved == answers
            assert len(json.dumps(response.metadata)) < 10_000
        else:
            assert sorted(saved) == sorted(answers + drafts)

        pause_metadata = {
            key: response.metadata[key] for key in PAUSE_KEYS if key in response.metadata
        }
        response = await _dispatch_three_questions(
            runtime, {**base, **pause_metadata, "user_response": f"answer {index}"}
        )

    assert response.event_type == "run.completed", response.error_message
    assert json.loads(response.output_data) == {"answers": ["answer 0", "answer 1", "answer 2"]}
    assert sorted(runtime.executed) == ["step:draft_0:0", "step:draft_1:1", "step:draft_2:2"]
