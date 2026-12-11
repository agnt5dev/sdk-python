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
from agnt5.worker._executors import ExecutorMixin

SLEEP_KEY = "sleep:between_answers"
PAUSE_KEYS = (
    "step_events",
    "workflow_state",
    "pause_index",
    "step_name",
    "step_correlation_id",
    "workflow_correlation_id",
)


class Runtime:
    """Keeps completed activations across dispatches, as the runtime does.

    A timer that suspended the run stays suspended after it fires, so a later
    begin for it waits rather than replays.
    """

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
        self._entity_state_adapter = object()
        self._checkpoint_client = None
        self._rust_worker = None
        self.service_name = "test"
        self._runtime = runtime

    def _activation_client_for_metadata(self, _metadata):
        return ActivationClient(self._runtime)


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


async def dispatch(runtime, metadata):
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
        SimpleNamespace(name="workflow", handler=ask_sleep_ask), request.input_data, request
    )


def answer(base, paused, response, **extra):
    pause_metadata = {key: paused.metadata[key] for key in PAUSE_KEYS if key in paused.metadata}
    return {**base, **pause_metadata, "user_response": response, **extra}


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

    sleep_continuation = continuation_b64(slept)
    second_pause = await dispatch(
        runtime,
        {
            **base,
            "timer_key": SLEEP_KEY,
            "activation_id": activation_id(
                "project-1", "run-1", "", ActivationKind.TIMER, SLEEP_KEY
            ),
            "continuation_b64": sleep_continuation,
        },
    )
    assert second_pause.metadata.get("pause_index") == "1", second_pause.error_message
    return second_pause, sleep_continuation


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
@pytest.mark.parametrize("capability", [True, False], ids=["by-reference", "legacy"])
async def test_an_answer_resume_that_also_carries_the_sleep_continuation_finishes(capability):
    # The sleep's continuation was saved before the timer fired. If a later
    # answer dispatch carries it too, its steps must not hide the newer pause's,
    # which hold the fired timer; without it the timer's begin would wait.
    runtime = Runtime()
    base = base_metadata(capability)
    second_pause, stale_continuation = await run_to_second_pause(runtime, base)

    finished = await dispatch(
        runtime, answer(base, second_pause, "second", continuation_b64=stale_continuation)
    )

    assert finished.event_type == "run.completed", finished.error_message
    assert json.loads(finished.output_data)["first"] == "first"
    assert json.loads(finished.output_data)["second"] == "second"
