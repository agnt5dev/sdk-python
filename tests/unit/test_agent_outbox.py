"""ctx.send: an agent instance's run sends a message out."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from agnt5._core import InstanceMessageError

from agnt5.agent import AgentContext, SentMessage
from agnt5.agent.instance_tools import current_instance_turn, enter_instance_turn
from agnt5.exceptions import (
    ActivationError,
    ActivationErrorCode,
    AgentInstancesUnavailableError,
    AgentOutboxError,
    AGNT5Error,
    SendRefusedError,
)

RUN_ID = "61676e35-0100-8000-8000-000000000001"

# SDK-PYTHON.md's reason sentences, one per refusal code. The runtime holds
# the same table, so a refusal reads the same from either side.
SENTENCES = {
    "empty_text": "text must not be empty",
    "invalid_key": "key must be 1 to 128 bytes of letters, digits and -_.:#",
    "too_large": "the message is over 512 KiB; send a shorter one",
    "no_recipient": "this run has no single recipient to default to; name the recipient with to",
    "invalid_recipient": "to must be 1 to 256 bytes with no control character",
    "recipient_denied": "the policy doesn't allow messages to that recipient",
    "approval_refused": "the approval to message that recipient was refused",
    "approval_expired": "the approval to message that recipient expired",
    "waiting_limit": "too many messages are still being delivered; try again later",
    "instance_hourly_limit": "the hourly message limit is reached; try again later",
}


def sent(**overrides):
    fields = {
        "outcome": "sent",
        "message_id": "msg-abc",
        "status": "queued",
        "recipient": "u_1",
        "thread_id": "pr-42",
        "code": "",
        "reason": "",
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def refused(code: str, reason: str = "") -> SimpleNamespace:
    return sent(outcome="refused", message_id="", status="", code=code, reason=reason)


class FakeWorker:
    """The native worker's send call, answered from a script."""

    def __init__(self, *answers):
        self.sends = []
        self.answers = list(answers) or [sent()]

    async def send_instance_message_async(self, run_id, metadata, text, to, key, step_key):
        self.sends.append(
            {
                "run_id": run_id,
                "metadata": metadata,
                "text": text,
                "to": to,
                "key": key,
                "step_key": step_key,
            }
        )
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, BaseException):
            raise answer
        return answer


def lease_metadata() -> dict:
    return {
        "project_id": "project",
        "dispatch_mode": "pull",
        "worker_session_id": "session-1",
        "lease_id": "lease-7",
        "traceparent": "00-trace-span-01",
    }


def context(worker) -> AgentContext:
    return AgentContext(
        run_id=RUN_ID,
        agent_name="support",
        worker=worker,
        trace_metadata=lease_metadata(),
    )


@pytest.fixture
def instance_turn():
    token = enter_instance_turn(RUN_ID, "pr-42")
    yield
    current_instance_turn.reset(token)


async def test_ctx_send_returns_the_message_id_queued(instance_turn):
    worker = FakeWorker()

    message = await context(worker).send("hi", to="u_other", key="welcome")

    assert message == SentMessage(message_id="msg-abc", status="queued")
    (request,) = worker.sends
    assert request["run_id"] == RUN_ID
    assert request["text"] == "hi"
    assert request["to"] == "u_other"
    assert request["key"] == "welcome"
    # The run's lease goes with the request; the trace context doesn't.
    assert request["metadata"]["lease_id"] == "lease-7"
    assert "traceparent" not in request["metadata"]


async def test_ctx_send_raises_send_refused_error_and_the_run_carries_on(instance_turn):
    worker = FakeWorker(refused("waiting_limit", SENTENCES["waiting_limit"]), sent())
    ctx = context(worker)

    with pytest.raises(SendRefusedError) as raised:
        await ctx.send("hi")
    # The code catches the refusal and the run goes on to send again.
    message = await ctx.send("hi again")

    error = raised.value
    assert isinstance(error, AgentOutboxError) and isinstance(error, AGNT5Error)
    assert error.reason == "waiting_limit"
    assert error.code == "waiting_limit"
    assert error.retryable is True
    assert str(error) == SENTENCES["waiting_limit"]
    assert message.message_id == "msg-abc"


@pytest.mark.parametrize("code", sorted(SENTENCES))
def test_every_refusal_code_has_its_sentence(code):
    error = SendRefusedError(code)

    assert str(error) == SENTENCES[code]
    assert error.reason == code
    assert error.retryable is (code in {"waiting_limit", "instance_hourly_limit"})


async def test_a_runtime_refusal_keeps_the_runtimes_sentence(instance_turn):
    worker = FakeWorker(refused("instance_hourly_limit", "the runtime's own words"))

    with pytest.raises(SendRefusedError) as raised:
        await context(worker).send("hi")

    assert raised.value.reason == "instance_hourly_limit"
    assert str(raised.value) == "the runtime's own words"


async def test_empty_or_too_large_text_is_refused_before_asking(instance_turn):
    worker = FakeWorker()
    ctx = context(worker)
    limit = 512 * 1024

    with pytest.raises(SendRefusedError) as empty:
        await ctx.send("")
    # Counted as JSON-encoded text: each quote takes two bytes.
    with pytest.raises(SendRefusedError) as large:
        await ctx.send('"' * (limit // 2 + 1))

    assert empty.value.reason == "empty_text"
    assert large.value.reason == "too_large"
    assert worker.sends == []
    # Exactly the limit is accepted.
    await ctx.send("a" * limit)
    assert len(worker.sends) == 1


async def test_ctx_send_outside_an_instance_raises_not_an_instance():
    worker = FakeWorker()

    with pytest.raises(AgentInstancesUnavailableError) as raised:
        await context(worker).send("hi")

    assert raised.value.reason == "not_an_instance"
    assert str(raised.value) == "send is only available in an agent instance's run"
    assert worker.sends == []


async def test_a_runtime_that_says_not_an_instance_raises_not_an_instance(instance_turn):
    worker = FakeWorker(
        refused("not_an_instance", "send is only available in an agent instance's run")
    )

    with pytest.raises(AgentInstancesUnavailableError) as raised:
        await context(worker).send("hi")

    assert raised.value.reason == "not_an_instance"


async def test_ctx_send_on_an_older_runtime_raises_unsupported_runtime(instance_turn):
    worker = FakeWorker(InstanceMessageError("INSTANCE_SEND_NOT_ENABLED", "off", False))

    with pytest.raises(AgentInstancesUnavailableError) as raised:
        await context(worker).send("hi")

    assert raised.value.reason == "unsupported_runtime"


async def test_a_lost_lease_raises_stale_authority(instance_turn):
    worker = FakeWorker(InstanceMessageError("STALE_AUTHORITY", "lease moved", False))

    with pytest.raises(ActivationError) as raised:
        await context(worker).send("hi")

    assert raised.value.code is ActivationErrorCode.STALE_AUTHORITY


class EventRecorder:
    def __init__(self):
        self.events = []

    async def emit_now_async(self, event):
        self.events.append(event)


def tool_context(worker) -> AgentContext:
    ctx = context(worker)
    ctx._emitter = EventRecorder()
    return ctx


async def test_the_preview_send_tool_warns_and_sends_through_ctx_send(instance_turn):
    from agnt5.agent.instance_tools import send_tool

    worker = FakeWorker()
    ctx = tool_context(worker)

    with pytest.warns(DeprecationWarning, match=r"ctx\.send"):
        answer = await send_tool().handler(ctx, text="hi", key="welcome")

    assert answer == {"message_id": "msg-abc"}
    assert [(sent["text"], sent["key"]) for sent in worker.sends] == [("hi", "welcome")]
    assert ctx._emitter.events == [], "nothing is asked on the journal"


async def test_the_preview_send_tool_returns_a_refusals_code_and_sentence(instance_turn):
    from agnt5.agent.instance_tools import send_tool

    ctx = tool_context(FakeWorker(refused("waiting_limit", SENTENCES["waiting_limit"])))

    with pytest.warns(DeprecationWarning):
        answer = await send_tool().handler(ctx, text="hi")

    assert answer == {"error": "waiting_limit", "reason": SENTENCES["waiting_limit"]}


async def test_the_preview_send_tool_falls_back_when_the_runtime_is_older(instance_turn):
    from agnt5.agent.instance_tools import send_tool

    worker = FakeWorker(InstanceMessageError("INSTANCE_SEND_NOT_ENABLED", "off", False))
    ctx = tool_context(worker)

    with pytest.warns(DeprecationWarning):
        answer = await send_tool().handler(ctx, text="hi", key="welcome")

    (event,) = ctx._emitter.events
    assert event.event_type == "instance.message_requested"
    assert event.message_key.startswith("welcome.")
    assert event.content == {"text": "hi"}
    assert answer == {"message_id": f"msg-{RUN_ID}-{event.message_key}"}


def test_sent_message_is_frozen():
    message = SentMessage(message_id="msg-1", status="queued")

    with pytest.raises(Exception):
        message.status = "sending"  # type: ignore[misc]
    assert json.loads(json.dumps({"id": message.message_id})) == {"id": "msg-1"}
