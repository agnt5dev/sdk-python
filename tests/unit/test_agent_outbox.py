"""ctx.send: an agent instance's run sends a message out."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
from types import SimpleNamespace

import pytest
from agnt5._core import InstanceMessageError

from agnt5.activation import (
    ActivationClient,
    ActivationCompletionReceipt,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationFailureReceipt,
    ActivationRecoveryPolicy,
    _reset_current_activation,
    _set_current_activation,
    activation_id,
)
from agnt5.agent import AgentContext, SentMessage
from agnt5.agent.instance_tools import current_instance_turn, enter_instance_turn
from agnt5.agent.outbox import args_hash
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


# One step, one message.


class ReplayTransport:
    """Keeps each completed step's output and replays it on the next begin."""

    def __init__(self):
        self.outputs = {}
        self.begins = []
        self.failed = []

    async def begin(self, request):
        self.begins.append(request)
        aid = activation_id(
            request.project_id,
            request.run_id,
            request.parent_activation_id,
            request.kind,
            request.stable_key,
        )
        if aid in self.outputs:
            return ActivationDecision(
                kind=ActivationDecisionKind.REPLAY,
                activation_id=aid,
                attempt=1,
                accepted_journal_offset=2,
                replay_output=self.outputs[aid],
            )
        return ActivationDecision(
            kind=ActivationDecisionKind.EXECUTE,
            activation_id=aid,
            attempt=1,
            accepted_journal_offset=1,
            fence_token=b"fence",
        )

    async def complete(self, **request):
        self.outputs[request["activation_id"]] = request["output"]
        return ActivationCompletionReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=2,
        )

    async def fail(self, **request):
        self.failed.append(request)
        return ActivationFailureReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=2,
            status="FAILED",
        )


def durable_context(worker, transport) -> AgentContext:
    metadata = lease_metadata()
    metadata.update(
        {
            "durable_activation_v1": "true",
            "component_name": "support",
            "activation_artifact_sha256": base64.b64encode(b"a" * 32).decode(),
            "activation_definition_version": "v1",
        }
    )
    ctx = AgentContext(run_id=RUN_ID, agent_name="support", worker=worker, trace_metadata=metadata)
    ctx._activation_client = ActivationClient(transport)
    return ctx


def in_parent(parent: str):
    return _set_current_activation(
        ActivationDecision(
            kind=ActivationDecisionKind.EXECUTE,
            activation_id=parent,
            attempt=1,
            accepted_journal_offset=1,
        )
    )


def test_the_arguments_hash_is_the_canonical_json_of_text_to_and_key():
    # The runtime hashes the same canonical JSON, so this vector is shared.
    canonical = b'{"key":null,"text":"hi","to":null}'
    assert args_hash("hi", None, None) == hashlib.sha256(canonical).hexdigest()
    assert args_hash("hi", None, None) == (
        "6ee0c1fb0ac60386036e62b3b6ce49542bf2ebb5065cef5ec1ba617196f9d2c3"
    )
    # Non-ASCII text is hashed as UTF-8, not escaped.
    assert (
        args_hash("héllo", "u_1", "k")
        == hashlib.sha256('{"key":"k","text":"héllo","to":"u_1"}'.encode("utf-8")).hexdigest()
    )


async def test_the_step_key_names_the_parent_the_arguments_hash_and_a_count(instance_turn):
    worker = FakeWorker()
    ctx = context(worker)
    token = in_parent("actv1_tool_a")
    try:
        await ctx.send("hi")
    finally:
        _reset_current_activation(token)

    (request,) = worker.sends
    assert request["step_key"] == f"actv1_tool_a/send:{args_hash('hi', None, None)}:0"


async def test_without_a_parent_the_step_key_still_carries_its_slash(instance_turn):
    worker = FakeWorker()

    await context(worker).send("hi")

    (request,) = worker.sends
    assert request["step_key"] == f"/send:{args_hash('hi', None, None)}:0"


async def test_an_empty_recipient_or_key_is_refused_before_asking(instance_turn):
    worker = FakeWorker()
    ctx = context(worker)

    with pytest.raises(SendRefusedError) as no_one:
        await ctx.send("hi", to="")
    with pytest.raises(SendRefusedError) as no_key:
        await ctx.send("hi", key="")

    assert no_one.value.reason == "invalid_recipient"
    assert no_key.value.reason == "invalid_key"
    assert worker.sends == []


async def test_two_sends_with_the_same_key_or_arguments_are_two_messages(instance_turn):
    worker = FakeWorker(
        sent(message_id="msg-1"), sent(message_id="msg-2"), sent(message_id="msg-3")
    )
    ctx = context(worker)

    first = await ctx.send("hi", key="k")
    second = await ctx.send("hi", key="k")
    third = await ctx.send("bye", key="k")

    assert [first.message_id, second.message_id, third.message_id] == ["msg-1", "msg-2", "msg-3"]
    same = args_hash("hi", None, "k")
    assert [request["step_key"] for request in worker.sends] == [
        f"/send:{same}:0",
        f"/send:{same}:1",
        f"/send:{args_hash('bye', None, 'k')}:0",
    ]


async def test_gathered_sends_keep_their_step_keys_on_a_later_attempt(instance_turn):
    # Two different sends run together get keys from their own arguments, so
    # whichever runs first in a later attempt, each gets the key it had.
    first_worker = FakeWorker()
    first_ctx = context(first_worker)
    await asyncio.gather(first_ctx.send("a"), first_ctx.send("b"))
    first_keys = {request["text"]: request["step_key"] for request in first_worker.sends}

    later_worker = FakeWorker()
    ctx = context(later_worker)

    async def late_a():
        await asyncio.sleep(0)
        await ctx.send("a")

    await asyncio.gather(late_a(), ctx.send("b"))
    later_keys = {request["text"]: request["step_key"] for request in later_worker.sends}

    assert [request["text"] for request in later_worker.sends] == ["b", "a"]
    assert later_keys == first_keys


async def test_a_send_step_is_ready_to_retry_never_unknown(instance_turn):
    transport = ReplayTransport()
    worker = FakeWorker()

    message = await durable_context(worker, transport).send("hi", to="u_2", key="k")

    (begin,) = transport.begins
    assert begin.recovery_policy == ActivationRecoveryPolicy.IDEMPOTENT_RETRY
    assert begin.stable_key == f"send:{args_hash('hi', 'u_2', 'k')}:0"
    # The step records the arguments' hash, never the text.
    assert json.loads(begin.input_data) == {
        "args_hash": args_hash("hi", "u_2", "k"),
        "to": "u_2",
        "key": "k",
    }
    assert message.message_id == "msg-abc"


async def test_a_replayed_send_returns_the_recorded_message_and_asks_nothing(instance_turn):
    transport = ReplayTransport()
    first = await durable_context(FakeWorker(), transport).send("hi")

    replay_worker = FakeWorker(sent(message_id="msg-other"))
    replayed = await durable_context(replay_worker, transport).send("hi")

    assert replayed == first
    assert replay_worker.sends == []


async def test_a_replayed_refusal_raises_again(instance_turn):
    transport = ReplayTransport()
    with pytest.raises(SendRefusedError):
        await durable_context(
            FakeWorker(refused("instance_hourly_limit", "limit")), transport
        ).send("hi")

    worker = FakeWorker()
    with pytest.raises(SendRefusedError) as raised:
        await durable_context(worker, transport).send("hi")

    assert raised.value.reason == "instance_hourly_limit"
    assert worker.sends == []


def test_the_preview_send_tool_is_safe_to_retry():
    from agnt5.agent.instance_tools import send_tool

    assert send_tool().recovery_policy == ActivationRecoveryPolicy.IDEMPOTENT_RETRY
