"""Messages an agent instance's run sends out, as ``ctx.send``.

``ctx.send`` asks the runtime to record one message from the run's own
instance, in the run's own thread. It returns the message's id as soon as the
message is recorded and never waits for a delivery: the project's webhook
subscriptions deliver it after. A refusal, such as a limit being reached, is
raised as ``SendRefusedError`` with a stable code, and nothing is recorded.

Each call is one recorded step, safe to retry. Its key holds a hash of what it
sends and counts only the earlier sends with the same hash, so the key doesn't
depend on the order sends run in. The runtime names the message from that key,
so a step retried after a lost worker gets the message it first recorded, and
a replay returns the recorded answer, a refusal included, without asking again.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Literal, Optional

from ..exceptions import (
    ActivationError,
    ActivationErrorCode,
    AgentInstancesUnavailableError,
    AgentOutboxError,
    SendRefusedError,
)

__all__ = ["SentMessage", "args_hash"]

#: The largest text a message holds, counted as its JSON-encoded bytes, so a
#: text of characters that need escaping can't grow past the record limit
#: once stored.
MAX_TEXT_BYTES = 512 * 1024

# The dispatch fields that carry the run's lease to the runtime, which checks
# them before it records anything for the run.
_AUTHORITY_KEYS = (
    "project_id",
    "tenant_id",
    "deployment_id",
    "dispatch_mode",
    "worker_id",
    "worker_session_id",
    "lease_id",
    "lease_attempt",
    "assignment_commit_offset",
    "attempt",
)

# sdk-core's code for a runtime that doesn't offer sends from a run.
_NOT_ENABLED = "INSTANCE_SEND_NOT_ENABLED"

_NOT_AN_INSTANCE_MESSAGE = "send is only available in an agent instance's run"


@dataclass(frozen=True)
class SentMessage:
    """A message ``ctx.send`` recorded."""

    message_id: str
    """The message's id; the same on every retry of the send."""
    status: Literal["queued"]
    """Always ``"queued"``: the send never waits for a delivery."""


def args_hash(text: str, to: Optional[str], key: Optional[str]) -> str:
    """The SHA-256, in hex, of a send's arguments as canonical JSON: sorted
    keys, no spaces, UTF-8, ``None`` as null. The runtime hashes the same
    JSON to check that a step key belongs to the text it sends."""
    canonical = json.dumps(
        {"key": key, "text": text, "to": to},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def text_bytes(text: str) -> int:
    """The size the message limit counts: the text JSON-encoded, without
    its quotes, as the runtime counts it."""
    return len(json.dumps(text, ensure_ascii=False).encode("utf-8")) - 2


def _not_an_instance() -> AgentInstancesUnavailableError:
    return AgentInstancesUnavailableError("not_an_instance", _NOT_AN_INSTANCE_MESSAGE)


def _not_enabled() -> AgentInstancesUnavailableError:
    return AgentInstancesUnavailableError(
        "unsupported_runtime",
        "Sending from an agent instance isn't enabled on the runtime this worker is "
        "connected to: the feature is off there, or the runtime is older than this SDK.",
    )


def _native_error_class() -> Optional[type]:
    try:
        from .._core import InstanceMessageError
    except ImportError:  # pragma: no cover - the extension is always built in a worker
        return None
    return InstanceMessageError


def _failure(error: BaseException) -> Optional[BaseException]:
    """The typed error for a send the native client failed, or ``None`` when
    ``error`` didn't come from it."""
    native = _native_error_class()
    if native is None or not isinstance(error, native) or not error.args:
        return None
    code = str(error.args[0])
    message = str(error.args[1]) if len(error.args) > 1 else str(error)
    retryable = bool(error.args[2]) if len(error.args) > 2 else False
    if code == _NOT_ENABLED:
        return _not_enabled()
    if code == "STALE_AUTHORITY":
        return ActivationError(ActivationErrorCode.STALE_AUTHORITY, message)
    return AgentOutboxError(message, code=code, retryable=retryable)


def _answer(native: Any) -> dict:
    """The JSON shape of the runtime's answer, as a step records it."""
    if native.outcome == "sent":
        return {
            "sent": {
                "message_id": native.message_id,
                "status": native.status,
                "recipient": native.recipient,
                "thread_id": native.thread_id,
            }
        }
    if native.outcome == "refused":
        return {"refused": {"code": native.code, "reason": native.reason}}
    raise AgentOutboxError(
        f"The runtime answered a send with an outcome this SDK doesn't know "
        f"({native.outcome!r}); upgrade the SDK.",
        code="INTERNAL_ERROR",
    )


def _result(answer: dict) -> SentMessage:
    """Turn a recorded answer into the send's result or its error."""
    if "unsupported_runtime" in answer:
        raise _not_enabled()
    refusal = answer.get("refused")
    if refusal is not None:
        if refusal["code"] == "not_an_instance":
            raise _not_an_instance()
        raise SendRefusedError(refusal["code"], refusal.get("reason") or None)
    sent = answer["sent"]
    return SentMessage(message_id=sent["message_id"], status="queued")


class _RunOutbox:
    """Sends from the run's own agent instance, as ``ctx.send``."""

    def __init__(self, ctx: Any) -> None:
        self._ctx = ctx

    def _turn(self) -> Any:
        from .instance_tools import current_instance_turn

        turn = current_instance_turn.get()
        if turn is None or getattr(self._ctx, "_worker", None) is None:
            raise _not_an_instance()
        return turn

    def _metadata(self) -> dict[str, str]:
        trace = getattr(self._ctx, "_trace_metadata", None) or {}
        return {key: str(trace[key]) for key in _AUTHORITY_KEYS if key in trace}

    async def _recorded(self, digest: str, inputs: dict, call: Any) -> dict:
        """Run ``call`` once as a recorded step and return what it recorded.

        ``call`` gets the key the runtime names the message by: the step's
        key under its parent, which is stable across retries and replays.
        """
        step_key = self._ctx.allocate_activation_key("send", digest)
        trace = getattr(self._ctx, "_trace_metadata", None) or {}
        active = getattr(self._ctx, "activation", None)
        parent_id = (
            active.activation_id if active is not None else trace.get("parent_activation_id", "")
        )
        # The parent goes in front, as a timer's key does, so two tool calls
        # that each send the same text are two messages. The slash stays even
        # without a parent: the runtime reads the send's part after it.
        request_key = f"{parent_id}/{step_key}"
        client = getattr(self._ctx, "_activation_client", None)
        if trace.get("durable_activation_v1") != "true" or client is None:
            return await call(request_key)

        from .._serialization import deserialize, serialize
        from ..activation import (
            ActivationKind,
            ActivationRecoveryPolicy,
            activation_request_from_context,
        )

        request = activation_request_from_context(
            self._ctx,
            kind=ActivationKind.STEP,
            stable_key=step_key,
            input_value=inputs,
            # A send is safe to run again: the runtime answers a retried step
            # with the message it first recorded, so a lost worker never
            # leaves an unknown outcome.
            recovery_policy=ActivationRecoveryPolicy.IDEMPOTENT_RETRY,
            display_name="send",
            input_data=inputs,
        )
        started = time.monotonic()
        recorded, _receipt = await client.run(
            request,
            lambda: call(request_key),
            encode_output=serialize,
            decode_output=deserialize,
            latency_ms=lambda: int((time.monotonic() - started) * 1000),
            failure_error_code="SEND_FAILED",
            failure_retryable=True,
            failure_external_outcome_certainty="UNKNOWN",
        )
        return recorded

    async def send(
        self,
        text: str,
        *,
        to: Optional[str] = None,
        key: Optional[str] = None,
    ) -> SentMessage:
        if not isinstance(text, str):
            raise TypeError(f"text must be a string, not {type(text).__name__}")
        turn = self._turn()
        # Checked here too so the caller gets the refusal without a round trip;
        # the runtime checks the same rules, with the same codes. An empty
        # recipient or key would travel as "none" and hash differently from
        # what the runtime sees, so they are refused here.
        if not text:
            raise SendRefusedError("empty_text")
        if text_bytes(text) > MAX_TEXT_BYTES:
            raise SendRefusedError("too_large")
        if to is not None and not to:
            raise SendRefusedError("invalid_recipient")
        if key is not None and not key:
            raise SendRefusedError("invalid_key")
        worker = self._ctx._worker
        digest = args_hash(text, to, key)

        async def call(step_key: str) -> dict:
            try:
                native = await worker.send_instance_message_async(
                    turn.run_id, self._metadata(), text, to, key, step_key
                )
            except Exception as error:
                failure = _failure(error)
                if isinstance(failure, AgentInstancesUnavailableError):
                    # Recorded, so a replay reaches the same answer without
                    # asking a runtime that may since have turned sends on.
                    return {"unsupported_runtime": True}
                if failure is None:
                    raise
                raise failure from error
            return _answer(native)

        # The step records the arguments' hash, never the text: the text lives
        # once, in the message the runtime records.
        recorded = await self._recorded(digest, {"args_hash": digest, "to": to, "key": key}, call)
        return _result(recorded)
