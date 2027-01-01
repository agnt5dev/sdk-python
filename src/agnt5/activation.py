"""Durable activation V1 values, identities, and typed adapter contracts."""

from __future__ import annotations

import ast
import asyncio
import base64
import builtins
import hashlib
import inspect
import json
import logging
import math
import struct
import sys
import time
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, replace
from enum import Enum, IntEnum
from typing import Any, Awaitable, Callable, Iterator, Protocol, TypeVar

from . import _questions, exceptions
from ._serialization import serialize
from .exceptions import (
    ActivationError,
    ActivationErrorCode,
    ApprovalExpiredError,
    ApprovalRejectedError,
    BrokerRefusedError,
    CredentialBrokerError,
    RunCostCapError,
    ToolCannotPauseError,
    ToolPolicyError,
    UnpricedModelError,
    _account_failure,
    _ApprovalPending,
    _fails_the_run,
    _failure_code,
    _is_checkpoint_failure,
    _mark_checkpoint_failure,
    _ModelInputError,
    _RecordedError,
    _RunFailedEarlierError,
)

DURABLE_ACTIVATION_V1 = "durable_activation_v1"
# The runtime keeps a run's step results for resume, so a pause needn't save
# them. Stamped "true" on a dispatch whose session negotiated it.
RESUME_STATE_BY_REFERENCE_V1 = "resume_state_by_reference_v1"
# The runtime records an ordinary step from one write sent after the step
# runs, instead of a begin before it and a completion after. Stamped "true" on
# a dispatch whose session negotiated it; AGNT5_ACTIVATION_WRITES=classic
# stops the worker advertising it.
ACTIVATION_WRITES_V1 = "activation_writes_v1"
# Set to "none" on an assignment whose run had no activation when it was
# assigned. Only the lease holder can add one, so a step this worker hasn't
# written has nothing recorded. A retried or resumed run never has it.
ACTIVATIONS_RECORDED = "activations_recorded"
ACTIVATIONS_RECORDED_NONE = "none"
_IDENTITY_DOMAIN = b"agnt5.activation.identity.v1\0"
_DEFINITION_DOMAIN = b"agnt5.activation.definition.v1\0"
_CHILD_DEFINITION_DOMAIN = b"agnt5.activation.child-definition.v1\0"
_I64_MIN = -(2**63)
_I64_MAX = 2**63 - 1
_U64_MAX = 2**64 - 1
_NATIVE_ACTIVATION_ERROR_PREFIX = "AGNT5_ACTIVATION_ERROR:"
MAX_ACTIVATION_INPUT_BYTES = 64 * 1024

T = TypeVar("T")

_SUSPEND_QUIET_SECONDS = 0.2
# How long a written step runs before its start is recorded on its own, so a
# long step shows as running and a crash from then on spends an attempt.
_LATE_BEGIN_SECONDS = 1.0


class ActivationOrigin(str, Enum):
    """Who asked for an activation: the developer's code, or the model."""

    CODE = "code"
    # A tool call the model proposed, run by the agent loop.
    MODEL = "model"


class _ActivationFrame:
    """One activation counted as in flight, and enclosing the code it runs.

    A frame with no client counts nothing: it only marks the code it
    encloses, such as a tool call the model proposed or a child agent, for
    the code inside to see through ``_enclosing_activations``.
    """

    def __init__(
        self,
        client: ActivationClient | None,
        run_id: str,
        *,
        kind: ActivationKind | None = None,
        origin: ActivationOrigin = ActivationOrigin.CODE,
        step: str = "",
    ) -> None:
        self.client = client
        self.run_id = run_id
        self.kind = kind
        self.origin = origin
        self.step = step
        # The id of a step that can be tried again, and the start of one that
        # is recorded with a write after it ran.
        self.retried = ""
        self.written: _WrittenStep | None = None
        self.closed = False
        self._token: Any = None

    def enter(self) -> None:
        self._token = _enclosing_activations.set((*_enclosing_activations.get(), self))

    def close(self) -> None:
        """End the count. Safe to call twice: a stream closes before its last yield."""

        if self.closed:
            return
        self.closed = True
        try:
            _enclosing_activations.reset(self._token)
        except ValueError:
            # A stream finalized from another task has a different context.
            pass
        if self.client is not None:
            self.client._frame_closed(self)


# The frames the current task is running inside. They cannot settle until the
# current code returns, so a wait for other steps to finish must not count them.
_enclosing_activations: ContextVar[tuple[_ActivationFrame, ...]] = ContextVar(
    "agnt5_enclosing_activations", default=()
)


@contextmanager
def enclosing_frame(
    *,
    kind: ActivationKind,
    origin: ActivationOrigin = ActivationOrigin.CODE,
    step: str = "",
) -> Iterator[_ActivationFrame]:
    """Mark the code inside as running in a ``kind`` call that ``origin``
    asked for. Tasks it starts inherit the mark."""

    frame = _ActivationFrame(None, "", kind=kind, origin=origin, step=step)
    frame.enter()
    try:
        yield frame
    finally:
        frame.close()


def enclosing_child_depth() -> int:
    """How many child agents enclose the calling code."""

    return sum(1 for frame in _enclosing_activations.get() if frame.kind is ActivationKind.CHILD)


def enclosing_model_tool_step() -> tuple[bool, str | None]:
    """Whether the calling code runs inside a tool call the model proposed,
    and the step of the innermost such call (``None`` when it has none)."""

    proposed = [
        frame for frame in _enclosing_activations.get() if frame.origin is ActivationOrigin.MODEL
    ]
    if not proposed:
        return False, None
    return True, proposed[-1].step or None


class UInt64(int):
    """An explicitly unsigned integer for cross-language canonical values."""

    def __new__(cls, value: int) -> "UInt64":
        if isinstance(value, bool) or value < 0 or value > _U64_MAX:
            raise ValueError("UInt64 must be between 0 and 2^64 - 1")
        return int.__new__(cls, value)


class ActivationKind(IntEnum):
    """Stable V1 activation kinds."""

    STEP = 1
    FUNCTION = 2
    AGENT = FUNCTION
    MODEL = 3
    TOOL = 4
    CHILD = 5
    APPROVAL = 6
    TIMER = 7
    EVAL = 8


class ActivationRecoveryPolicy(IntEnum):
    """Stable V1 activation recovery policies."""

    IDEMPOTENT_RETRY = 1
    DURABLE_STEPS = 2
    UNKNOWN_OUTCOME = 3
    COMPENSATE = 4
    FAIL = 5


class ChildJoinPolicy(IntEnum):
    """Whether a delegated child participates in parent terminalization."""

    REQUIRED = 1
    DETACHED = 2


class ActivationDecisionKind(str, Enum):
    """Complete V1 begin-decision surface."""

    EXECUTE = "EXECUTE"
    REPLAY = "REPLAY"
    WAIT = "WAIT"
    CONFLICT = "CONFLICT"
    CANCELLED = "CANCELLED"
    UNKNOWN_OUTCOME = "UNKNOWN_OUTCOME"
    # The runtime's tool policy holds the call for a person's approval; the
    # call never started.
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    # The runtime's tool policy refused the call; ``policy_result`` is what
    # the call returns instead.
    DENIED = "DENIED"


@dataclass(frozen=True)
class ChildActivationLinkage:
    """Immutable logical child identity persisted with activation admission."""

    child_key: str
    child_run_id: str
    child_session_id: str
    child_definition_digest: bytes
    join_policy: ChildJoinPolicy


@dataclass(frozen=True)
class ModelCallBounds:
    """The most one model call can cost, sent on its begin.

    A run with a cost cap reserves this before the call runs, and refuses a
    model call that doesn't send it, since it can't bound what the call
    costs. A runtime without a cap ignores it.
    """

    provider: str
    model: str
    # The output-token limit the call will send; 0 leaves it to the provider.
    max_output_tokens: int
    # UTF-8 bytes of the messages, system prompt and tool schemas sent.
    input_bytes: int


@dataclass(frozen=True)
class ActivationSpendReceipt:
    """The reservation an EXECUTE decision holds for a model call on a
    capped run. The call sends ``max_output_tokens`` to the provider, so it
    can't spend more than was reserved."""

    max_output_tokens: int
    reservation_micros: int


@dataclass(frozen=True)
class BeginActivationRequest:
    project_id: str
    run_id: str
    parent_activation_id: str
    kind: ActivationKind
    stable_key: str
    input_digest: bytes
    definition_digest: bytes
    recovery_policy: ActivationRecoveryPolicy
    worker_session_id: str
    run_authority: bytes
    lease_authority: bytes
    child: ChildActivationLinkage | None = None
    display_name: str = ""
    input_data: bytes = b""
    display_parent_correlation_id: str = ""
    # A TOOL call this worker's tool policy path holds for approval. The
    # runtime then requires approval for it whatever the agent registered,
    # and refuses the begin on a run the policy doesn't decide.
    requires_confirmation: bool = False
    # Set on MODEL begins, so a run with a cost cap can reserve the call.
    model_bounds: ModelCallBounds | None = None

    @property
    def activation_id(self) -> str:
        """The id the runtime gives this activation."""

        return activation_id(
            self.project_id,
            self.run_id,
            self.parent_activation_id,
            self.kind,
            self.stable_key,
        )


@dataclass(frozen=True)
class ActivationDecision:
    kind: ActivationDecisionKind
    activation_id: str
    attempt: int
    accepted_journal_offset: int
    fence_token: bytes = b""
    replay_output: bytes | None = None
    message: str = ""
    request_id: str = ""
    policy_result: bytes | None = None
    policy_reason: str = ""
    # On EXECUTE of a model call on a run with a cost cap.
    spend: ActivationSpendReceipt | None = None
    # On UNKNOWN_OUTCOME: the receipt's code and inline data, such as
    # ``run_cost_cap`` and the cap, spend and reservation it names, or the
    # code and error an earlier attempt recorded when the work itself failed.
    error_code: str = ""
    error_data: bytes | None = None


@dataclass(frozen=True)
class ApprovalWaitReceipt:
    """The runtime's receipt for a committed approval wait."""

    wait_id: str
    accepted_journal_offset: int
    replayed: bool = False


@dataclass(frozen=True)
class ActivationCompletionReceipt:
    activation_id: str
    attempt: int
    accepted_journal_offset: int
    replayed: bool = False


@dataclass(frozen=True)
class ActivationFailureReceipt:
    activation_id: str
    attempt: int
    accepted_journal_offset: int
    status: str
    replayed: bool = False


class ActivationWriteOutcome(str, Enum):
    """What the runtime did with one step write."""

    # The write's records are durable.
    WRITTEN = "WRITTEN"
    # An earlier delivery of the same write is durable; nothing new was written.
    REPLAYED = "REPLAYED"
    # The step already had a recorded state, so nothing was written;
    # ``decision`` is what a begin would answer.
    DECIDED = "DECIDED"
    # The runtime refused the write and wrote nothing.
    REFUSED = "REFUSED"
    # An earlier write of the same run wasn't written, so this one wasn't tried.
    # sdk-core's queue sends it again; it never reaches Python.
    NOT_ATTEMPTED = "NOT_ATTEMPTED"
    # The outcome is unknown. sdk-core's queue sends the same write again
    # until it settles, or fails it as an unknown outcome.
    RETRY = "RETRY"
    # The runtime doesn't take step writes: record the step with the classic
    # calls. ``maybe_written`` says whether an earlier send may have landed.
    UNSUPPORTED = "UNSUPPORTED"
    UNSPECIFIED = "UNSPECIFIED"


@dataclass(frozen=True)
class ActivationWriteCompletion:
    """A step's result, carried by its write."""

    output: bytes
    usage: ActivationUsage
    evidence: tuple[ActivationEvidence, ...] = ()


@dataclass(frozen=True)
class ActivationWriteFailure:
    """A step's error, carried by its write."""

    error_code: str
    error_data: bytes
    retryable: bool
    latency_ms: int = 0
    evidence: tuple[ActivationEvidence, ...] = ()
    usage: ActivationUsage | None = None


@dataclass(frozen=True)
class ActivationWrite:
    """One step attempt the worker ran, recorded without a begin before it.

    With no outcome it records the step as started: the late begin of a step
    still running.
    """

    request: BeginActivationRequest
    attempt: int
    started_at_ms: int
    completed: ActivationWriteCompletion | None = None
    failed: ActivationWriteFailure | None = None


@dataclass(frozen=True)
class ActivationWriteResult:
    outcome: ActivationWriteOutcome
    activation_id: str = ""
    attempt: int = 0
    accepted_journal_offset: int = 0
    # The step's status after the write, such as RETRY_READY.
    status: str = ""
    # The attempt's fence, on a write with no outcome that started the step.
    fence_token: bytes = b""
    # On DECIDED: what a begin would answer. An EXECUTE carries no fence.
    decision: ActivationDecision | None = None
    # On REFUSED: the ActivationErrorCode value the runtime gave.
    error_code: str = ""
    message: str = ""
    # On UNSUPPORTED: an earlier send got RETRY, no answer or a timeout, so it
    # may have been written. A step whose start was recorded then asks the
    # classic begin, which replays a landed write, instead of settling under
    # its start's fence.
    maybe_written: bool = False


def uses_activation_writes(metadata: dict[str, str] | None) -> bool:
    """Whether this dispatch may record ordinary steps with one write each.

    The session negotiated durable activations and step writes, and the
    runtime assigned the run with nothing recorded. Anything else, such as a
    retried or resumed run or an older runtime, keeps the classic calls.
    """

    metadata = metadata or {}
    return (
        metadata.get(DURABLE_ACTIVATION_V1) == "true"
        and metadata.get(ACTIVATION_WRITES_V1) == "true"
        and metadata.get(ACTIVATIONS_RECORDED) == ACTIVATIONS_RECORDED_NONE
    )


def step_write_eligible(request: BeginActivationRequest) -> bool:
    """Whether the runtime takes a write for this activation: an ordinary
    step whose rerun is safe. Tools, model calls, children, approvals and
    timers keep the classic calls."""

    return (
        request.kind == ActivationKind.STEP
        and request.recovery_policy
        in (ActivationRecoveryPolicy.DURABLE_STEPS, ActivationRecoveryPolicy.IDEMPOTENT_RETRY)
        and request.child is None
        and not request.requires_confirmation
        and request.model_bounds is None
    )


class StepWrites:
    """One invocation's step-write bookkeeping.

    Without a begin before a step, nothing on the runtime stops a second run
    of the same step identity while this invocation still believes it has
    recorded nothing, so the invocation remembers which attempts it ran.
    """

    def __init__(self) -> None:
        self._stopped = False
        # The attempt the runtime last left ready to retry, per activation.
        self._retrying: dict[str, int] = {}
        # The attempt this invocation last ran each step as, and whether it
        # is still running.
        self._claimed: dict[str, tuple[int, bool]] = {}

    @property
    def active(self) -> bool:
        return not self._stopped

    def stop(self) -> None:
        """Use the classic calls for the rest of the invocation: an answer
        said the worker no longer knows what the run has recorded."""

        self._stopped = True

    def claim(self, activation_id: str) -> tuple[int, bool, bool]:
        """Claim the attempt a write of the step records: 1, or one past an
        attempt the runtime left ready to retry.

        Returns ``(attempt, claimed, running)``. It refuses when this
        invocation already ran that attempt, or is running it; ``running``
        says which.
        """

        attempt = self._retrying.get(activation_id, 0) + 1
        claim = self._claimed.get(activation_id)
        if claim is not None and claim[0] >= attempt:
            return claim[0], False, claim[1]
        self._claimed[activation_id] = (attempt, True)
        return attempt, True, False

    def finish(self, activation_id: str) -> None:
        claim = self._claimed.get(activation_id)
        if claim is not None:
            self._claimed[activation_id] = (claim[0], False)

    def record_retry(self, activation_id: str, attempt: int) -> None:
        self._retrying[activation_id] = attempt


@dataclass(frozen=True)
class ActivationExecution:
    """Authority exposed to user code while one activation is executing."""

    activation_id: str
    attempt: int
    idempotency_key: str


@dataclass(frozen=True)
class ActivationUsage:
    """Bounded accounting committed with an accepted activation."""

    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    provider: str = ""
    model: str = ""
    cached_tokens: int = 0
    web_search_requests: int = 0


@dataclass(frozen=True)
class ActivationEvidence:
    """Bounded immutable evidence committed with a terminal activation."""

    evidence_type: str
    payload: bytes
    sha256: bytes

    @classmethod
    def inline(cls, evidence_type: str, payload: bytes) -> "ActivationEvidence":
        return cls(
            evidence_type=evidence_type,
            payload=bytes(payload),
            sha256=hashlib.sha256(payload).digest(),
        )


_current_activation: ContextVar[ActivationExecution | None] = ContextVar(
    "agnt5_current_activation",
    default=None,
)
_activation_ordinals: ContextVar[dict[str, int] | None] = ContextVar(
    "agnt5_activation_ordinals", default=None
)


def next_activation_ordinal(namespace: str) -> int | None:
    """Allocate inside this parent attempt, even through a captured outer context."""
    sequences = _activation_ordinals.get()
    if sequences is None:
        return None
    ordinal = sequences.get(namespace, 0)
    sequences[namespace] = ordinal + 1
    return ordinal


@dataclass
class InnerFailure:
    """A step inside an activation that failed in its current try."""

    error: BaseException
    run_again: Callable[[], None]
    # The body went on from it: a step called after it finished.
    acted_on: bool = False


@dataclass
class Enclosing:
    """The activation that work begun now is inside, during one try of it."""

    activation_id: str
    # Its own id, or the first one of a step that runs again under a new key,
    # so the steps inside it keep theirs.
    identity: str
    # An earlier attempt ran it too, perhaps on an earlier SDK version.
    interrupted: bool
    failures: dict[str, InnerFailure] = field(default_factory=dict)

    def failed(self, error: BaseException) -> None:
        """Let the next try run the steps again that made this one fail.

        A failure the body went on from stays, or the next try could take
        another way through the body and repeat what the first one did. The
        one that ended the try runs again in any case.
        """
        ended_by = set(_first_failures(error, {id(f.error) for f in self.failures.values()}))
        for failure in self.failures.values():
            if not failure.acted_on or id(failure.error) in ended_by:
                failure.run_again()


def _first_failures(
    error: BaseException | None, known: set[int], seen: set[int] | None = None
) -> Iterator[int]:
    """The known errors that ``error`` is, holds or was raised from. It looks
    no further than each: one raised while handling another is the later."""

    seen = set() if seen is None else seen
    if error is None or id(error) in seen:
        return
    seen.add(id(error))
    if id(error) in known:
        yield id(error)
        return
    # Exception groups, by shape: Python 3.10 has no such class.
    held = getattr(error, "exceptions", None)
    if isinstance(held, (tuple, list)):
        for one in held:
            if isinstance(one, BaseException):
                yield from _first_failures(one, known, seen)
    yield from _first_failures(error.__cause__ or error.__context__, known, seen)


_enclosing: ContextVar[Enclosing | None] = ContextVar("agnt5_enclosing", default=None)


def current_enclosing() -> Enclosing | None:
    return _enclosing.get()


def current_activation() -> ActivationExecution | None:
    """Return the active durable unit for downstream idempotency propagation."""

    return _current_activation.get()


_display_parent_correlation_id: ContextVar[str] = ContextVar(
    "agnt5_display_parent_correlation_id",
    default="",
)


def current_display_parent_correlation_id() -> str:
    """Return the reader-only parent describing where this work is shown.

    Agent iterations are journal events rather than admitted activations, so
    they cannot be a durable parent. This carries the iteration a model, tool
    or delegated agent call was issued from, for display only.
    """

    return _display_parent_correlation_id.get()


@contextmanager
def display_parent_scope(correlation_id: str) -> Iterator[None]:
    """Describe activations begun in this scope as shown under ``correlation_id``."""

    token = _display_parent_correlation_id.set(correlation_id or "")
    try:
        yield
    finally:
        _display_parent_correlation_id.reset(token)


def _set_current_activation(
    decision: ActivationDecision,
    *,
    identity: str = "",
    interrupted: bool | None = None,
    again: bool = False,
    retried: bool = False,
) -> tuple[Token, ...]:
    activation_token = _current_activation.set(
        ActivationExecution(
            activation_id=decision.activation_id,
            attempt=decision.attempt,
            idempotency_key=f"agnt5:{decision.activation_id}",
        )
    )
    if interrupted is None:
        outer = _enclosing.get()
        interrupted = decision.attempt > 1 or (outer is not None and outer.interrupted)
    enclosing = Enclosing(decision.activation_id, identity or decision.activation_id, interrupted)
    # The admitted activation now owns the work nested inside it, so a tool's
    # own model call hangs off the tool rather than the iteration that
    # described this activation.
    return (
        activation_token,
        _display_parent_correlation_id.set(""),
        _activation_ordinals.set({}),
        _enclosing.set(enclosing),
        _questions.enter(enclosing.identity, again=again, retried=retried, resumed=interrupted),
    )


def _reset_current_activation(token: tuple[Token, ...]) -> None:
    activation_token, display_parent_token, ordinals_token, enclosing_token, questions_token = token
    _enclosing.reset(enclosing_token)
    _activation_ordinals.reset(ordinals_token)
    _questions.leave(questions_token)
    _display_parent_correlation_id.reset(display_parent_token)
    _current_activation.reset(activation_token)


@dataclass(frozen=True)
class Earlier:
    """The result a piece of work had before, under another identity."""

    result: Any


class ActivationTransport(Protocol):
    """Coarse native boundary used by language-local workflow code."""

    async def begin(self, request: BeginActivationRequest) -> ActivationDecision: ...

    async def find_step(self, project_id: str, run_id: str, step_key: str) -> bool: ...

    async def complete(
        self,
        *,
        project_id: str,
        run_id: str,
        activation_id: str,
        attempt: int,
        fence_token: bytes,
        output: bytes,
        output_digest: bytes,
        usage: ActivationUsage,
        evidence: tuple[ActivationEvidence, ...],
    ) -> ActivationCompletionReceipt: ...

    async def fail(
        self,
        *,
        project_id: str,
        run_id: str,
        activation_id: str,
        attempt: int,
        fence_token: bytes,
        error_code: str,
        error_data: bytes,
        retryable: bool,
        external_outcome_certainty: str,
        evidence: tuple[ActivationEvidence, ...],
        latency_ms: int = 0,
        usage: ActivationUsage | None = None,
    ) -> ActivationFailureReceipt: ...


def _native_activation_error(error: Exception) -> ActivationError:
    if isinstance(error, ActivationError):
        return error
    message = str(error)
    marker = message.find(_NATIVE_ACTIVATION_ERROR_PREFIX)
    if marker >= 0:
        try:
            detail = json.loads(message[marker + len(_NATIVE_ACTIVATION_ERROR_PREFIX) :])
            try:
                code = ActivationErrorCode(detail.get("code", ""))
            except ValueError:
                code = ActivationErrorCode.UNKNOWN_OUTCOME
            return ActivationError(
                code,
                detail.get("message") or message,
                activation_id=detail.get("activationId") or "",
                attempt=int(detail.get("attempt") or 0),
            )
        except (TypeError, ValueError, json.JSONDecodeError):
            pass
    return ActivationError(ActivationErrorCode.UNKNOWN_OUTCOME, message)


def _decision_from_native(response: Any) -> ActivationDecision:
    spend_max_output_tokens = getattr(response, "spend_max_output_tokens", None)
    error_data = getattr(response, "error_data", None)
    return ActivationDecision(
        kind=ActivationDecisionKind(response.kind),
        activation_id=response.activation_id,
        attempt=int(response.attempt),
        accepted_journal_offset=int(response.accepted_journal_offset),
        fence_token=bytes(response.fence_token),
        replay_output=(
            bytes(response.replay_output) if response.replay_output is not None else None
        ),
        message=response.message,
        request_id=getattr(response, "request_id", "") or "",
        policy_result=(
            bytes(response.policy_result)
            if getattr(response, "policy_result", None) is not None
            else None
        ),
        policy_reason=getattr(response, "policy_reason", "") or "",
        spend=(
            ActivationSpendReceipt(
                max_output_tokens=int(spend_max_output_tokens),
                reservation_micros=int(getattr(response, "spend_reservation_micros", 0) or 0),
            )
            if spend_max_output_tokens is not None
            else None
        ),
        error_code=getattr(response, "error_code", "") or "",
        error_data=bytes(error_data) if error_data is not None else None,
    )


def _native_usage(usage: ActivationUsage) -> tuple[int, int, float, int, str, str, int, int]:
    return (
        int(usage.tokens_in),
        int(usage.tokens_out),
        float(usage.cost_usd),
        int(usage.latency_ms),
        usage.provider,
        usage.model,
        int(usage.cached_tokens),
        int(usage.web_search_requests),
    )


def _native_evidence(
    evidence: tuple[ActivationEvidence, ...],
) -> list[tuple[str, list[int], list[int]]]:
    return [(item.evidence_type, list(item.payload), list(item.sha256)) for item in evidence]


class NativeActivationTransport:
    """Typed Python adapter over the feature-gated PyO3 activation client."""

    def __init__(self, native_client: Any, endpoint: str | None = None) -> None:
        self._native_client = native_client
        self._endpoint = endpoint
        self._lookups: Any = None
        self._connecting = asyncio.Lock()

    async def find_step(self, project_id: str, run_id: str, step_key: str) -> bool:
        """Whether a step with this key finished in the run, whatever its parent."""

        async with self._connecting:
            if self._lookups is None:
                from .checkpoint import CheckpointClient

                lookups = CheckpointClient(self._endpoint)
                await lookups.connect()
                self._lookups = lookups
            lookups = self._lookups
        try:
            return await lookups.get_memoized_step(project_id, run_id, step_key) is not None
        except Exception:
            # Its connection doesn't take up a renewed certificate, so the next
            # try makes a new one, unless another lookup already did.
            if self._lookups is lookups:
                self._lookups = None
            raise

    async def write(self, write: ActivationWrite) -> ActivationWriteResult:
        """Record one step through the worker's shared write queue."""

        request = write.request
        extra: dict[str, Any] = {}
        if write.completed is not None:
            completed = write.completed
            extra["completed"] = (
                list(completed.output),
                list(hashlib.sha256(completed.output).digest()),
                _native_usage(completed.usage),
                _native_evidence(completed.evidence),
            )
        if write.failed is not None:
            failed = write.failed
            extra["failed"] = (
                failed.error_code,
                list(failed.error_data),
                failed.retryable,
                int(failed.latency_ms),
                _native_evidence(failed.evidence),
                _native_usage(failed.usage) if failed.usage is not None else None,
            )
        try:
            response = await self._native_client.write_activation(
                request.project_id,
                request.run_id,
                request.parent_activation_id,
                int(request.kind),
                request.stable_key,
                list(request.input_digest),
                list(request.definition_digest),
                int(request.recovery_policy),
                request.worker_session_id,
                list(request.run_authority),
                list(request.lease_authority),
                request.display_name,
                list(request.input_data),
                request.display_parent_correlation_id,
                int(write.attempt),
                int(write.started_at_ms),
                **extra,
            )
        except Exception as error:
            raise _native_activation_error(error) from error
        try:
            outcome = ActivationWriteOutcome(response.outcome)
        except ValueError:
            outcome = ActivationWriteOutcome.UNSPECIFIED
        native_decision = getattr(response, "decision", None)
        return ActivationWriteResult(
            outcome=outcome,
            activation_id=response.activation_id,
            attempt=int(response.attempt),
            accepted_journal_offset=int(response.accepted_journal_offset),
            status=response.status,
            fence_token=bytes(response.fence_token),
            decision=(
                _decision_from_native(native_decision) if native_decision is not None else None
            ),
            error_code=response.error_code,
            message=response.message,
            maybe_written=bool(getattr(response, "maybe_written", False)),
        )

    async def begin(self, request: BeginActivationRequest) -> ActivationDecision:
        # Bounds go by keyword and only on model calls, so every other begin
        # calls the native client exactly as before.
        extra: dict[str, Any] = {}
        if request.model_bounds is not None:
            bounds = request.model_bounds
            extra["model_bounds"] = (
                bounds.provider,
                bounds.model,
                int(bounds.max_output_tokens),
                int(bounds.input_bytes),
            )
        try:
            response = await self._native_client.begin_activation(
                request.project_id,
                request.run_id,
                request.parent_activation_id,
                int(request.kind),
                request.stable_key,
                list(request.input_digest),
                list(request.definition_digest),
                int(request.recovery_policy),
                request.worker_session_id,
                list(request.run_authority),
                list(request.lease_authority),
                (
                    (
                        request.child.child_key,
                        request.child.child_run_id,
                        request.child.child_session_id,
                        list(request.child.child_definition_digest),
                        int(request.child.join_policy),
                    )
                    if request.child is not None
                    else None
                ),
                request.display_name,
                list(request.input_data),
                request.display_parent_correlation_id,
                request.requires_confirmation,
                **extra,
            )
        except Exception as error:
            raise _native_activation_error(error) from error
        return _decision_from_native(response)

    async def commit_approval_wait(
        self,
        *,
        project_id: str,
        run_id: str,
        worker_session_id: str,
        run_authority: bytes,
        lease_authority: bytes,
        request_ids: tuple[str, ...],
    ) -> ApprovalWaitReceipt:
        try:
            response = await self._native_client.commit_approval_wait(
                project_id,
                run_id,
                worker_session_id,
                list(run_authority),
                list(lease_authority),
                list(request_ids),
            )
        except Exception as error:
            raise _native_activation_error(error) from error
        return ApprovalWaitReceipt(
            wait_id=response.wait_id,
            accepted_journal_offset=int(response.accepted_journal_offset),
            replayed=bool(response.replayed),
        )

    async def complete(
        self,
        *,
        project_id: str,
        run_id: str,
        activation_id: str,
        attempt: int,
        fence_token: bytes,
        output: bytes,
        output_digest: bytes,
        usage: ActivationUsage,
        evidence: tuple[ActivationEvidence, ...],
    ) -> ActivationCompletionReceipt:
        try:
            response = await self._native_client.complete_activation(
                project_id,
                run_id,
                activation_id,
                attempt,
                list(fence_token),
                list(output),
                list(output_digest),
                usage.tokens_in,
                usage.tokens_out,
                usage.cost_usd,
                usage.latency_ms,
                usage.provider,
                usage.model,
                usage.cached_tokens,
                [(item.evidence_type, list(item.payload), list(item.sha256)) for item in evidence],
                usage.web_search_requests,
            )
        except Exception as error:
            raise _native_activation_error(error) from error
        return ActivationCompletionReceipt(
            activation_id=response.activation_id,
            attempt=int(response.attempt),
            accepted_journal_offset=int(response.accepted_journal_offset),
            replayed=bool(response.replayed),
        )

    async def fail(
        self,
        *,
        project_id: str,
        run_id: str,
        activation_id: str,
        attempt: int,
        fence_token: bytes,
        error_code: str,
        error_data: bytes,
        retryable: bool,
        external_outcome_certainty: str,
        evidence: tuple[ActivationEvidence, ...],
        latency_ms: int = 0,
        usage: ActivationUsage | None = None,
    ) -> ActivationFailureReceipt:
        # Usage goes by keyword and only when a failed model call has it, so
        # every other failure calls the native client exactly as before.
        extra: dict[str, Any] = {}
        if usage is not None:
            extra["usage"] = _native_usage(usage)
        try:
            response = await self._native_client.fail_activation(
                project_id,
                run_id,
                activation_id,
                attempt,
                list(fence_token),
                error_code,
                list(error_data),
                retryable,
                external_outcome_certainty,
                [(item.evidence_type, list(item.payload), list(item.sha256)) for item in evidence],
                latency_ms,
                **extra,
            )
        except Exception as error:
            raise _native_activation_error(error) from error
        return ActivationFailureReceipt(
            activation_id=response.activation_id,
            attempt=int(response.attempt),
            accepted_journal_offset=int(response.accepted_journal_offset),
            status=response.status,
            replayed=bool(response.replayed),
        )


@dataclass(frozen=True)
class ActivationDefinition:
    artifact_sha256: bytes
    component_name: str
    definition_version: str
    canonical_config: bytes

    @property
    def digest(self) -> bytes:
        return activation_definition_digest(
            self.artifact_sha256,
            self.component_name,
            self.definition_version,
            self.canonical_config,
        )


#: The error code of a call whose error failed the run rather than the call,
#: such as a tool that needs a person where the run cannot pause.
RUN_FATAL_ERROR_CODE = "RUN_FATAL"


@dataclass(frozen=True)
class _RunSpec:
    """How one ``ActivationClient.run`` call runs, records and replays its work."""

    execute: Callable[[], Awaitable[Any]]
    encode_output: Callable[[Any], bytes]
    decode_output: Callable[[bytes], Any]
    latency_ms: Callable[[], int]
    on_admitted: Callable[[ActivationDecision], None] | None
    on_completed: Callable[[ActivationDecision, Any], None] | None
    on_failed: Callable[[ActivationDecision, ActivationFailureReceipt, Exception], None] | None
    failure_error_code: str
    failure_retryable: bool
    max_attempts: int | None
    retry_delay: Callable[[int], Awaitable[None]] | None
    failure_external_outcome_certainty: str
    completion_usage: Callable[[Any], ActivationUsage] | None
    completion_evidence: Callable[[Any], tuple[ActivationEvidence, ...]] | None
    failure_evidence: Callable[[Exception], tuple[ActivationEvidence, ...]] | None
    failure_usage: Callable[[Exception], ActivationUsage | None] | None
    failure_is_result: bool
    failure_is_raised_again: bool
    pauses: int

    def try_number(self, attempt: int) -> int:
        """Which try of the work an attempt is. One that ended because the run
        paused goes on in the next."""

        return max(1, attempt - self.pauses)


@dataclass(frozen=True)
class _BodyOutcome:
    """What one run of the work produced: its result, or its own error."""

    result: Any = None
    error: Exception | None = None


@dataclass(frozen=True)
class _Finished:
    result: Any
    receipt: ActivationCompletionReceipt


@dataclass(frozen=True)
class _Retry:
    pass


@dataclass(frozen=True)
class _Fallback:
    """A written step the classic calls take over.

    ``ran`` is what the body produced as attempt ``ran_attempt``. It is
    recorded instead of running the body again only when the begin admits
    that same attempt; ``decision`` is acted on in place of a begin.
    """

    ran: _BodyOutcome | None
    decision: ActivationDecision | None
    ran_attempt: int = 0


class _WrittenStep:
    """A step running under a write, before its outcome is written.

    A step still running after ``_LATE_BEGIN_SECONDS`` has its start recorded
    on its own, so it shows as running. Its outcome is written once that write
    is answered, keeping the run's writes in order. It is written even when
    recording the start failed: the outcome's write records both.
    """

    def __init__(
        self,
        client: ActivationClient,
        request: BeginActivationRequest,
        activation_id: str,
        attempt: int,
        started_at_ms: int,
        step_writes: StepWrites,
    ) -> None:
        self.client = client
        self.request = request
        self.activation_id = activation_id
        self.attempt = attempt
        self.started_at_ms = started_at_ms
        self.step_writes = step_writes
        # The late begin's receipt, when it recorded the step as started
        # under this attempt.
        self.started: ActivationWriteResult | None = None
        # A classic begin taken because a child needed the step active and
        # the late begin didn't make it so.
        self.admitted: ActivationDecision | None = None
        # The runtime answered the late begin with a decision, or takes no
        # writes: the step goes to the classic calls.
        self.goes_classic = False
        self._now = asyncio.Event()
        self._sending = False
        self._begin_lock = asyncio.Lock()
        self._task = asyncio.get_running_loop().create_task(self._late_begin())

    async def _late_begin(self) -> None:
        try:
            await asyncio.wait_for(self._now.wait(), _LATE_BEGIN_SECONDS)
        except asyncio.TimeoutError:
            pass
        self._sending = True
        try:
            result = await self.client._submit_write(
                ActivationWrite(self.request, self.attempt, self.started_at_ms)
            )
        except Exception as error:
            # The outcome's write still goes and settles the step either way.
            logging.getLogger(__name__).debug(
                "late begin of activation %s was not recorded: %s", self.activation_id, error
            )
            return
        if (
            result.outcome in (ActivationWriteOutcome.WRITTEN, ActivationWriteOutcome.REPLAYED)
            and result.fence_token
            and result.attempt == self.attempt
        ):
            self.started = result
            return
        if result.outcome in (ActivationWriteOutcome.DECIDED, ActivationWriteOutcome.UNSUPPORTED):
            # The step had a recorded state this worker didn't know about, or
            # the runtime takes no writes: steps that start from now on, in
            # this body or alongside it, use the classic calls, and so does
            # this step. A refusal or an error is this start's alone, and the
            # outcome's write still goes.
            self.goes_classic = True
            self.step_writes.stop()

    @property
    def recorded(self) -> bool:
        """Whether the runtime is known to have the step's start."""

        return self.started is not None or self.admitted is not None

    async def record_start_now(self) -> None:
        """Record the step as started before a child begins under it, or a
        question inside it pauses the run.

        The runtime starts a child only under an active parent, so the late
        begin goes now and is waited for. If it didn't record the start
        (UNSUPPORTED, DECIDED, REFUSED or an error), the step is begun the
        classic way before the child. If that begin fails too, its error is
        raised and the child never begins: the runtime may not have the parent
        as active. A classic begin that doesn't answer EXECUTE isn't kept: the
        child's begin goes ahead and the runtime decides it, and the step's own
        outcome gets the same decision later.
        """

        self._now.set()
        await asyncio.wait([self._task])
        if self.started is not None:
            return
        async with self._begin_lock:
            if self.admitted is not None:
                return
            decision = await self.client.begin(self.request)
            if decision.kind is ActivationDecisionKind.EXECUTE:
                self.admitted = decision

    async def stop(self, *, wait: bool) -> None:
        """End the late begin: drop it if it hasn't been sent, or wait for
        its answer if it has and the outcome's write follows."""

        if not self._sending or not wait:
            self._task.cancel()
        await asyncio.wait([self._task])


@contextmanager
def _recording_failure_of(user_error: BaseException | None) -> Iterator[None]:
    """Chain an error raised while recording ``user_error`` to it, if any.

    The work's error is recorded after the body returns, outside any
    ``except`` block, so Python would not chain an error raised while
    recording it, such as an unreachable runtime, and whoever reads the
    traceback would lose the work's own error.
    """

    try:
        yield
    except BaseException as error:
        if user_error is not None:
            _chain_context(error, user_error)
        raise


def _chain_context(error: BaseException, cause: BaseException) -> None:
    """Make ``cause`` the context at the end of ``error``'s context chain,
    where Python would have put it had ``error`` been raised while
    ``cause`` was being handled."""

    seen = {id(error)}
    last = error
    while last.__context__ is not None:
        if last.__context__ is cause or id(last.__context__) in seen:
            return
        last = last.__context__
        seen.add(id(last))
    if last is not cause:
        last.__context__ = cause


# The written step whose body the current code runs in, so a child begun
# inside it can first record the step as started.
_written_step: ContextVar[_WrittenStep | None] = ContextVar("agnt5_written_step", default=None)


# As sdk-core's activation calls: six tries, each wait 100 ms longer.
_LOOKUP_ATTEMPTS = 6
_LOOKUP_RETRY_SECONDS = 0.1


class ActivationClient:
    """Fail-closed activation operations over an injected native transport."""

    def __init__(self, transport: ActivationTransport) -> None:
        self._transport = transport
        # Worker sessions the runtime said don't take step writes, with what
        # it said. Their steps use the classic calls. A session that
        # registers again gets a new id, so step writes come back on once the
        # runtime offers them to it.
        self._writes_off: dict[str, str] = {}
        self._in_flight: dict[str, int] = {}
        self._settled_waiters: dict[str, set[asyncio.Future[None]]] = {}
        self._pausing: dict[str, list[_ActivationFrame]] = {}

    def open_frame(self, run_id: str) -> _ActivationFrame:
        """Count one activation a suspension of this run must not strand.

        Suspending releases the run lease, and a step running under a released
        lease can never finish, so durable waits read this count before they
        give up the lease.
        """

        frame = _ActivationFrame(self, run_id)
        self._in_flight[run_id] = self._in_flight.get(run_id, 0) + 1
        frame.enter()
        return frame

    @contextmanager
    def track(self, run_id: str) -> Iterator[_ActivationFrame]:
        frame = self.open_frame(run_id)
        try:
            yield frame
        finally:
            frame.close()

    def _frame_closed(self, frame: _ActivationFrame) -> None:
        run_id = frame.run_id
        remaining = self._in_flight[run_id] - 1
        if remaining:
            self._in_flight[run_id] = remaining
        else:
            del self._in_flight[run_id]
        self._wake(run_id)

    def _wake(self, run_id: str) -> None:
        for waiter in self._settled_waiters.pop(run_id, ()):
            if not waiter.done():
                waiter.set_result(None)

    def in_flight(self, run_id: str) -> int:
        """Activations of this run currently tracked on this worker."""

        return self._in_flight.get(run_id, 0)

    def others_in_flight(self, run_id: str) -> int:
        """Activations that can still finish while the calling code waits.

        Excludes the frames the caller runs inside, and frames blocked on a pause
        in another branch: neither settles until a wait returns.
        """

        return self.in_flight(run_id) - len(self._blocked(run_id))

    def _around(self, run_id: str) -> list[_ActivationFrame]:
        """The open frames of this run that the caller runs inside."""

        return [
            frame
            for frame in _enclosing_activations.get()
            if frame.client is self and frame.run_id == run_id and not frame.closed
        ]

    def _blocked(self, run_id: str) -> set[_ActivationFrame]:
        pausing = (frame for frame in self._pausing.get(run_id, ()) if not frame.closed)
        return {*self._around(run_id), *pausing}

    async def record_starts(self, run_id: str) -> None:
        """Record the start of every step around a question, before it is asked.

        The runtime has to know that the question is inside a step, or it could
        give the run to a worker that mixes up its answers. So when a start
        can't be recorded this raises an error that ends the attempt: no step
        records it as its outcome, and no agent gives it to its model.
        """

        for frame in self._around(run_id):
            if frame.written is None:
                continue
            try:
                await frame.written.record_start_now()
            except ActivationError:
                raise
            except Exception as error:
                raise ActivationError(
                    ActivationErrorCode.UNKNOWN_OUTCOME,
                    f"a step couldn't be recorded, so its question wasn't asked: {error}",
                ) from error
            if not frame.written.recorded:
                raise ActivationError(
                    ActivationErrorCode.UNKNOWN_OUTCOME,
                    "the runtime didn't start a step, so its question wasn't asked",
                    activation_id=frame.written.activation_id,
                    attempt=frame.written.attempt,
                )

    async def attempts_ended_by_pause(self, run_id: str) -> list[str]:
        """The steps with tries whose attempt ends when the run pauses now.

        A step without a recorded start isn't one of them: it runs as the same
        attempt again.
        """

        ended = []
        for frame in self._blocked(run_id):
            if frame.written is not None:
                await frame.written.stop(wait=True)
            if frame.retried and (frame.written is None or frame.written.recorded):
                ended.append(frame.retried)
        return sorted(ended)

    async def drain(self, run_id: str) -> None:
        """Wait until nothing that can still finish is in flight.

        The caller's frames count as blocked for every other branch too, so two
        branches pausing together wait for running work and not for each other.
        """

        frames = [
            frame
            for frame in _enclosing_activations.get()
            if frame.client is self and frame.run_id == run_id
        ]
        pausing = self._pausing.setdefault(run_id, [])
        pausing.extend(frames)
        self._wake(run_id)
        quiet = False
        try:
            while True:
                if self.others_in_flight(run_id) > 0:
                    quiet = False
                    await self.wait_for_settled(run_id)
                elif quiet:
                    return
                else:
                    # A branch moving from one step to its next is briefly at zero.
                    quiet = True
                    await asyncio.sleep(_SUSPEND_QUIET_SECONDS)
        finally:
            for frame in frames:
                pausing.remove(frame)
            if not pausing and self._pausing.get(run_id) is pausing:
                del self._pausing[run_id]
            self._wake(run_id)

    async def wait_for_settled(self, run_id: str, timeout: float | None = None) -> None:
        """Return when a tracked activation of this run ends, or at the timeout."""

        waiter = asyncio.get_running_loop().create_future()
        waiters = self._settled_waiters.setdefault(run_id, set())
        waiters.add(waiter)
        try:
            await asyncio.wait_for(waiter, timeout)
        except asyncio.TimeoutError:
            pass
        finally:
            waiters.discard(waiter)
            if not waiters and self._settled_waiters.get(run_id) is waiters:
                del self._settled_waiters[run_id]

    async def find_step(self, project_id: str, run_id: str, step_key: str) -> bool:
        """Whether a step with this key finished in the run, whatever its parent.

        Tries as often as sdk-core tries the other activation calls. A lookup
        that still fails raises: taking it for "not found" could run a finished
        step again.
        """

        for attempt in range(_LOOKUP_ATTEMPTS):
            try:
                return await self._transport.find_step(project_id, run_id, step_key)
            except Exception as error:
                if attempt + 1 == _LOOKUP_ATTEMPTS:
                    raise ActivationError(
                        ActivationErrorCode.UNKNOWN_OUTCOME,
                        f"couldn't look up whether step {step_key!r} finished: {error}",
                    ) from error
                await asyncio.sleep(_LOOKUP_RETRY_SECONDS * (attempt + 1))
        raise AssertionError("unreachable")

    async def begin(self, request: BeginActivationRequest) -> ActivationDecision:
        """Admit one activation and validate the runtime-owned identity."""

        expected_id = activation_id(
            request.project_id,
            request.run_id,
            request.parent_activation_id,
            request.kind,
            request.stable_key,
        )
        if request.kind == ActivationKind.CHILD:
            # A child starts only under an active parent. A step recorded by
            # one write after it runs isn't active yet, so it records its
            # start first.
            written = _written_step.get()
            if written is not None and written.activation_id == request.parent_activation_id:
                await written.record_start_now()
        # Reads of durable state that no change carried reach the journal
        # before this activation does, so a later attempt reads the same.
        from .state import keep_pending_reads

        try:
            await keep_pending_reads(request.run_id)
        except Exception as error:
            # The work never started, so this is not its failure. An agent
            # that took it for a tool's error would tell the model the tool
            # failed, and a later attempt would run the tool.
            _mark_checkpoint_failure(error)
            raise
        decision = await self._transport.begin(request)
        if decision.activation_id != expected_id:
            raise ActivationError(
                ActivationErrorCode.UNKNOWN_OUTCOME,
                f"runtime returned activation ID {decision.activation_id!r}, expected {expected_id!r}",
                activation_id=decision.activation_id,
                attempt=decision.attempt,
            )
        if decision.kind is ActivationDecisionKind.EXECUTE and (
            decision.attempt <= 0 or not decision.fence_token
        ):
            raise ActivationError(
                ActivationErrorCode.UNKNOWN_OUTCOME,
                "EXECUTE receipt is missing fenced authority",
                activation_id=decision.activation_id,
                attempt=decision.attempt,
            )
        if decision.kind is ActivationDecisionKind.APPROVAL_REQUIRED and not decision.request_id:
            raise ActivationError(
                ActivationErrorCode.UNKNOWN_OUTCOME,
                "APPROVAL_REQUIRED receipt is missing its request id",
                activation_id=decision.activation_id,
                attempt=decision.attempt,
            )
        if decision.kind is ActivationDecisionKind.DENIED and decision.policy_result is None:
            raise ActivationError(
                ActivationErrorCode.UNKNOWN_OUTCOME,
                "DENIED receipt is missing its result",
                activation_id=decision.activation_id,
                attempt=decision.attempt,
            )
        return decision

    async def commit_approval_wait(
        self,
        *,
        project_id: str,
        run_id: str,
        worker_session_id: str,
        run_authority: bytes,
        lease_authority: bytes,
        request_ids: tuple[str, ...],
    ) -> ApprovalWaitReceipt:
        """Commit the wait for the requests this attempt got.

        The runtime writes the requests and the run's pause and releases the
        lease, so the attempt must end afterwards without writing anything
        else. A repeat of the same ids replays the first commit.
        """

        if not request_ids:
            raise ValueError("an approval wait needs at least one request")
        commit = getattr(self._transport, "commit_approval_wait", None)
        if commit is None:
            raise ActivationError(
                ActivationErrorCode.UNKNOWN_OUTCOME,
                "activation transport cannot commit approval waits",
            )
        receipt = await commit(
            project_id=project_id,
            run_id=run_id,
            worker_session_id=worker_session_id,
            run_authority=run_authority,
            lease_authority=lease_authority,
            request_ids=tuple(request_ids),
        )
        if not receipt.wait_id:
            raise ActivationError(
                ActivationErrorCode.UNKNOWN_OUTCOME,
                "runtime returned an approval wait without its id",
            )
        return receipt

    async def complete(
        self,
        request: BeginActivationRequest,
        decision: ActivationDecision,
        *,
        output: bytes,
        usage: ActivationUsage,
        evidence: tuple[ActivationEvidence, ...] = (),
    ) -> ActivationCompletionReceipt:
        """Commit one fenced completion and validate the returned authority."""

        receipt = await self._transport.complete(
            project_id=request.project_id,
            run_id=request.run_id,
            activation_id=decision.activation_id,
            attempt=decision.attempt,
            fence_token=decision.fence_token,
            output=output,
            output_digest=hashlib.sha256(output).digest(),
            usage=usage,
            evidence=evidence,
        )
        if receipt.activation_id != decision.activation_id or receipt.attempt != decision.attempt:
            raise ActivationError(
                ActivationErrorCode.UNKNOWN_OUTCOME,
                "runtime returned a completion receipt for different activation authority",
                activation_id=decision.activation_id,
                attempt=decision.attempt,
            )
        return receipt

    async def fail(
        self,
        request: BeginActivationRequest,
        decision: ActivationDecision,
        *,
        error_code: str,
        error_data: bytes,
        retryable: bool,
        external_outcome_certainty: str = "UNKNOWN",
        evidence: tuple[ActivationEvidence, ...] = (),
        latency_ms: int = 0,
        usage: ActivationUsage | None = None,
    ) -> ActivationFailureReceipt:
        """Commit one fenced failure and validate the returned authority.

        ``usage`` is what a failed model call billed, when the provider
        reported it, so a run's cost cap counts it; None otherwise.
        """

        receipt = await self._transport.fail(
            project_id=request.project_id,
            run_id=request.run_id,
            activation_id=decision.activation_id,
            attempt=decision.attempt,
            fence_token=decision.fence_token,
            error_code=error_code,
            error_data=error_data,
            retryable=retryable,
            external_outcome_certainty=external_outcome_certainty,
            evidence=evidence,
            latency_ms=latency_ms,
            usage=usage,
        )
        if receipt.activation_id != decision.activation_id or receipt.attempt != decision.attempt:
            raise ActivationError(
                ActivationErrorCode.UNKNOWN_OUTCOME,
                "runtime returned a failure receipt for different activation authority",
                activation_id=decision.activation_id,
                attempt=decision.attempt,
            )
        return receipt

    async def run(
        self,
        request: BeginActivationRequest,
        execute: Callable[[], Awaitable[T]],
        *,
        encode_output: Callable[[T], bytes],
        decode_output: Callable[[bytes], T],
        latency_ms: Callable[[], int],
        on_admitted: Callable[[ActivationDecision], None] | None = None,
        on_completed: Callable[
            [ActivationDecision, ActivationDecision | ActivationCompletionReceipt], None
        ]
        | None = None,
        on_failed: Callable[[ActivationDecision, ActivationFailureReceipt, Exception], None]
        | None = None,
        failure_error_code: str = "STEP_FAILED",
        failure_retryable: bool = False,
        max_attempts: int | None = None,
        retry_delay: Callable[[int], Awaitable[None]] | None = None,
        failure_external_outcome_certainty: str = "UNKNOWN",
        completion_usage: Callable[[T], ActivationUsage] | None = None,
        completion_evidence: Callable[[T], tuple[ActivationEvidence, ...]] | None = None,
        failure_evidence: Callable[[Exception], tuple[ActivationEvidence, ...]] | None = None,
        failure_usage: Callable[[Exception], ActivationUsage | None] | None = None,
        failure_is_result: bool = False,
        failure_is_raised_again: bool = False,
        step_writes: StepWrites | None = None,
        before_execute: Callable[[ActivationDecision], Awaitable[Earlier | None]] | None = None,
        on_failure_replayed: Callable[[], None] | None = None,
        on_skipped: Callable[[int | None], None] | None = None,
        pauses: int = 0,
    ) -> tuple[T, ActivationDecision | ActivationCompletionReceipt]:
        """Execute or replay one activation, returning only after durable acceptance.

        ``failure_is_result`` is for a caller that handles the failure and
        carries on, such as an agent handing a tool's error to the model. The
        failure is then recorded as final whatever the recovery policy, and a
        replay raises it again instead of running the work a second time, so
        the caller acts on the same error both times.

        ``failure_is_raised_again`` is for work that code can call and catch
        the error of, such as a tool or a step. A replay of a failure recorded as final
        raises the class of error the first run raised, so the caller's
        ``except`` catches it again. The record then names that class.

        ``step_writes`` is the invocation's step-write bookkeeping, when its
        dispatch may record ordinary steps with one write each (see
        :func:`uses_activation_writes`). An eligible step then runs first and
        is recorded by one write after it; anything the write can't settle
        goes back to the classic calls. When the runtime then admits another
        attempt than the one the body ran as, the body runs again and
        ``on_admitted`` is called again for that attempt, so a caller that
        keeps state per admission replaces the earlier one.

        ``before_execute`` is called once, when the runtime admits work it has
        no result for. It can raise, which leaves the work unstarted and
        records no failure, or return the result the work had earlier, which
        is then recorded without running the work.

        ``on_failure_replayed`` is called before the error of a failure an
        earlier attempt recorded is raised again.

        ``on_skipped`` is called when the work isn't run because it ended
        before, with the attempt it ended as, or None when that isn't known.

        ``pauses`` is how many earlier attempts ended because the run paused.
        They aren't among the ``max_attempts``.
        """

        if max_attempts is not None and max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        spec = _RunSpec(
            execute=execute,
            encode_output=encode_output,
            decode_output=decode_output,
            latency_ms=latency_ms,
            on_admitted=on_admitted,
            on_completed=on_completed,
            on_failed=on_failed,
            failure_error_code=failure_error_code,
            failure_retryable=failure_retryable,
            max_attempts=max_attempts,
            retry_delay=retry_delay,
            failure_external_outcome_certainty=failure_external_outcome_certainty,
            completion_usage=completion_usage,
            completion_evidence=completion_evidence,
            failure_evidence=failure_evidence,
            failure_usage=failure_usage,
            failure_is_result=failure_is_result,
            failure_is_raised_again=failure_is_raised_again,
            pauses=pauses,
        )
        with self.track(request.run_id) as frame:
            if max_attempts is not None and max_attempts > 1:
                frame.retried = request.activation_id
            # A body that already ran under a write the runtime didn't take,
            # recorded with the classic calls instead of running again, and
            # the attempt it ran as.
            ran: _BodyOutcome | None = None
            ran_attempt = 0
            # A decision to act on instead of beginning the step.
            pending: ActivationDecision | None = None
            # on_admitted was already called for this step.
            admitted = False
            while True:
                if ran is None and pending is None and self._writes_apply(step_writes, request):
                    assert step_writes is not None
                    written = await self._run_written(request, spec, step_writes, frame)
                    if isinstance(written, _Finished):
                        return written.result, written.receipt
                    if isinstance(written, _Retry):
                        continue
                    if isinstance(written, _Fallback):
                        ran, pending, admitted = written.ran, written.decision, True
                        ran_attempt = written.ran_attempt
                decision = pending if pending is not None else await self.begin(request)
                pending = None
                if decision.kind is ActivationDecisionKind.REPLAY:
                    if decision.replay_output is None:
                        raise ActivationError(
                            ActivationErrorCode.UNKNOWN_OUTCOME,
                            "REPLAY receipt is missing its canonical output",
                            activation_id=decision.activation_id,
                            attempt=decision.attempt,
                        )
                    if on_skipped is not None and not admitted:
                        on_skipped(decision.attempt)
                    if on_admitted is not None and not admitted:
                        on_admitted(decision)
                    result = decode_output(decision.replay_output)
                    if on_completed is not None:
                        on_completed(decision, decision)
                    return result, decision
                if decision.kind is ActivationDecisionKind.DENIED:
                    raise policy_denial(request, decision)
                if decision.kind is ActivationDecisionKind.APPROVAL_REQUIRED:
                    # The call never started: nothing to complete or fail.
                    raise _ApprovalPending((decision.request_id,), tool=request.display_name)
                # Any call can record a failure that failed the run, such as
                # an outage it won't retry: a replay fails the run again.
                run_failure = _recorded_run_failure(request, decision)
                if run_failure is not None:
                    raise run_failure
                if failure_is_result or failure_is_raised_again:
                    recorded = _recorded_failure(decision, failure_error_code)
                    if recorded is not None:
                        if on_skipped is not None and not admitted:
                            on_skipped(decision.attempt)
                        if on_failure_replayed is not None:
                            on_failure_replayed()
                        raise recorded if failure_is_result else _first_error(decision, recorded)
                if decision.kind is not ActivationDecisionKind.EXECUTE:
                    raise _decision_error(decision)
                if ran is not None and decision.attempt != ran_attempt:
                    # The runtime admits another attempt than the one the body
                    # ran as, so an earlier send may have recorded that one
                    # (a failure left to retry, say). The body runs again as
                    # the admitted attempt, an ordinary retry.
                    ran = None
                    admitted = False
                if before_execute is not None and ran is None:
                    earlier = await before_execute(decision)
                    before_execute = None
                    if earlier is not None:
                        if on_skipped is not None:
                            on_skipped(None)
                        ran = _BodyOutcome(result=earlier.result)
                        ran_attempt = decision.attempt
                if on_admitted is not None and not admitted:
                    on_admitted(decision)
                admitted = False

                if ran is not None:
                    # The body already ran: record what it produced under the
                    # attempt the runtime admitted, without running it again.
                    outcome, ran = ran, None
                else:
                    outcome = await self._execute(request, execute)
                if outcome.error is not None:
                    user_error = outcome.error
                    with _recording_failure_of(user_error):
                        failure = self._failure(spec, user_error, decision.attempt)
                        receipt = await self.fail(
                            request,
                            decision,
                            error_code=failure.error_code,
                            error_data=failure.error_data,
                            retryable=failure.retryable,
                            external_outcome_certainty=failure_external_outcome_certainty,
                            evidence=failure.evidence,
                            latency_ms=failure.latency_ms,
                            usage=failure.usage,
                        )
                        if on_failed is not None:
                            on_failed(decision, receipt, user_error)
                    if (
                        max_attempts is not None
                        and failure.retryable
                        and receipt.status.upper() == "RETRY_READY"
                    ):
                        if retry_delay is not None:
                            await retry_delay(spec.try_number(decision.attempt))
                        continue
                    raise user_error

                result = outcome.result
                completion = self._completion(spec, result)
                receipt = await self.complete(
                    request,
                    decision,
                    output=completion.output,
                    usage=completion.usage,
                    evidence=completion.evidence,
                )
                if on_completed is not None:
                    on_completed(decision, receipt)
                return result, receipt

    def _writes_apply(
        self, step_writes: StepWrites | None, request: BeginActivationRequest
    ) -> bool:
        return (
            step_writes is not None
            and step_writes.active
            and self.writes_available
            and request.worker_session_id not in self._writes_off
            and step_write_eligible(request)
        )

    @property
    def writes_available(self) -> bool:
        """Whether the transport can write steps."""

        return hasattr(self._transport, "write")

    def writes_off_for(self, worker_session_id: str) -> bool:
        """Whether the runtime said this worker session's steps can't be
        written."""

        return worker_session_id in self._writes_off

    def _turn_writes_off(
        self, request: BeginActivationRequest, result: ActivationWriteResult
    ) -> None:
        # sdk-core's write queue warns once when it turns a session's writes
        # off, and logs each DECIDED answer at info, so Python logs neither.
        self._writes_off.setdefault(request.worker_session_id, result.message)

    async def _execute(
        self, request: BeginActivationRequest, execute: Callable[[], Awaitable[Any]]
    ) -> _BodyOutcome:
        """Run the work once. Its own error is returned to be recorded; one
        that ends the activation without recording it is raised."""

        from ._core_metrics import business_timing

        try:
            with business_timing(request.run_id):
                return _BodyOutcome(result=await execute())
        except Exception as user_error:
            if type(user_error).__name__ in {
                "ActivationError",
                "_ApprovalPending",
                "WaitingForUserInputException",
                "DurableSleepSuspension",
                "SuspensionRequestedException",
            }:
                raise
            enclosing = _enclosing.get()
            # Not every activation is current while it runs, so this one may
            # belong to the work outside it.
            if (
                enclosing is not None
                and enclosing.failures
                and enclosing.activation_id
                == activation_id(
                    request.project_id,
                    request.run_id,
                    request.parent_activation_id,
                    request.kind,
                    request.stable_key,
                )
            ):
                enclosing.failed(user_error)
            return _BodyOutcome(error=user_error)

    def _failure(
        self, spec: _RunSpec, user_error: Exception, attempt: int
    ) -> ActivationWriteFailure:
        """How a failed attempt is recorded, whichever call records it."""

        # A failure to record durable state, such as an outage while a nested
        # call begins, isn't the work's own error.
        checkpoint_failure = _is_checkpoint_failure(user_error)
        retryable = (
            spec.failure_retryable
            # The caller acts on this failure, so it must not be replaced by a
            # later attempt's outcome. A checkpoint failure fails the run
            # instead, so nobody acted on it, and the work's own policy decides.
            and (not spec.failure_is_result or checkpoint_failure)
            # These fail the same way on every attempt: a tool that can't
            # pause where it was called, where a retry would also run the
            # model and the earlier tools again to get there; content a model
            # refused before any provider call; a call a cost cap refused.
            and not isinstance(
                user_error,
                (
                    ToolCannotPauseError,
                    _ModelInputError,
                    RunCostCapError,
                    UnpricedModelError,
                    # A replay of work that failed the run fails the same way
                    # on every attempt.
                    _RunFailedEarlierError,
                ),
            )
            and (spec.max_attempts is None or spec.try_number(attempt) < spec.max_attempts)
        )
        recorded = failure_error_data(user_error)
        if spec.failure_is_raised_again:
            recorded.update(_class_data(user_error))
        error_data = json.dumps(
            recorded,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        # An error that fails the run, not the call, is recorded under its own
        # code: a replay then fails the run again, instead of handing it to the
        # caller as the call's result. Any call records an outage it won't
        # retry, or a replay of a run failure, this way: a caller that is
        # retried replays it as a run failure and settles, instead of reading
        # an unknown outcome that leaves its own record open and runs it again
        # on every attempt.
        run_fatal = (
            (checkpoint_failure and not retryable)
            or isinstance(user_error, _RunFailedEarlierError)
            or (spec.failure_is_result and _fails_the_run(user_error))
        )
        failed_latency_ms = spec.latency_ms()
        usage = spec.failure_usage(user_error) if spec.failure_usage is not None else None
        if usage is not None:
            usage = replace(usage, latency_ms=failed_latency_ms)
        return ActivationWriteFailure(
            error_code=RUN_FATAL_ERROR_CODE if run_fatal else spec.failure_error_code,
            error_data=error_data,
            retryable=retryable,
            latency_ms=failed_latency_ms,
            evidence=(
                spec.failure_evidence(user_error) if spec.failure_evidence is not None else ()
            ),
            usage=usage,
        )

    def _completion(self, spec: _RunSpec, result: Any) -> ActivationWriteCompletion:
        usage = (
            spec.completion_usage(result)
            if spec.completion_usage is not None
            else ActivationUsage()
        )
        return ActivationWriteCompletion(
            output=spec.encode_output(result),
            usage=replace(usage, latency_ms=spec.latency_ms()),
            evidence=(
                spec.completion_evidence(result) if spec.completion_evidence is not None else ()
            ),
        )

    async def _submit_write(self, write: ActivationWrite) -> ActivationWriteResult:
        """Send one write. sdk-core's queue resends it until the runtime
        decides it, so what comes back is the runtime's answer."""

        transport_write = getattr(self._transport, "write", None)
        if transport_write is None:
            return ActivationWriteResult(
                outcome=ActivationWriteOutcome.UNSUPPORTED,
                message="the activation transport does not write steps",
            )
        off = self._writes_off.get(write.request.worker_session_id)
        if off is not None:
            return ActivationWriteResult(outcome=ActivationWriteOutcome.UNSUPPORTED, message=off)
        # Reads of durable state that no change carried reach the journal
        # before the step's records do, as they do before a begin.
        from .state import keep_pending_reads

        try:
            await keep_pending_reads(write.request.run_id)
        except Exception as error:
            _mark_checkpoint_failure(error)
            raise
        result = await transport_write(write)
        if result.outcome is ActivationWriteOutcome.UNSUPPORTED:
            self._turn_writes_off(write.request, result)
        return result

    async def _run_written(
        self,
        request: BeginActivationRequest,
        spec: _RunSpec,
        step_writes: StepWrites,
        frame: _ActivationFrame,
    ) -> _Finished | _Retry | _Fallback | None:
        """Run an ordinary step first and record it with one write.

        The run was assigned with nothing recorded and this worker is its only
        writer, so a step it hasn't written has nothing recorded and needs no
        begin. The runtime still decides the write against the journal: when
        the step does have a recorded state, it writes nothing and answers what
        a begin would, and the step goes on with the classic calls. Returns
        None when this invocation already ran the step, so the classic begin
        replays what was recorded.
        """

        expected_id = activation_id(
            request.project_id,
            request.run_id,
            request.parent_activation_id,
            request.kind,
            request.stable_key,
        )
        attempt, claimed, running = step_writes.claim(expected_id)
        if not claimed:
            if running:
                # A begin for a step active under this worker answers EXECUTE
                # with the same fence, which would run the body twice at once,
                # so this second run is refused as contended instead.
                raise ActivationError(
                    ActivationErrorCode.CONTENDED,
                    f"activation is already executing in attempt {attempt}",
                    activation_id=expected_id,
                    attempt=attempt,
                )
            return None
        try:
            # The step counts as admitted under the attempt it runs as, as an
            # EXECUTE would make it, so nested work parents to it.
            admitted = ActivationDecision(
                kind=ActivationDecisionKind.EXECUTE,
                activation_id=expected_id,
                attempt=attempt,
                accepted_journal_offset=0,
            )
            if spec.on_admitted is not None:
                spec.on_admitted(admitted)
            started_at_ms = int(time.time() * 1000)
            step = _WrittenStep(self, request, expected_id, attempt, started_at_ms, step_writes)
            token = _written_step.set(step)
            frame.written = step
            try:
                outcome = await self._execute(request, spec.execute)
            except BaseException:
                await step.stop(wait=False)
                raise
            finally:
                _written_step.reset(token)
                frame.written = None
            await step.stop(wait=True)

            if step.admitted is not None:
                # A child needed the step active and the late begin didn't
                # record its start, so the step was begun the classic way
                # mid-run.
                return _Fallback(outcome, step.admitted, attempt)
            if step.goes_classic:
                # An outcome write would get the late begin's answer again:
                # the classic begin decides this step.
                return _Fallback(outcome, None, attempt)
            failure: ActivationWriteFailure | None = None
            if outcome.error is not None:
                failure = self._failure(spec, outcome.error, attempt)
                write = ActivationWrite(request, attempt, started_at_ms, failed=failure)
            else:
                write = ActivationWrite(
                    request,
                    attempt,
                    started_at_ms,
                    completed=self._completion(spec, outcome.result),
                )
            with _recording_failure_of(outcome.error):
                written = await self._submit_write(write)

            if written.outcome is ActivationWriteOutcome.UNSUPPORTED:
                step_writes.stop()
                if step.started is not None and not written.maybe_written:
                    # The late begin made the step active under this attempt
                    # and the outcome's write recorded nothing, so a begin
                    # would answer EXECUTE with that start's fence: settle it
                    # under that fence without asking. When the write may
                    # have landed, the step may be settled already, and the
                    # runtime takes a second settlement only as an exact
                    # resend; this one's latency differs, so it would be
                    # refused. The classic begin replays it instead.
                    return _Fallback(
                        outcome,
                        ActivationDecision(
                            kind=ActivationDecisionKind.EXECUTE,
                            activation_id=expected_id,
                            attempt=attempt,
                            accepted_journal_offset=step.started.accepted_journal_offset,
                            fence_token=step.started.fence_token,
                        ),
                        attempt,
                    )
                # The classic begin decides; the guard in run() reuses the
                # body's outcome only for the attempt that ran.
                return _Fallback(outcome, None, attempt)
            if written.outcome in (
                ActivationWriteOutcome.WRITTEN,
                ActivationWriteOutcome.REPLAYED,
            ):
                if (
                    written.activation_id and written.activation_id != expected_id
                ) or written.attempt != attempt:
                    raise ActivationError(
                        ActivationErrorCode.UNKNOWN_OUTCOME,
                        "runtime returned a step write receipt for different activation authority",
                        activation_id=written.activation_id,
                        attempt=written.attempt,
                    )
                replayed = written.outcome is ActivationWriteOutcome.REPLAYED
                if outcome.error is not None:
                    assert failure is not None
                    failed = ActivationFailureReceipt(
                        activation_id=expected_id,
                        attempt=attempt,
                        accepted_journal_offset=written.accepted_journal_offset,
                        status=written.status,
                        replayed=replayed,
                    )
                    if spec.on_failed is not None:
                        spec.on_failed(admitted, failed, outcome.error)
                    if (
                        spec.max_attempts is not None
                        and failure.retryable
                        and written.status.upper() == "RETRY_READY"
                    ):
                        # The next attempt writes attempt + 1.
                        step_writes.record_retry(expected_id, attempt)
                        if spec.retry_delay is not None:
                            await spec.retry_delay(spec.try_number(attempt))
                        return _Retry()
                    raise outcome.error
                completed = ActivationCompletionReceipt(
                    activation_id=expected_id,
                    attempt=attempt,
                    accepted_journal_offset=written.accepted_journal_offset,
                    replayed=replayed,
                )
                if spec.on_completed is not None:
                    spec.on_completed(admitted, completed)
                return _Finished(outcome.result, completed)
            if written.outcome is ActivationWriteOutcome.DECIDED:
                # The step had a recorded state this worker didn't know about,
                # so it no longer knows what the run has recorded.
                step_writes.stop()
                decision = written.decision
                if decision is None or decision.activation_id != expected_id:
                    raise ActivationError(
                        ActivationErrorCode.UNKNOWN_OUTCOME,
                        "runtime decided a step write without a decision for its activation",
                        activation_id=expected_id,
                        attempt=attempt,
                    )
                if decision.kind is ActivationDecisionKind.EXECUTE:
                    # Nothing is recorded for the attempt that ran: begin the
                    # step, and record what the body already produced if the
                    # begin admits that attempt.
                    return _Fallback(outcome, None, attempt)
                # REPLAY returns what was recorded; anything else raises what
                # a begin's answer would.
                return _Fallback(None, decision)
            if written.outcome is ActivationWriteOutcome.REFUSED:
                try:
                    code = ActivationErrorCode(written.error_code)
                except ValueError:
                    code = ActivationErrorCode.UNKNOWN_OUTCOME
                raise ActivationError(
                    code,
                    written.message or "runtime refused the step write",
                    activation_id=written.activation_id or expected_id,
                    attempt=written.attempt or attempt,
                )
            raise ActivationError(
                ActivationErrorCode.UNKNOWN_OUTCOME,
                f"runtime returned an unexpected step write outcome {written.outcome.value}",
                activation_id=expected_id,
                attempt=attempt,
            )
        finally:
            step_writes.finish(expected_id)


def activation_request_from_context(
    context: Any,
    *,
    kind: ActivationKind,
    stable_key: str,
    input_value: Any,
    recovery_policy: ActivationRecoveryPolicy,
    definition_digest: bytes | None = None,
    child: ChildActivationLinkage | None = None,
    display_name: str = "",
    input_data: Any = None,
    requires_confirmation: bool = False,
    model_bounds: ModelCallBounds | None = None,
) -> BeginActivationRequest:
    """Build one journal-bound request from negotiated worker context authority."""

    metadata = dict(getattr(context, "_trace_metadata", None) or {})
    project_id = metadata.get("project_id") or metadata.get("tenant_id") or ""
    run_id = getattr(context, "run_id", "")
    worker_session_id = metadata.get("worker_session_id") or metadata.get("worker_id") or ""
    run_authority = metadata.get("run_authority") or run_id
    lease_authority = metadata.get("lease_authority") or metadata.get("lease_id") or ""
    definition_version = metadata.get("activation_definition_version") or ""
    component_name = (
        metadata.get("component_name")
        or getattr(context, "component_name", None)
        or getattr(context, "_agent_name", None)
        or ""
    )
    if not all(
        (
            project_id,
            run_id,
            worker_session_id,
            run_authority,
            lease_authority,
            component_name,
            definition_version,
        )
    ):
        raise ActivationError(
            ActivationErrorCode.DURABILITY_UNAVAILABLE,
            "durable activation requires project, run, worker-session, run, lease, component, and definition authority",
        )
    canonical_config = metadata.get("activation_definition_config", '["object",[]]').encode("utf-8")
    active = current_activation()
    return BeginActivationRequest(
        project_id=project_id,
        run_id=run_id,
        parent_activation_id=(
            active.activation_id if active is not None else metadata.get("parent_activation_id", "")
        ),
        kind=kind,
        stable_key=stable_key,
        input_digest=hashlib.sha256(canonical_activation_value(input_value)).digest(),
        definition_digest=(
            bytes(definition_digest)
            if definition_digest is not None
            else activation_definition_digest(
                decode_sha256(metadata.get("activation_artifact_sha256", "")),
                component_name,
                definition_version,
                canonical_config,
            )
        ),
        recovery_policy=recovery_policy,
        worker_session_id=worker_session_id,
        run_authority=run_authority.encode("utf-8"),
        lease_authority=lease_authority.encode("utf-8"),
        child=child,
        display_name=display_name,
        input_data=encode_activation_input(input_data),
        display_parent_correlation_id=current_display_parent_correlation_id(),
        requires_confirmation=requires_confirmation,
        model_bounds=model_bounds,
    )


def child_activation_request_from_context(
    context: Any,
    *,
    child_name: str,
    stable_key: str,
    input_value: Any,
    join_policy: ChildJoinPolicy = ChildJoinPolicy.REQUIRED,
    display_name: str = "",
    input_data: Any = None,
) -> BeginActivationRequest:
    """Build one deterministic delegated-child request from parent authority."""

    if not child_name.strip() or not stable_key.strip():
        raise ActivationError(
            ActivationErrorCode.INVALID_ARGUMENT,
            "child_name and stable_key are required",
        )
    base = activation_request_from_context(
        context,
        kind=ActivationKind.CHILD,
        stable_key=stable_key,
        input_value=input_value,
        recovery_policy=ActivationRecoveryPolicy.DURABLE_STEPS,
        display_name=display_name,
        input_data=input_data,
    )
    child_definition_digest = hashlib.sha256(
        _CHILD_DEFINITION_DOMAIN
        + _frame(base.definition_digest)
        + _frame(child_name.encode("utf-8"))
    ).digest()
    logical_id = activation_id(
        base.project_id,
        base.run_id,
        base.parent_activation_id,
        ActivationKind.CHILD,
        stable_key,
    )
    suffix = logical_id.removeprefix("actv1_")
    metadata = dict(getattr(context, "_trace_metadata", None) or {})
    linkage = ChildActivationLinkage(
        child_key=stable_key,
        child_run_id=f"child_{suffix}",
        child_session_id=metadata.get("session_id") or f"session_{suffix}",
        child_definition_digest=child_definition_digest,
        join_policy=join_policy,
    )
    return replace(base, definition_digest=child_definition_digest, child=linkage)


def encode_activation_input(value: Any) -> bytes:
    """Encode the display-oriented input payload journaled with an activation.

    The payload is informational (the digest carries identity), so it is
    serialized loosely and bounded to keep journal records small.
    """

    if value is None:
        return b""
    try:
        encoded = serialize(value)
    except (TypeError, ValueError):
        encoded = json.dumps({"repr": repr(value)}, ensure_ascii=False).encode("utf-8")
    if len(encoded) <= MAX_ACTIVATION_INPUT_BYTES:
        return encoded
    return json.dumps(
        {"truncated": True, "bytes": len(encoded)},
        separators=(",", ":"),
    ).encode("utf-8")


def canonical_activation_value(value: Any) -> bytes:
    """Encode one value using the frozen tagged canonical V1 representation."""

    encoded = _canonical_value(value)
    return json.dumps(encoded, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def activation_definition_digest(
    artifact_sha256: bytes,
    component_name: str,
    definition_version: str,
    canonical_config: bytes,
) -> bytes:
    """Compute the frozen definition digest for one deployed component."""

    if len(artifact_sha256) != 32:
        raise ActivationError(
            ActivationErrorCode.INVALID_ARGUMENT,
            "activation artifact SHA-256 must contain exactly 32 bytes",
        )
    try:
        config = json.loads(canonical_config)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ActivationError(
            ActivationErrorCode.INVALID_ARGUMENT,
            "activation definition config is not valid canonical JSON",
        ) from error
    if json.dumps(config, ensure_ascii=False, separators=(",", ":")).encode() != canonical_config:
        raise ActivationError(
            ActivationErrorCode.INVALID_ARGUMENT,
            "activation definition config is not canonically encoded",
        )
    framed = b"".join(
        _frame(part)
        for part in (
            artifact_sha256,
            component_name.encode("utf-8"),
            definition_version.encode("utf-8"),
            DURABLE_ACTIVATION_V1.encode("ascii"),
            canonical_config,
        )
    )
    return hashlib.sha256(_DEFINITION_DOMAIN + framed).digest()


def activation_id(
    project_id: str,
    run_id: str,
    parent_activation_id: str,
    kind: ActivationKind,
    stable_key: str,
) -> str:
    """Compute the stable V1 identity for one logical activation."""

    encoded = _IDENTITY_DOMAIN
    for value in (project_id, run_id, parent_activation_id):
        encoded += _frame(value.encode("utf-8"))
    encoded += struct.pack(">I", int(kind))
    encoded += _frame(stable_key.encode("utf-8"))
    digest = base64.urlsafe_b64encode(hashlib.sha256(encoded).digest()).rstrip(b"=").decode()
    return f"actv1_{digest}"


def refuse_unrecorded_steps(metadata: Mapping[str, str] | None) -> None:
    """Raise when this worker's own settings keep it from recording steps.

    The native layer names the cause in the dispatch. Without it, the runtime
    offers no durable steps or there is no worker, and steps run unrecorded.
    """
    cause = (metadata or {}).get("durable_activation_unavailable")
    if cause:
        raise ActivationError(
            ActivationErrorCode.DURABILITY_UNAVAILABLE,
            "this worker can't record steps or pauses, so a restart would run them again: "
            + cause,
        )


def stable_step_key(name: str, ordinal: int, explicit_key: str | None = None) -> str:
    """Return the additive explicit key or sequential compatibility fallback."""

    if not name:
        raise ActivationError(ActivationErrorCode.INVALID_ARGUMENT, "step name cannot be empty")
    if explicit_key is not None:
        if not explicit_key:
            raise ActivationError(
                ActivationErrorCode.INVALID_ARGUMENT,
                "explicit step key cannot be empty",
            )
        return f"step:{name}:{explicit_key}"
    if ordinal < 0:
        raise ActivationError(
            ActivationErrorCode.INVALID_ARGUMENT,
            "sequential step ordinal cannot be negative",
        )
    return f"step:{name}:{ordinal}"


def decode_sha256(value: str) -> bytes:
    """Decode a hexadecimal or padded/unpadded Base64 SHA-256 value."""

    if not value:
        raise ActivationError(
            ActivationErrorCode.DURABILITY_UNAVAILABLE,
            "activation artifact SHA-256 is unavailable",
        )
    decoders = (
        lambda candidate: bytes.fromhex(candidate),
        lambda candidate: base64.b64decode(candidate, validate=True),
        lambda candidate: base64.urlsafe_b64decode(candidate + "=" * (-len(candidate) % 4)),
    )
    for decoder in decoders:
        try:
            decoded = decoder(value)
        except (ValueError, base64.binascii.Error):
            continue
        if len(decoded) == 32:
            return decoded
    raise ActivationError(
        ActivationErrorCode.INVALID_ARGUMENT,
        "activation artifact SHA-256 must encode exactly 32 bytes",
    )


def _canonical_value(value: Any) -> list[Any]:
    if value is None:
        return ["null"]
    if isinstance(value, bool):
        return ["bool", value]
    if isinstance(value, UInt64):
        return ["u64", str(value)]
    if isinstance(value, int):
        if value < _I64_MIN or value > _I64_MAX:
            raise ActivationError(
                ActivationErrorCode.INVALID_ARGUMENT,
                "canonical activation integer exceeds signed 64-bit range",
            )
        return ["i64", str(value)]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ActivationError(
                ActivationErrorCode.INVALID_ARGUMENT,
                "canonical activation values reject NaN and infinity",
            )
        bits = 0 if value == 0 else struct.unpack(">Q", struct.pack(">d", value))[0]
        return ["f64", f"{bits:016x}"]
    if isinstance(value, str):
        _validate_unicode(value)
        return ["string", value]
    if isinstance(value, (bytes, bytearray, memoryview)):
        encoded = base64.urlsafe_b64encode(bytes(value)).rstrip(b"=").decode("ascii")
        return ["bytes", encoded]
    if isinstance(value, (list, tuple)):
        return ["array", [_canonical_value(item) for item in value]]
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ActivationError(
                ActivationErrorCode.INVALID_ARGUMENT,
                "canonical activation objects require string keys",
            )
        for key in value:
            _validate_unicode(key)
        return ["object", [[key, _canonical_value(value[key])] for key in sorted(value)]]
    raise ActivationError(
        ActivationErrorCode.INVALID_ARGUMENT,
        f"unsupported canonical activation value type {type(value).__name__}",
    )


def _validate_unicode(value: str) -> None:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ActivationError(
            ActivationErrorCode.INVALID_ARGUMENT,
            "canonical activation strings must contain valid UTF-8",
        ) from error


def _frame(value: bytes) -> bytes:
    return struct.pack(">Q", len(value)) + value


def failure_error_data(error: BaseException) -> dict[str, Any]:
    """A failed activation's error data: the message and type, plus the
    fields of an error that names them, such as a refused file's media type."""
    if isinstance(error, _RunFailedEarlierError):
        # A replay of a call this error failed in turn: keep the first error
        # and its record, not this replay of it.
        return {
            "message": error.cause,
            "type": error.error_type,
            "first_recorded_in": {
                "stable_key": error.stable_key,
                "activation_id": error.activation_id,
                "attempt": error.attempt,
            },
        }
    data: dict[str, Any] = {"message": str(error), "type": _failure_code(error)}
    if isinstance(error, _ModelInputError):
        data.update(error.error_data())
    if account := _account_failure(error):
        data["account"] = account
    return data


def policy_denial(request: BeginActivationRequest, decision: ActivationDecision) -> ToolPolicyError:
    """The error for a call the tool policy refused, carrying the call's result.

    The result is the platform's, unchanged, so the model sees the same
    refusal whatever the SDK.
    """

    raw = decision.policy_result or b""
    try:
        result: Any = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        result = raw.decode("utf-8", errors="replace")
    tool = request.display_name or None
    name = tool or "the tool"
    if decision.policy_reason == "rejected":
        return ApprovalRejectedError(
            f"An approver rejected the call to '{name}', so it did not run.",
            tool=tool,
            step_id=decision.activation_id,
            result=result,
        )
    # The result says the call expired, whatever reason the receipt gives,
    # so the error matches what the model would have been told.
    if isinstance(result, dict) and result.get("error") == "expired":
        if result.get("reason") == "approval_expired":
            message = (
                f"The call to '{name}' was approved, but the approval expired before the "
                "call could run, so it did not run. Make the call again to ask again."
            )
        else:
            message = (
                f"Nobody answered the approval request for the call to '{name}' before it "
                "expired, so it did not run. Make the call again to ask again."
            )
        return ApprovalExpiredError(
            message,
            tool=tool,
            step_id=decision.activation_id,
            result=result,
        )
    reason = decision.policy_reason or "denied"
    return ToolPolicyError(
        f"The tool policy refused the call to '{name}' ({reason}), so it did not run.",
        code=reason,
        tool=tool,
        step_id=decision.activation_id,
        result=result,
    )


RUN_COST_CAP = "run_cost_cap"
UNPRICED_MODEL = "unpriced_model"


def _recorded_error_data(decision: ActivationDecision) -> dict[str, Any] | None:
    """The error data a failed attempt recorded, as ``failure_error_data``
    wrote it, or None when the record has none or it can't be read."""

    if decision.error_data is None:
        return None
    try:
        data = json.loads(decision.error_data)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _recorded_run_failure(
    request: BeginActivationRequest, decision: ActivationDecision
) -> _RunFailedEarlierError | None:
    """The error for work whose earlier attempt failed the run, raised on
    replay, if that is what this decision reports.

    The work isn't run again. The error names it, the error it first failed
    with and the record that error was first recorded in, so the run fails
    the way it did the first time and on-call sees why, not an unknown
    outcome that looks like a lost worker.
    """

    if (
        decision.kind is not ActivationDecisionKind.UNKNOWN_OUTCOME
        or decision.error_code != RUN_FATAL_ERROR_CODE
    ):
        return None
    data = _recorded_error_data(decision) or {}
    message = str(data.get("message") or "")
    error_type = str(data.get("type") or "")
    name = request.display_name or request.stable_key
    if not message:
        message = "an error that could not be read back"
        logging.getLogger(__name__).warning(
            "run %s: activation %s ('%s') recorded a failure that failed the run, but "
            "its error could not be read back; the run fails again without it",
            request.run_id,
            decision.activation_id,
            name,
        )
    cause = f"{error_type}: {message}" if error_type else message
    first = data.get("first_recorded_in")
    if not isinstance(first, dict):
        first = {}
    stable_key = str(first.get("stable_key") or request.stable_key)
    activation_id = str(first.get("activation_id") or decision.activation_id)
    try:
        attempt = int(first.get("attempt") or decision.attempt)
    except (TypeError, ValueError):
        attempt = decision.attempt
    # The tool's name alone doesn't say which of its calls failed, so name the
    # record the error was first recorded in, for on-call to open.
    return _RunFailedEarlierError(
        f"'{name}' failed the run on an earlier attempt: {cause} "
        f"(first recorded in call {stable_key}, activation {activation_id}, "
        f"attempt {attempt})",
        cause=message,
        error_type=error_type,
        stable_key=stable_key,
        activation_id=activation_id,
        attempt=attempt,
    )


def _cost_cap_refusal(decision: ActivationDecision) -> RunCostCapError | UnpricedModelError | None:
    """The error for a model call a run with a cost cap refused, or None.

    ``run_cost_cap`` is a call that would pass the cap; ``unpriced_model`` is
    a call to a model the runtime can't price, so it can't reserve it. The
    runtime records the refusal, so every retry of the step gets the same
    answer with the same data, and the error is the same each time.
    """

    if decision.kind is not ActivationDecisionKind.UNKNOWN_OUTCOME or decision.error_code not in {
        RUN_COST_CAP,
        UNPRICED_MODEL,
    }:
        return None
    data = _recorded_error_data(decision) or {}

    if decision.error_code == UNPRICED_MODEL:
        return UnpricedModelError(
            provider=str(data.get("provider") or ""),
            model=str(data.get("model") or ""),
        )

    def micros(name: str) -> int:
        try:
            return int(data.get(name) or 0)
        except (TypeError, ValueError):
            return 0

    return RunCostCapError(
        cap_micros=micros("cap_micros"),
        spent_micros=micros("spent_micros"),
        reservation_micros=micros("reservation_micros"),
    )


def _recorded_failure(decision: ActivationDecision, error_code: str) -> _RecordedError | None:
    """The error the work itself raised on an earlier attempt, if that is what
    this decision reports.

    Only a failure recorded under ``error_code`` counts. Any other code, such
    as a worker lost mid-attempt, means nobody saw the work fail, so there is
    no error to raise again and the outcome stays unknown.
    """

    if (
        decision.kind is not ActivationDecisionKind.UNKNOWN_OUTCOME
        or decision.error_code != error_code
    ):
        return None
    data = _recorded_error_data(decision)
    if data is None or not isinstance(data.get("message"), str):
        # The call failed with its own error, but the record doesn't give it
        # back, so the run fails with an unknown outcome instead of replaying
        # it. Say so, or this looks like a worker lost mid-call.
        logging.getLogger(__name__).warning(
            "activation %s recorded a %s failure, but its error could not be read "
            "back for replay; the run fails with an unknown outcome",
            decision.activation_id,
            error_code,
        )
        return None
    account = data.get("account")
    return _RecordedError(
        data["message"],
        error_type=str(data.get("type") or ""),
        account=account if isinstance(account, dict) else None,
    )


# What a replay needs to raise AGNT5's own errors again as they were. A user's
# id stays out of the record, so ``owner`` is kept only for the project.
_BROKER_FIELDS = (
    "code",
    "retryable",
    "label",
    "provider",
    "reason",
    "missing_scopes",
    "connected_account_id",
)
_POLICY_FIELDS = ("code", "retryable", "tool", "step_id", "result")


def _class_data(error: BaseException) -> dict[str, Any]:
    """What the record of a failure adds so a replay can raise ``error`` again:
    where its class is, and the fields of AGNT5's own errors. A worker that
    doesn't know these keys ignores them."""

    cls = type(error)
    if cls.__module__ == "builtins" or isinstance(error, _RecordedError):
        return {}
    data: dict[str, Any] = {"class": f"{cls.__module__}:{cls.__qualname__}"}
    names: tuple[str, ...] = ()
    if isinstance(error, CredentialBrokerError):
        names = _BROKER_FIELDS
        if getattr(error, "owner", None) == "project":
            names += ("owner",)
    elif isinstance(error, ToolPolicyError):
        names = _POLICY_FIELDS
    fields = {name: value for name in names if (value := getattr(error, name, None)) is not None}
    if fields:
        data["fields"] = fields
    return data


def _recorded_class(data: dict[str, Any]) -> type[Exception] | None:
    """The class of the error a record holds, or None when it isn't here."""

    module, _, path = str(data.get("class") or "").partition(":")
    if module:
        # A class the caller catches is in a module that is already loaded. A
        # record never makes a worker import one.
        found: Any = sys.modules.get(module)
        for name in path.split("."):
            found = getattr(found, name, None)
    else:
        # A built-in error, or any error 0.20.0 recorded, by its name alone.
        name = str(data.get("type") or "")
        if name.startswith("_"):
            return None
        found = getattr(builtins, name, None) or getattr(exceptions, name, None)
    return found if isinstance(found, type) and issubclass(found, Exception) else None


def recorded_step_error(decision: ActivationDecision) -> Exception | None:
    """The error a step recorded as its final failure, or None."""

    recorded = _recorded_failure(decision, "STEP_FAILED")
    return _first_error(decision, recorded) if recorded is not None else None


def _first_error(decision: ActivationDecision, recorded: _RecordedError) -> Exception:
    """The error ``recorded`` stands for, as the class the work first raised,
    or ``recorded`` itself when that class can't be raised again."""

    return _error_as_first_raised(_recorded_error_data(decision) or {}, recorded)


def _error_as_first_raised(data: dict[str, Any], recorded: _RecordedError) -> Exception:
    """``_first_error`` for error data wherever it was saved."""

    message = str(recorded)
    try:
        cls = _recorded_class(data)
        if cls is None:
            return recorded
        error: Exception | None = None
        if issubclass(cls, (CredentialBrokerError, ToolPolicyError, _ModelInputError)):
            # Their constructors take a message and the fields kept of them.
            # 0.20.0 kept fewer, so what it left out has to be given empty.
            known = {
                "code": "",
                **({"reason": ""} if issubclass(cls, BrokerRefusedError) else {}),
                **{name: value for name, value in data.items() if name not in ("message", "type")},
                **recorded.account,
                **(data.get("fields") or {}),
            }
            takes = inspect.signature(cls).parameters
            error = cls(message, **{name: known[name] for name in takes if name in known})
        else:
            # Made without its constructor, whose arguments aren't recorded:
            # a field it would have set is then missing instead of wrong.
            error = cls.__new__(cls)
            # A KeyError shows its key quoted.
            error.args = (ast.literal_eval(message),) if cls is KeyError else (message,)
            error.__dict__.update(data.get("attributes") or {})
        return error if str(error) == message else recorded
    except Exception:
        return recorded


def _decision_error(
    decision: ActivationDecision,
) -> ActivationError | RunCostCapError | UnpricedModelError:
    refused = _cost_cap_refusal(decision)
    if refused is not None:
        return refused
    codes = {
        ActivationDecisionKind.WAIT: ActivationErrorCode.CONTENDED,
        ActivationDecisionKind.CONFLICT: ActivationErrorCode.NON_DETERMINISTIC_REPLAY,
        ActivationDecisionKind.CANCELLED: ActivationErrorCode.CANCELLED,
        ActivationDecisionKind.UNKNOWN_OUTCOME: ActivationErrorCode.UNKNOWN_OUTCOME,
    }
    messages = {
        ActivationDecisionKind.WAIT: "activation is already executing",
        ActivationDecisionKind.CONFLICT: "stable step key was reused with different input or definition",
        ActivationDecisionKind.CANCELLED: "activation was cancelled",
        ActivationDecisionKind.UNKNOWN_OUTCOME: "activation has an unknown external outcome",
    }
    return ActivationError(
        codes.get(decision.kind, ActivationErrorCode.UNKNOWN_OUTCOME),
        decision.message or messages.get(decision.kind, "runtime returned an invalid decision"),
        activation_id=decision.activation_id,
        attempt=decision.attempt,
    )
