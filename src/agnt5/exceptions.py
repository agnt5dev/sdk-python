"""AGNT5 SDK exceptions and error types."""

from datetime import datetime, timedelta
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional

if TYPE_CHECKING:
    from ._approvals import ApprovalOutcome


class AGNT5Error(Exception):
    """Base exception for all AGNT5 SDK errors."""

    pass


class ConfigurationError(AGNT5Error):
    """Raised when SDK configuration is invalid."""

    pass


class ToolCannotPauseError(ConfigurationError):
    """A tool that pauses the run for a person was called where the run can't pause.

    Raised when a ``confirmation=True`` tool, ``AskUserTool`` or
    ``RequestApprovalTool`` is called inside a workflow step, a delegated
    agent, or outside any workflow. It has its own type so an agent can tell
    it from a tool's ordinary errors: those go back to the model, but this one
    fails the run, because the model would otherwise carry on as if the person
    had been asked.
    """

    def __init__(self, message: str, *, tool_name: str = "") -> None:
        super().__init__(message)
        self.tool_name = tool_name


class ToolPolicyError(AGNT5Error):
    """A tool call the platform's tool policy decided not to run.

    The platform decides a keyed agent's tool calls before they run. A call
    made from your own code that the policy refuses raises a subclass of this
    error. A call the model proposed doesn't raise: the model gets ``result``,
    the call's result as the platform returned it, and the run goes on.

    Attributes:
        code: Why the call didn't run, such as ``"rejected"``.
        retryable: Whether the same call can succeed if made again.
        tool: The tool's name, when known.
        step_id: The call's durable step id, when known.
        result: What the call returns instead of running, a JSON value such as
            ``{"error": "rejected"}``.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str,
        retryable: bool = False,
        tool: Optional[str] = None,
        step_id: Optional[str] = None,
        result: Any = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.tool = tool
        self.step_id = step_id
        self.result = result


class ApprovalRejectedError(ToolPolicyError):
    """An approver rejected the call, so it didn't run.

    Attributes:
        decided_by: Who rejected it, when the platform says. The begin's
            receipt doesn't carry the approver yet, so this is ``None`` for
            now; the approver is in the run's approvals.
    """

    def __init__(
        self,
        message: str,
        *,
        tool: Optional[str] = None,
        step_id: Optional[str] = None,
        decided_by: Optional[str] = None,
        result: Any = None,
    ) -> None:
        super().__init__(
            message,
            code="rejected",
            retryable=False,
            tool=tool,
            step_id=step_id,
            result=result,
        )
        self.decided_by = decided_by


class ApprovalExpiredError(ToolPolicyError):
    """The call's approval request expired unanswered, or its approval expired
    before the call could run, so it didn't run.

    ``result`` says which: ``{"error": "expired"}`` for a request nobody
    answered in time, ``{"error": "expired", "reason": "approval_expired"}``
    for an approval that came too late to run. Making the call again asks
    again. Not retryable as it stands.
    """

    def __init__(
        self,
        message: str,
        *,
        tool: Optional[str] = None,
        step_id: Optional[str] = None,
        result: Any = None,
    ) -> None:
        super().__init__(
            message,
            code="expired",
            retryable=False,
            tool=tool,
            step_id=step_id,
            result=result,
        )


class ApprovalNotFoundError(ToolPolicyError):
    """The instance has no approval request with this id.

    Raised from ``approvals.get`` and ``approvals.answer`` on an instance
    handle. Not retryable.

    Attributes:
        approval_id: The id that wasn't found.
    """

    def __init__(self, message: str, *, approval_id: str) -> None:
        super().__init__(message, code="not_found", retryable=False)
        self.approval_id = approval_id


class ApprovalConflictError(ToolPolicyError):
    """Another answer, or the request's expiry, decided it first.

    The request is decided once, so this answer changed nothing. Not
    retryable.

    Attributes:
        winner: The outcome that decided the request.
    """

    def __init__(self, message: str, *, winner: "ApprovalOutcome") -> None:
        super().__init__(message, code="conflict", retryable=False)
        self.winner = winner


class ApproverNotAllowedError(ToolPolicyError):
    """This caller can't answer the request, such as an API key without the
    ``approvals`` scope. The request keeps waiting. Not retryable."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="approver_not_allowed", retryable=False)


class CredentialBrokerError(AGNT5Error):
    """A request through ``ctx.http`` that the credential broker didn't forward,
    or that got no answer, or a refused call on ``client.principal(user_id)``.

    A provider's own error, such as a ``404``, is a response and not one of
    these.

    Attributes:
        code: What went wrong, as a stable name.
        retryable: Whether the same request can succeed later, with no risk of
            doing its work twice.
        label: The connected account's label, for a request through ``ctx.http``.
    """

    def __init__(
        self, message: str, *, code: str, retryable: bool = False, label: str = ""
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.label = label


class ConnectedAccountRequiredError(CredentialBrokerError):
    """The connected account has nothing to use, such as a project credential
    nobody has added in Studio, or a user who hasn't connected their account.
    Nothing was sent. Not retryable.

    Attributes:
        provider: The service, such as ``"whatsapp"``.
        owner: Whose account it is: ``"project"`` for the project's, and the
            user's id for a user's own.
        reason: Why a user's account can't be used: ``"not_connected"``;
            ``"access_removed"`` when the service no longer accepts it;
            ``"access_lost"`` when AGNT5 can no longer renew it;
            ``"permission_missing"`` when it lacks a scope the agent declares;
            or ``"setup_broken"`` when the project's OAuth app has to be fixed,
            which the user can't do. Connecting helps with the first four.
            ``None`` for a project credential.
        missing_scopes: The scopes that are missing, when they are the reason.
        connect_url: Deprecated, and always ``None``. A project member adds a project's
            credential in Studio, and a user's connect link reaches only your
            backend.
    """

    def __init__(
        self,
        message: str,
        *,
        label: str = "",
        provider: str = "",
        owner: str = "",
        connect_url: Optional[str] = None,
        reason: Optional[str] = None,
        missing_scopes: Iterable[str] = (),
    ) -> None:
        super().__init__(message, code="connected_account_required", label=label)
        self.missing_scopes = tuple(missing_scopes)
        self.provider = provider
        self.owner = owner
        self.reason = reason
        self.connect_url = connect_url


class ConnectedAccountRevokedError(CredentialBrokerError):
    """The user's connected account was disconnected, through your backend.
    Nothing was sent. Not retryable.

    Attributes:
        provider: The service, such as ``"github"``.
        reason: ``"revoked"``.
    """

    def __init__(self, message: str, *, label: str = "", provider: str = "") -> None:
        super().__init__(message, code="connected_account_revoked", label=label)
        self.provider = provider
        self.reason = "revoked"


class ConnectedAccountNotFoundError(CredentialBrokerError):
    """There is no such connected account: the deployment declares none with the
    label, or the person has none with the id. Nothing was sent. Not
    retryable.

    Attributes:
        connected_account_id: The id that names no account, from a principal's
            ``accounts``. Empty for a label.
    """

    def __init__(self, message: str, *, label: str = "", connected_account_id: str = "") -> None:
        super().__init__(message, code="connected_account_not_found", label=label)
        self.connected_account_id = connected_account_id


class ConnectedAccountNotOwnedError(CredentialBrokerError):
    """The request names, by its id, a connected account other than the one the
    label is for this run. Nothing was sent. Not retryable.

    Attributes:
        connected_account_id: The id the request named.
    """

    def __init__(self, message: str, *, label: str = "", connected_account_id: str = "") -> None:
        super().__init__(message, code="connected_account_not_owned", label=label)
        self.connected_account_id = connected_account_id


class BrokerRefusedError(CredentialBrokerError):
    """The request isn't allowed, so nothing was sent. Not retryable.

    Attributes:
        reason: ``"path"`` for a path the broker won't read, such as one with
            ``..``; ``"not_declared"`` for one outside the account's ``paths``;
            ``"worker"`` where there is no worker credential, as in development;
            or ``"lease"``.
    """

    def __init__(self, message: str, *, reason: str, label: str = "") -> None:
        super().__init__(message, code="broker_refused", label=label)
        self.reason = reason


class BrokerUnavailableError(CredentialBrokerError):
    """The credential broker can't be reached or can't answer now. Nothing was
    sent to the provider. Retryable.

    Attributes:
        reason: For a user's account, ``"provider_unavailable"`` when the
            service is down, or ``"agnt5_unavailable"`` when AGNT5 is. ``None``
            for a project credential.
        provider: The service, such as ``"github"``.
    """

    def __init__(
        self,
        message: str,
        *,
        label: str = "",
        reason: Optional[str] = None,
        provider: str = "",
    ) -> None:
        super().__init__(message, code="broker_unavailable", retryable=True, label=label)
        self.reason = reason
        self.provider = provider


class BrokerTimeoutError(CredentialBrokerError):
    """The provider didn't answer in time, or the connection dropped first.

    The request may have reached the provider, so a write's outcome is
    unknown. Not retryable for that reason.

    Attributes:
        reason: For a user's account, as for ``BrokerUnavailableError``.
        provider: The service, such as ``"github"``.
    """

    def __init__(
        self,
        message: str,
        *,
        label: str = "",
        reason: Optional[str] = None,
        provider: str = "",
    ) -> None:
        super().__init__(message, code="broker_timeout", label=label)
        self.reason = reason
        self.provider = provider


class ConnectLinkError(CredentialBrokerError):
    """A connect link can't be made. Not retryable.

    Attributes:
        reason: ``"provider_not_supported"`` for a provider AGNT5 doesn't have,
            or one your users can't connect; ``"no_oauth_app"`` where the
            project has no OAuth app for the provider; or
            ``"return_to_not_allowed"`` for an address that isn't on one of
            the environment's allowed redirect hosts. A newer runtime can
            answer other reasons.
    """

    def __init__(self, message: str, *, reason: str) -> None:
        super().__init__(message, code="CONNECT_LINK_REFUSED")
        self.reason = reason


class AutoDiscoveryError(ConfigurationError):
    """Auto-registration could not import every module under the source paths.

    Raised by ``Worker(auto_register=True)`` before the worker reports Ready, so
    a project never serves only the components that happened to import. Carries
    every failure, so one start reports all broken modules.
    """

    def __init__(self, failures) -> None:
        self.failures = list(failures)
        lines = [f"Auto-registration failed: {len(self.failures)} module(s) could not be imported."]
        lines.extend(f"  {failure.describe()}" for failure in self.failures)
        lines.append(
            "Fix the imports above, or scan only the packages you intend with auto_register_paths=[...]."
        )
        super().__init__("\n".join(lines))


class ExecutionError(AGNT5Error):
    """Raised when function or workflow execution fails."""

    pass


class MaxIterationsExceededError(ExecutionError):
    """Raised when an agent uses all its ``max_iterations`` without a final answer.

    The model was still calling tools when the limit was reached, so the run
    has no answer to return. Raise ``max_iterations`` if the task needs more
    rounds of tool calls.
    """

    def __init__(self, agent_name: str, max_iterations: int) -> None:
        super().__init__(
            f"Agent '{agent_name}' used all {max_iterations} iterations without a final answer"
        )
        self.agent_name = agent_name
        self.max_iterations = max_iterations


class RetryError(ExecutionError):
    """Raised when a function exceeds maximum retry attempts.

    .. deprecated::
        RetryError is deprecated and will be removed in a future version.
        Retry logic is now handled by the platform (Execution Engine).
        Functions are executed once by the SDK; the platform orchestrates retries.
    """

    def __init__(self, message: str, attempts: int, last_error: Exception) -> None:
        import warnings

        warnings.warn(
            "RetryError is deprecated. Retry logic is now handled by the platform. "
            "Functions are executed once by the SDK; the platform orchestrates retries.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(message)
        self.attempts = attempts
        self.last_error = last_error


class StateError(AGNT5Error):
    """Raised when state operations fail."""

    pass


class StateLoadError(StateError, RuntimeError):
    """Stored state or memory could not be read.

    Raised instead of returning an empty value, so the caller never writes an
    empty map over state it failed to read. The stored state is unchanged, and
    the read is safe to retry. It subclasses ``RuntimeError`` because earlier
    releases raised ``RuntimeError`` for the same failure.
    """

    def __init__(
        self,
        message: str,
        *,
        entity_type: str = "",
        entity_key: str = "",
        scope: str = "",
        scope_id: str = "",
    ) -> None:
        super().__init__(message)
        self.entity_type = entity_type
        self.entity_key = entity_key
        self.scope = scope
        self.scope_id = scope_id


class _LostStateValueError(StateLoadError):
    """A ``ctx.state`` value that no longer exists anywhere the run can read.

    A class of its own because a new try can't bring the value back, so it
    ends the run, where other state that can't be read is worth trying again.
    """


# Shown to users as what it is to them.
_LostStateValueError.__name__ = "StateLoadError"


class AgentStateError(StateError):
    """A change or read of ``ctx.state`` that the runtime refused.

    ``reason`` says why, such as ``"stale_version"`` or ``"value_limit"``.
    ``code`` is the stable error code to branch on, and ``retryable`` says
    whether the same request can succeed later as it stands: a refusal or a
    conflict can't, so it is ``False``. The family of the state errors below,
    so code that catches ``StateError`` around ``ctx.state`` catches each of
    them. A runtime that can't be reached raises ``AgentInstanceError``
    instead, which is not in this family.
    """

    code: str = "AGENT_STATE_ERROR"
    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        reason: str = "",
        code: Optional[str] = None,
        retryable: Optional[bool] = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        if code is not None:
            self.code = code
        if retryable is not None:
            self.retryable = retryable


class StateConflictError(AgentStateError, RuntimeError):
    """Another writer changed the stored state after this one read it.

    The change was refused, so the other writer's changes are kept. Read the
    state again and reapply the change. For a durable value, ``key`` is the
    key and ``current_version`` its value version now (``None`` when it has
    no value); ``reason`` is ``"stale_version"``, or ``"exists"`` when
    ``expect_version="new"`` named a key that has a value. It subclasses
    ``RuntimeError`` because earlier releases raised ``RuntimeError`` for a
    version conflict. ``code`` is ``"STATE_CONFLICT"``; not retryable.
    """

    code = "STATE_CONFLICT"

    def __init__(
        self,
        message: str,
        *,
        entity_type: str = "",
        entity_key: str = "",
        scope: str = "",
        scope_id: str = "",
        expected_version: int = 0,
        reason: str = "stale_version",
        key: Optional[str] = None,
        current_version: Optional[int] = None,
    ) -> None:
        super().__init__(message, reason=reason)
        self.entity_type = entity_type
        self.entity_key = entity_key
        self.scope = scope
        self.scope_id = scope_id
        self.expected_version = expected_version
        self.key = key
        self.current_version = current_version


class StateRefusedError(AgentStateError):
    """A rule or limit refused a change; the value is unchanged.

    ``reason`` says which, such as ``"key_rule"``, ``"not_json"``,
    ``"kind_durable"``, ``"text_not_found"`` or ``"value_limit"``. ``key``
    is the key the change named, and ``limit`` the limit's name when a limit
    refused it. ``code`` is ``"STATE_REFUSED"``; not retryable.
    """

    code = "STATE_REFUSED"

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        key: Optional[str] = None,
        limit: Optional[str] = None,
    ) -> None:
        super().__init__(message, reason=reason)
        self.key = key
        self.limit = limit


class StateExpiredError(AgentStateError):
    """The state version asked for has expired and can't be read.

    ``code`` is ``"STATE_EXPIRED"``; not retryable.
    """

    code = "STATE_EXPIRED"

    def __init__(self, message: str, *, version: int, reason: str = "expired") -> None:
        super().__init__(message, reason=reason)
        self.version = version


class ChildAgentDepthError(AGNT5Error):
    """A child agent would run deeper than the child agent depth allows.

    Handoffs and agents used as tools nest at most ``limit`` deep in one
    run, which also stops a cycle such as A running B running A. The child
    was refused before it ran. ``reason`` is ``"child_agent_depth"``,
    ``code`` is ``"CHILD_AGENT_DEPTH_EXCEEDED"``, and it is not retryable:
    the same nesting is refused again.
    """

    code: str = "CHILD_AGENT_DEPTH_EXCEEDED"
    retryable: bool = False

    def __init__(self, limit: int) -> None:
        super().__init__(
            f"A child agent would run deeper than the child agent depth of {limit}: "
            "a handoff or an agent used as a tool nests at most that deep in one run."
        )
        self.reason = "child_agent_depth"
        self.limit = limit


class RunCostCapError(AGNT5Error):
    """A model call the run's cost cap refused before it was made.

    The run's spend, open reservations included, plus what this call could
    cost would pass the run's cost cap, so the call never reached the
    provider. Catch it to carry on, such as by asking for a shorter answer
    or ending the run. ``code`` is ``"run_cost_cap"``, and it is not
    retryable: a retry of the step gets the same refusal.

    Attributes:
        code: ``"run_cost_cap"``.
        retryable: Always ``False``.
        cap_micros: The run's cost cap, in micro-dollars.
        spent_micros: What the run had spent and reserved when the call was
            refused, in micro-dollars.
        reservation_micros: The most this call could have cost, in
            micro-dollars.
    """

    code: str = "run_cost_cap"
    retryable: bool = False

    def __init__(self, *, cap_micros: int, spent_micros: int, reservation_micros: int) -> None:
        super().__init__(
            "The run's cost cap refused this model call before it was made: the run "
            f"has spent {_dollars(spent_micros)} of its {_dollars(cap_micros)} cap, and "
            f"the call could cost up to {_dollars(reservation_micros)}."
        )
        self.cap_micros = cap_micros
        self.spent_micros = spent_micros
        self.reservation_micros = reservation_micros


class UnpricedModelError(AGNT5Error):
    """A model call refused because the run has a cost cap and the runtime
    has no price for the call's model.

    A run with a cost cap reserves each model call's cost before it runs,
    and it can't reserve a call to a model it can't price, so the call never
    reached the provider. Use a model the runtime prices, or run without a
    cost cap. ``code`` is ``"unpriced_model"``, and it is not retryable: a
    retry of the step gets the same refusal.

    Attributes:
        code: ``"unpriced_model"``.
        retryable: Always ``False``.
        provider: The provider the call was for.
        model: The model the call was for.
    """

    code: str = "unpriced_model"
    retryable: bool = False

    def __init__(self, *, provider: str, model: str) -> None:
        super().__init__(
            f"This run has a cost cap, so it can't call model {model!r} from provider "
            f"{provider!r}: the runtime has no price for that model, and a run with "
            "a cost cap can't call a model it can't price."
        )
        self.provider = provider
        self.model = model


def _dollars(micros: int) -> str:
    """Micro-dollars as dollars, to the cent unless the amount is smaller."""
    dollars = micros / 1_000_000
    if micros and abs(dollars) < 0.01:
        return f"${dollars:.6f}".rstrip("0")
    return f"${dollars:,.2f}"


class CheckpointError(AGNT5Error):
    """Raised when checkpoint operations fail."""

    pass


class ActivationErrorCode(str, Enum):
    """Stable durable-activation error codes shared by every AGNT5 SDK."""

    DURABILITY_UNAVAILABLE = "DURABILITY_UNAVAILABLE"
    NON_DETERMINISTIC_REPLAY = "NON_DETERMINISTIC_REPLAY"
    STALE_AUTHORITY = "STALE_AUTHORITY"
    CANCELLED = "CANCELLED"
    CONTENDED = "CONTENDED"
    UNKNOWN_OUTCOME = "UNKNOWN_OUTCOME"
    PAYLOAD_CONFLICT = "PAYLOAD_CONFLICT"
    ILLEGAL_TRANSITION = "ILLEGAL_TRANSITION"
    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    REFERENCE_REQUIRED = "REFERENCE_REQUIRED"
    STATE_VERSION_CONFLICT = "STATE_VERSION_CONFLICT"
    REQUIRED_CHILD_UNRESOLVED = "REQUIRED_CHILD_UNRESOLVED"


class ActivationError(AGNT5Error):
    """A correctness failure at the durable-activation boundary."""

    def __init__(
        self,
        code: ActivationErrorCode,
        message: str,
        *,
        activation_id: str = "",
        attempt: int = 0,
    ) -> None:
        self.code = code
        self.activation_id = activation_id
        self.attempt = attempt
        identity = ""
        if activation_id:
            identity = f" activation={activation_id} attempt={attempt}"
        super().__init__(f"durable activation {code.value}{identity}: {message}")


class AgentInstanceError(AGNT5Error):
    """A request about an agent instance that the runtime refused.

    ``code`` is the stable error code to branch on, and ``retryable`` says
    whether the same request can succeed later as it stands.
    """

    code: str = "AGENT_INSTANCE_ERROR"
    retryable: bool = False

    def __init__(
        self, message: str, *, code: Optional[str] = None, retryable: Optional[bool] = None
    ) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if retryable is not None:
            self.retryable = retryable


class AgentInstancesUnavailableError(AgentInstanceError):
    """Agent instances aren't available where this was called.

    ``reason`` says why: ``"not_keyed"`` for an agent that declares no key
    kind, ``"not_an_instance"`` in a run that isn't an instance's run,
    ``"instances_not_enabled"`` for a project without instances, and
    ``"unsupported_runtime"`` for a runtime that doesn't offer the call.
    ``code`` is the API's code for the reason. Not retryable.
    """

    def __init__(self, reason: str, message: Optional[str] = None) -> None:
        self.reason = reason
        super().__init__(
            message or _INSTANCES_UNAVAILABLE_MESSAGES.get(reason, reason),
            code=_INSTANCES_UNAVAILABLE_CODES.get(reason, "AGENT_INSTANCES_UNSUPPORTED"),
        )


class KeyKindMismatchError(AgentInstanceError):
    """The key doesn't fit the agent's key kind.

    ``key_kind`` is the agent's own kind, such as ``"resource"`` or
    ``"user"``. Not retryable.
    """

    code = "KEY_KIND_MISMATCH"

    def __init__(self, key_kind: str, *, agent: str | None = None, key: str | None = None) -> None:
        self.key_kind = key_kind
        the_key = "The key" if key is None else f"The key {key!r}"
        the_agent = "this agent" if agent is None else f"agent {agent!r}"
        super().__init__(
            f"{the_key} doesn't fit {the_agent}, whose key kind is {key_kind!r}. Reach a "
            "'user' agent with .user(user_id), and an agent of any other kind with "
            ".instance(key)."
        )


class InvalidInstanceRequestError(AgentInstanceError):
    """The runtime refused a key, event, principal, role or list in the request.

    ``reason`` says what it refused, such as ``"invalid_principals"`` for a
    list it doesn't accept or ``"user_instance_principals"`` for principals
    on a ``user`` instance, whose one principal is its user. A key or an
    event the runtime refuses has ``code`` ``"INVALID_INBOX_ITEM"`` and
    ``reason`` ``"invalid_inbox_item"``. Not retryable.
    """

    code = "INVALID_INSTANCE_REQUEST"

    def __init__(self, message: str, *, reason: str, code: Optional[str] = None) -> None:
        self.reason = reason
        super().__init__(message, code=code)


class InstanceExistsError(AgentInstanceError):
    """``create`` named a key that already has a live instance.

    Nothing changed. ``generation`` is the live instance's generation.
    Replace its principals with ``set_principals`` instead. Not retryable.
    """

    code = "INSTANCE_EXISTS"

    def __init__(self, generation: int, *, agent: str, key: str) -> None:
        self.generation = generation
        super().__init__(
            f"Agent {agent!r} already has an instance for {key!r} (generation "
            f"{generation}). Replace its principals with set_principals instead."
        )


class InstanceNotFoundError(AgentInstanceError):
    """The key has no instance yet. Not retryable as it stands.

    Create the instance with ``create``, or send it an event, first.
    """

    code = "INSTANCE_NOT_FOUND"

    def __init__(self, *, agent: str, key: str) -> None:
        super().__init__(
            f"Agent {agent!r} has no instance for {key!r}. Create it with create(), "
            "or send it an event, first."
        )


class InboxFullError(AgentInstanceError):
    """The instance's inbox holds its waiting limit of events. Retryable once
    the instance has worked through some.

    ``waiting_limit`` is the limit.
    """

    code = "INBOX_FULL"
    retryable = True

    def __init__(self, waiting_limit: int) -> None:
        self.waiting_limit = waiting_limit
        super().__init__(
            f"The instance already has {waiting_limit} events waiting. Try again once it has "
            "worked through some."
        )


class DeadLetterNotFoundError(AgentInstanceError):
    """The instance has no dead-lettered event with this id: it never had one,
    or it was already retried, discarded, or past the 30 days a dead letter is
    kept. Not retryable.
    """

    code = "DEAD_LETTER_NOT_FOUND"

    def __init__(self, event_id: str) -> None:
        self.event_id = event_id
        super().__init__(
            f"The instance has no dead-lettered event {event_id!r}: list its dead letters "
            "with dead_letters.list() to see the ones it keeps."
        )


# The API's error code for each reason. No API call answers "not_an_instance"
# (it is decided in the run), so it has a code of its own here.
_INSTANCES_UNAVAILABLE_CODES = {
    "instances_not_enabled": "INSTANCES_NOT_ENABLED",
    "not_keyed": "NOT_A_PER_USER_AGENT",
    "unsupported_runtime": "AGENT_INSTANCES_UNSUPPORTED",
    "not_an_instance": "NOT_AN_INSTANCE",
}


_INSTANCES_UNAVAILABLE_MESSAGES = {
    "not_keyed": "This agent keeps no instances: declare a key kind with per=... to use them.",
    "not_an_instance": (
        "This run isn't an agent instance's run. Call this from a run of an agent "
        "declared with per=..., started by an event to one of its instances."
    ),
    "instances_not_enabled": "Agent instances aren't enabled for this project.",
    "unsupported_runtime": (
        "The runtime this worker is connected to doesn't offer this call yet: "
        "it is turned off there or the runtime is older than this SDK."
    ),
}


class AgentOutboxError(AGNT5Error):
    """The root of the outbox's errors: a message send or a message history
    request that didn't succeed.

    ``code`` is the stable error code to branch on, and ``retryable`` says
    whether the same request can succeed later as it stands.
    """

    code: str = "AGENT_OUTBOX_ERROR"
    retryable: bool = False

    def __init__(
        self, message: str, *, code: Optional[str] = None, retryable: Optional[bool] = None
    ) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if retryable is not None:
            self.retryable = retryable


#: The sentence each refusal of ``ctx.send`` carries: what happened and what
#: to do next. The runtime holds the same table.
_SEND_REFUSAL_SENTENCES = {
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

# Refusals that pass with time, so the same send can succeed later.
_RETRYABLE_SEND_REFUSALS = frozenset({"waiting_limit", "instance_hourly_limit"})


class SendRefusedError(AgentOutboxError):
    """``ctx.send`` was refused, and nothing was recorded.

    ``reason`` is the refusal's code, such as ``"waiting_limit"``; ``code``
    carries the same value. The message is one sentence saying what happened
    and what to do next. ``retryable`` for ``waiting_limit`` and
    ``instance_hourly_limit``.
    """

    def __init__(self, reason: str, message: Optional[str] = None) -> None:
        self.reason = reason
        super().__init__(
            message or _SEND_REFUSAL_SENTENCES.get(reason, reason),
            code=reason,
            retryable=reason in _RETRYABLE_SEND_REFUSALS,
        )


class MessageNotFoundError(AgentOutboxError):
    """The instance has no message with this id: it never had one, its
    history expired, or the instance was deleted. Not retryable.

    ``code`` is the API's ``error_code``: ``"MESSAGE_NOT_FOUND"``, or
    ``"MESSAGE_EXPIRED"`` for one whose history the retention rule dropped.
    """

    def __init__(self, message_id: str, *, code: str = "MESSAGE_NOT_FOUND") -> None:
        self.message_id = message_id
        super().__init__(
            f"The instance has no message {message_id!r}: it never sent one with that id, "
            "or its history is no longer kept (an instance keeps its last 20 messages, "
            "and older ones for 7 days after they end).",
            code=code,
            retryable=False,
        )


class MessageNotRetryableError(AgentOutboxError):
    """``retry`` on a message that can't be retried: Queued, Sending,
    Delivered, or Undeliverable for a reason other than ``no_destination``.
    ``status`` is the message's status. Not retryable.
    """

    code = "MESSAGE_NOT_RETRYABLE"

    def __init__(self, message_id: str, status: str) -> None:
        self.message_id = message_id
        self.status = status
        super().__init__(
            f"Message {message_id!r} is {status} and can't be retried. Only a failed or "
            "partly failed message, or an undeliverable one with no destination, can be.",
            retryable=False,
        )


class AgentEventError(AGNT5Error):
    """A timer, cron or event request the runtime refused.

    ``code`` is the stable error code to branch on, and ``retryable`` says
    whether the same request can succeed later as it stands.
    """

    code: str = "AGENT_EVENT_ERROR"
    retryable: bool = False

    def __init__(
        self, message: str, *, code: Optional[str] = None, retryable: Optional[bool] = None
    ) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if retryable is not None:
            self.retryable = retryable


class InvalidTimerError(AgentEventError):
    """The runtime refused a timer's key, thread id or time; ``reason`` says which."""

    code = "INVALID_TIMER"

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"The runtime refused this timer: {reason}")


class TimerTooFarError(AgentEventError):
    """A timer would be due later than the longest delay a timer takes."""

    code = "TIMER_TOO_FAR"

    def __init__(self, due_at: datetime, longest_delay: timedelta) -> None:
        self.due_at = due_at
        self.longest_delay = longest_delay
        super().__init__(
            f"A timer can be due at most {longest_delay.days} days ahead; this one would be "
            f"due at {due_at.isoformat()}. Set a nearer timer and set the next one when it "
            "fires."
        )


class TimerLimitError(AgentEventError):
    """The instance already has the most timers pending it can; ``limit`` is that number."""

    code = "TIMER_LIMIT_REACHED"

    def __init__(self, limit: int) -> None:
        self.limit = limit
        super().__init__(
            f"This instance already has {limit} timers pending, the limit. Cancel one, or "
            "set an existing key to replace its timer."
        )


class TimerTooLargeError(AgentEventError):
    """A timer's content is over the limit for timer and cron content."""

    code = "TIMER_TOO_LARGE"

    def __init__(self, size_bytes: int, limit_bytes: int) -> None:
        self.size_bytes = size_bytes
        self.limit_bytes = limit_bytes
        super().__init__(
            f"The timer's content is {size_bytes} bytes, over the limit of {limit_bytes}. "
            "Keep the data in the instance's state and put a reference to it in the timer."
        )


class TimerNotFoundError(AgentEventError):
    """No timer on the instance has had this key."""

    code = "TIMER_NOT_FOUND"

    def __init__(self, key: str) -> None:
        self.key = key
        super().__init__(
            f"No timer on this instance has the key {key!r}. "
            "Check the key: it may be mistyped, or the timer was set on another instance."
        )


class TimerAlreadyTakenError(AgentEventError):
    """The timer fired and a run already took its event, so it can't be cancelled."""

    code = "TIMER_ALREADY_TAKEN"

    def __init__(self, key: str, run_id: str) -> None:
        self.key = key
        self.run_id = run_id
        super().__init__(
            f"The timer {key!r} already fired and run {run_id} took its event, "
            "so there is nothing left to cancel."
        )


class InvalidCronError(AgentEventError):
    """The runtime refused a cron's expression, time zone or key; ``reason`` says which."""

    code = "INVALID_CRON"

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(
            f"The runtime refused this cron: {reason}. A cron takes five fields (minute, "
            "hour, day of month, month, day of week) and an IANA time zone such as "
            "'Europe/Berlin'."
        )


class CronLimitError(AgentEventError):
    """The instance already has the most crons it can; ``limit`` is that number."""

    code = "CRON_LIMIT_REACHED"

    def __init__(self, limit: int) -> None:
        self.limit = limit
        super().__init__(
            f"This instance already has {limit} crons, the limit. Cancel one, or set an "
            "existing key to replace its cron."
        )


class CronTooLargeError(AgentEventError):
    """A cron's content is over the limit for timer and cron content."""

    code = "CRON_TOO_LARGE"

    def __init__(self, size_bytes: int, limit_bytes: int) -> None:
        self.size_bytes = size_bytes
        self.limit_bytes = limit_bytes
        super().__init__(
            f"The cron's content is {size_bytes} bytes, over the limit of {limit_bytes}. "
            "Send less, or keep the data elsewhere and send a reference to it."
        )


class CronNotFoundError(AgentEventError):
    """No cron on the instance has this key."""

    code = "CRON_NOT_FOUND"

    def __init__(self, key: str) -> None:
        self.key = key
        super().__init__(
            f"No cron on this instance has the key {key!r}. "
            "Check the key: it may be mistyped, or the cron was set on another instance."
        )


class DurableSleepSuspension(BaseException):
    """Internal nonterminal signal converted into a typed worker response."""

    def __init__(
        self,
        *,
        activation_id: str,
        attempt: int,
        fence_token: bytes,
        timer_key: str,
        input_digest: bytes,
        definition_digest: bytes,
        continuation: bytes,
        delay_ms: int,
    ) -> None:
        super().__init__(f"durable sleep suspended: {timer_key}")
        self.activation_id = activation_id
        self.attempt = attempt
        self.fence_token = fence_token
        self.timer_key = timer_key
        self.input_digest = input_digest
        self.definition_digest = definition_digest
        self.continuation = continuation
        self.delay_ms = delay_ms


class InvalidMappingError(AgentEventError):
    """A mapping's provider, outside id or user id was refused.

    Attributes:
        reason: What was wrong, such as an empty user id.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(
            f"Invalid mapping: {reason}. Pass a non-empty provider, outside id and user id.",
            code="INVALID_MAPPING",
        )
        self.reason = reason


class _ModelInputError(AGNT5Error):
    """Content a model call refused before reaching any provider.

    Private base of the three media errors. A durable model call records
    their failure as not retryable, since the same content fails the same
    way, and keeps their fields in the failure's data.
    """

    code = "model_input_error"
    retryable = False
    _fields: tuple = ()

    def error_data(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {"code": self.code}
        for name in self._fields:
            data[name] = getattr(self, name, None)
        return data


class InvalidDataContentError(_ModelInputError):
    """Content a model call can't read.

    Raised before any provider call for a file part with a missing or
    malformed media type, data that isn't valid base64, or a content list
    holding something other than part objects, such as a bare string. The
    name follows the AI SDK's error of the same name. Not retryable: the same
    content fails the same way.

    Attributes:
        code: ``"invalid_data_content"``.
        retryable: Always ``False``.
        content: The value that failed, when the SDK knows it; ``None`` when
            the check that refused it reported only a reason.
    """

    code = "invalid_data_content"
    retryable = False
    # ``content`` stays out of the failure's data: it may hold a file.

    def __init__(self, message: str, *, content: Any = None) -> None:
        super().__init__(message)
        self.content = content


class UnsupportedFunctionalityError(_ModelInputError):
    """A model call holds something its model, provider or message role can't take.

    Raised before any provider call, so a file part is never dropped
    silently: an image on a text-only model, a PDF on a provider that takes no
    files, or a file in a system message. The name follows the AI SDK's error
    of the same name. Not retryable.

    Attributes:
        code: ``"unsupported_functionality"``.
        retryable: Always ``False``.
        functionality: What was refused, such as ``"image/png input"``.
        provider: The provider that refused it, such as ``"Anthropic"``.
        model: The model, when the model is the reason; ``None`` when the
            provider or the message role is.
        tool_name: The tool whose output was refused, or ``None``.
    """

    code = "unsupported_functionality"
    retryable = False
    _fields = ("functionality", "provider", "model", "tool_name")

    def __init__(
        self,
        message: str,
        *,
        functionality: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        tool_name: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.functionality = functionality
        self.provider = provider
        self.model = model
        self.tool_name = tool_name


class FileTooLargeError(_ModelInputError):
    """A file part, or all the file parts of one model call, over AGNT5's limits.

    The limits are 20 MiB per file and 50 MiB per call, so media fits in a
    run's durable record. Raised before any provider call. Not retryable.

    Attributes:
        code: ``"file_too_large"``.
        retryable: Always ``False``.
        limit: Which limit was passed: ``"per-file"`` or ``"per-call"``.
        limit_bytes: That limit, in bytes.
        size_bytes: The file's size, or the call's total, in bytes.
    """

    code = "file_too_large"
    retryable = False
    _fields = ("limit", "limit_bytes", "size_bytes")

    def __init__(
        self,
        message: str,
        *,
        limit_bytes: int,
        size_bytes: int,
        limit: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.limit = limit
        self.limit_bytes = limit_bytes
        self.size_bytes = size_bytes


class _ApprovalPending(BaseException):
    """Internal signal: the platform holds these tool calls for approval.

    Raised when a keyed agent's call begins and the tool policy requires a
    person's approval. The call never started. The worker commits the wait for
    ``request_ids`` and ends the attempt; the run resumes once every request
    is answered. A ``BaseException``, like ``WaitingForUserInputException``, so
    no ``except Exception`` in a tool or an agent loop swallows it.
    """

    def __init__(self, request_ids: tuple, *, tool: str = "") -> None:
        super().__init__(f"waiting for approval of {len(request_ids)} tool call(s)")
        self.request_ids = tuple(request_ids)
        self.tool = tool


class _RecordedError(AGNT5Error):
    """A failure an earlier attempt of this run recorded, raised again on replay.

    A caller that handles a failure and carries on, such as an agent that
    hands a tool's error to the model, has acted on that error. When the run
    is replayed the work is not run again: this is raised with the recorded
    message, so the caller sees the error it saw the first time.
    """

    def __init__(
        self, message: str, *, error_type: str = "", account: Optional[dict[str, Any]] = None
    ) -> None:
        super().__init__(message)
        # The class name of the error first raised.
        self.error_type = error_type
        # What _account_failure said of it.
        self.account = account or {}
        # Whether it came from a read of lost state, which its message and its
        # class don't say.
        self.reads_lost_state = False


def _account_failure(error: BaseException) -> dict[str, Any]:
    """Why a user's connected account couldn't be used, as a failed call's event
    names it, or nothing for any other error."""
    if isinstance(error, _RecordedError):
        return dict(error.account)
    if not isinstance(error, CredentialBrokerError) or isinstance(error, BrokerRefusedError):
        return {}
    failure = {
        "reason": getattr(error, "reason", None),
        "provider": getattr(error, "provider", None),
        "missing_scopes": list(getattr(error, "missing_scopes", ())),
    }
    return {name: value for name, value in failure.items() if value} if failure["reason"] else {}


class _RunFailedEarlierError(ActivationError):
    """A replay of work whose error failed the run on an earlier attempt.

    The work isn't run again: the run fails again with this, which names the
    work, the error it first failed with and the record that error was first
    recorded in. It is the ``ActivationError`` (``UNKNOWN_OUTCOME``) such a
    replay raised before, so code that catches errors catches the same ones,
    with a message that says what happened instead of looking like a lost
    worker.
    """

    def __init__(
        self,
        message: str,
        *,
        cause: str,
        error_type: str,
        stable_key: str,
        activation_id: str,
        attempt: int,
    ) -> None:
        AGNT5Error.__init__(self, message)
        self.code = ActivationErrorCode.UNKNOWN_OUTCOME
        # The first error, and the record it was first recorded in, so a
        # replay of a call that this error failed in turn keeps them.
        self.cause = cause
        self.error_type = error_type
        self.stable_key = stable_key
        self.activation_id = activation_id
        self.attempt = attempt
        # Whether the first error came from a read of lost state.
        self.reads_lost_state = False


def _failure_code(error: BaseException) -> str:
    """The code a failed run or call reports for ``error``: its class name,
    or for a replayed failure the class of the error it first failed with, so
    both attempts of one failure report the same code."""

    if isinstance(error, (_RunFailedEarlierError, _RecordedError)) and error.error_type:
        return error.error_type
    return type(error).__name__


# Set on an error raised while recording durable state, whatever its type,
# so the error keeps its type and identity for the caller.
_CHECKPOINT_FAILURE = "_agnt5_checkpoint_failure"


def _mark_checkpoint_failure(error: BaseException) -> None:
    """Mark ``error`` as a failure to record durable state, not the work's own."""

    setattr(error, _CHECKPOINT_FAILURE, True)


def _is_checkpoint_failure(error: BaseException) -> bool:
    return bool(getattr(error, _CHECKPOINT_FAILURE, False))


def _reads_lost_state(error: BaseException) -> bool:
    """Whether ``error`` is a read of state that is lost, or comes from one.

    A task group can hold it, and code can raise its own error ``from`` it. An
    error raised without ``from`` is its own.
    """
    pending: list[BaseException | None] = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, _LostStateValueError):
            return True
        if (
            isinstance(current, (_RecordedError, _RunFailedEarlierError))
            and current.reads_lost_state
        ):
            return True
        pending.append(current.__cause__)
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
    return False


def _fails_the_run(error: BaseException) -> bool:
    """Whether an error ends the run, not just the call that raised it.

    A tool's own error is a result its caller, usually the model, can act on.
    These are not:

    - an error from recording the call, since the call may have run or this
      worker may no longer own the run;
    - a tool that had to pause for a person and couldn't, since a caller told
      it failed carries on as if the person had been asked;
    - a replay of a call whose error failed the run the first time;
    - a read of state that is lost, since a model told about it can't bring it
      back, and would go on without it.

    The agent and the activation client both decide with this, so a call's
    record and the agent's handling can't disagree.
    """

    return (
        isinstance(error, (ActivationError, ToolCannotPauseError, _RunFailedEarlierError))
        or _reads_lost_state(error)
        or _is_checkpoint_failure(error)
    )


class NotImplementedError(AGNT5Error):
    """Raised when a feature is not yet implemented."""

    pass


class WaitingForUserInputException(BaseException):
    """Raised when workflow needs to pause for user input.

    This exception is used internally by ctx.wait_for_user() to signal
    that a workflow execution should pause and wait for user input.

    IMPORTANT: This inherits from BaseException (not Exception) to prevent
    accidental catching by broad `except Exception:` blocks. This is the same
    pattern Python uses for KeyboardInterrupt and SystemExit.

    The platform catches this exception and:
    1. Saves the workflow checkpoint state
    2. Returns awaiting_user_input status to the client
    3. Presents the question and options to the user
    4. Resumes execution when user responds

    Attributes:
        question: The question to ask the user
        input_type: Type of input ("text", "approval", "select", or "multiselect")
        options: List of options for approval/select/multiselect inputs
        checkpoint_state: Current workflow state for resume
        pause_index: The index of this pause point (for multi-step HITL)
        step_name: The name of the wait_for_user step (e.g., "wait_for_user_0")
        step_correlation_id: Correlation ID for the step events
        agent_context: Optional agent execution state for agent-level HITL
            Contains: agent_name, iteration, messages, tool_results, pending_tool_call, etc.
        allow_custom: Whether to allow a free-text "Something else" option
        skippable: Whether the user can skip this input
    """

    def __init__(
        self,
        question: str,
        input_type: str,
        options: Optional[List[Dict]],
        checkpoint_state: Dict,
        pause_index: int = 0,
        agent_context: Optional[Dict] = None,
        step_name: Optional[str] = None,
        step_correlation_id: Optional[str] = None,
        allow_custom: bool = False,
        skippable: bool = False,
        checkpoint_metadata: Optional[Dict[str, str]] = None,
    ) -> None:
        """Initialize WaitingForUserInputException.

        Args:
            question: Question to ask the user
            input_type: Type of input - "text", "approval", "select", or "multiselect"
            options: List of option dicts (for approval/select/multiselect)
            checkpoint_state: Workflow state snapshot for resume
            pause_index: Index of this pause point (0-indexed, for multi-step HITL)
            agent_context: Optional agent execution state for resuming agents
                Required fields when provided:
                - agent_name: Name of the agent that paused
                - iteration: Current iteration number (0-indexed)
                - messages: LLM conversation history as list of dicts
                - tool_results: Partial tool results for current iteration
                - pending_tool_call: The HITL tool call awaiting response
                - all_tool_calls: All tool calls made so far
                - model_config: Model settings for resume
            step_name: Name of the wait_for_user step for event correlation
            step_correlation_id: Correlation ID for the step events
            allow_custom: Whether to allow a free-text "Something else" option
            skippable: Whether the user can skip this input
            checkpoint_metadata: Complete metadata needed to resume this pause
        """
        super().__init__(f"Waiting for user input: {question}")
        self.question = question
        self.input_type = input_type
        self.options = options or []
        self.checkpoint_state = checkpoint_state
        self.pause_index = pause_index
        self.agent_context = agent_context
        self.step_name = step_name
        self.step_correlation_id = step_correlation_id
        self.allow_custom = allow_custom
        self.skippable = skippable
        self.checkpoint_metadata = checkpoint_metadata or {}
