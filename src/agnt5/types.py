"""Type definitions for AGNT5 SDK."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Dict, List, Optional, TypeVar, Union

# Type aliases
JSON = Union[Dict[str, Any], List[Any], str, int, float, bool, None]
HandlerFunc = Callable[..., Awaitable[Any]]

T = TypeVar("T")


class BackoffType(str, Enum):
    """Backoff strategy for retry policies."""

    CONSTANT = "constant"
    LINEAR = "linear"
    EXPONENTIAL = "exponential"


@dataclass
class RetryPolicy:
    """Configuration for function retry behavior."""

    max_attempts: int = 3
    initial_interval_ms: int = 1000
    max_interval_ms: int = 60000

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.initial_interval_ms < 0:
            raise ValueError("initial_interval_ms must be non-negative")
        if self.max_interval_ms < self.initial_interval_ms:
            raise ValueError("max_interval_ms must be >= initial_interval_ms")


@dataclass
class BackoffPolicy:
    """Configuration for retry backoff strategy."""

    type: BackoffType = BackoffType.EXPONENTIAL
    multiplier: float = 2.0

    def __post_init__(self) -> None:
        if self.multiplier <= 0:
            raise ValueError("multiplier must be positive")


@dataclass
class TriggerSpec:
    """Typed trigger declaration attached to a component registration."""

    trigger_type: str
    event_name: str = ""
    trigger_id: str = ""
    filter_expression: str = ""
    input_mapping: str = ""
    batch_window_ms: int = 0
    delay_expression: str = ""
    key_field: str = ""
    """For an agent declared ``per="user"``: the payload field, as a dotted
    path, whose value names the user."""
    mapping_provider: str = ""
    """The provider whose verified mappings turn ``key_field``'s value into a
    user id. Empty when the value is the user id itself."""
    thread_field: str = ""
    """The payload field whose value groups events into one thread of the
    agent's instance. Empty: each event starts its own thread."""
    _from_webhook: bool = field(default=False, repr=False)
    """Whether ``webhook()`` declared it. A third party's payload can't be
    trusted to name a user, so an agent checks this at declaration."""


def _field(value: Optional[str]) -> str:
    return (value or "").strip()


def event(
    name: str,
    *,
    key: Optional[str] = None,
    mapping: Optional[str] = None,
    thread: Optional[str] = None,
    trigger_id: str = "",
    filter_expression: str = "",
    input_mapping: str = "",
    batch_window_ms: int = 0,
    delay_expression: str = "",
) -> TriggerSpec:
    """Declare a trigger on events your backend posts to ``POST /v1/events``.

    Args:
        name: The event name to match.
        key: For an agent declared ``per="user"``: the payload field, as a
            dotted path, that names the user. Your backend is trusted to name
            users, so the value is the user id unless ``mapping`` is set.
        mapping: The provider whose verified mappings resolve ``key``'s value.
        thread: The payload field whose value names the event's thread on the
            agent's instance. Omitted, each event starts a thread.

    Workflows ignore ``key``, ``mapping`` and ``thread``.
    """

    event_name = name.strip()
    if not event_name:
        raise ValueError("event trigger name is required")
    return TriggerSpec(
        trigger_id=trigger_id,
        trigger_type="event",
        event_name=event_name,
        filter_expression=filter_expression,
        input_mapping=input_mapping,
        batch_window_ms=batch_window_ms,
        delay_expression=delay_expression,
        key_field=_field(key),
        mapping_provider=_field(mapping).lower(),
        thread_field=_field(thread),
    )


def webhook(
    source: str,
    *,
    event: str,
    key: Optional[str] = None,
    mapping: Optional[str] = None,
    thread: Optional[str] = None,
    trigger_id: str = "",
    filter_expression: str = "",
    input_mapping: str = "",
    batch_window_ms: int = 0,
    delay_expression: str = "",
) -> TriggerSpec:
    """Declare a webhook-event trigger for a workflow.

    Webhook deliveries arriving at
    ``POST /v1/webhooks/{source}/{integration_id}`` are dispatched as
    events with name ``{source}.{event}``. The runtime gateway emits
    that exact event name in ``run.queued.metadata.event_type``, so
    declaring ``webhook("sentry", event="issue.created")`` subscribes
    the workflow to ``sentry.issue.created``.

    Args:
        source: Webhook source. One of ``standard``, ``sentry``,
            ``stripe``, ``github``, ``slack`` (lowercased).
        event: Event identifier within the source. For Sentry use
            ``"<resource>.<action>"`` (e.g. ``"issue.created"``); for
            GitHub use ``"<event>.<action>"`` (e.g.
            ``"issues.opened"``); for Stripe use the body ``type``
            (e.g. ``"payment_intent.succeeded"``); for Slack use the
            event-callback type (e.g. ``"app_mention"``); for Standard
            Webhooks publishers, use the ``webhook-event`` header
            value.
        key: For an agent declared ``per="user"``: the payload field, as a
            dotted path, whose value identifies the person, such as
            ``"sender.login"``. It must come with ``mapping``.
        mapping: The provider whose verified mappings turn ``key``'s value
            into a user id, such as ``"github"``. It must be ``source``
            itself. Set them with ``client.mappings``.
        thread: The payload field whose value names the event's thread on the
            agent's instance, such as ``"pull_request.id"``. Omitted, each
            event starts a thread.

    Workflows ignore ``key``, ``mapping`` and ``thread``.
    """

    src = source.strip().lower()
    evt = event.strip()
    if not src:
        raise ValueError("webhook source is required")
    if not evt:
        raise ValueError("webhook event is required")
    mapping_provider = _field(mapping).lower()
    # The runtime resolves a webhook's key only through the mappings of the
    # provider that delivered it, so another provider's mapping never matches.
    if mapping_provider and mapping_provider != src:
        raise ValueError(
            f"webhook({src!r}) can't use mapping {mapping_provider!r}: a webhook's key "
            f"is resolved through its own provider's mappings; pass mapping={src!r}"
        )
    return TriggerSpec(
        trigger_id=trigger_id,
        trigger_type="event",
        event_name=f"{src}.{evt}",
        filter_expression=filter_expression,
        input_mapping=input_mapping,
        batch_window_ms=batch_window_ms,
        delay_expression=delay_expression,
        key_field=_field(key),
        mapping_provider=mapping_provider,
        thread_field=_field(thread),
        _from_webhook=True,
    )


@dataclass
class FunctionConfig:
    """Configuration for a function handler."""

    name: str
    handler: HandlerFunc
    retries: Optional[RetryPolicy] = None
    backoff: Optional[BackoffPolicy] = None
    timeout_ms: Optional[int] = None
    input_schema: Optional[Dict[str, Any]] = None
    output_schema: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, str]] = None
    # Whether the handler takes a FunctionContext as its first argument. A
    # handler written without `ctx` is called with its inputs only.
    needs_context: bool = True


@dataclass
class WorkflowConfig:
    """Configuration for a workflow handler."""

    name: str
    handler: HandlerFunc
    input_schema: Optional[Dict[str, Any]] = None
    output_schema: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, str]] = None
    triggers: Optional[List[TriggerSpec]] = None
