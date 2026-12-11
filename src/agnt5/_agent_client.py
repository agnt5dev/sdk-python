"""Handles on a keyed agent's instances, from the customer's backend (preview).

``client.agent(name)`` names an agent, ``.instance(key)`` one of its
instances and ``.user(user_id)`` a ``user`` agent's instance for that user.
Getting a handle sends nothing; ``send`` adds an event to the instance's
inbox and returns once the gateway has accepted it, without waiting for a run.

The sync and async handles share everything but the HTTP call: the request
is built and the answer read in ``_InstanceHandle``, so the two can't drift.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar
from urllib.parse import quote, urljoin
from uuid import uuid4

import httpx

from .exceptions import (
    _INSTANCES_UNAVAILABLE_CODES,
    AgentInstanceError,
    AgentInstancesUnavailableError,
    KeyKindMismatchError,
)

if TYPE_CHECKING:
    from ._outbox import AsyncOutbox, Outbox
    from .client import AsyncClient, Client

__all__ = [
    "AcceptedEvent",
    "AgentInstanceProxy",
    "AgentProxy",
    "AgentUserProxy",
    "AsyncAgentInstanceProxy",
    "AsyncAgentProxy",
    "AsyncAgentUserProxy",
]


@dataclass(frozen=True)
class AcceptedEvent:
    """An event the instance's inbox accepted."""

    event_id: str
    """The event's id."""


# The reason for each API code that says the agent can't take events here.
# "not_an_instance" is decided inside a run, so no API call answers it.
_UNAVAILABLE_REASONS = {
    code: reason
    for reason, code in _INSTANCES_UNAVAILABLE_CODES.items()
    if reason != "not_an_instance"
}


def _trimmed(key: str, argument: str) -> str:
    if not isinstance(key, str):
        raise TypeError(f"{argument} must be a string, not {type(key).__name__}")
    trimmed = key.strip()
    if not trimmed:
        raise ValueError(f"{argument} must not be empty")
    return trimmed


def _segment(key: str) -> str:
    # The key may hold "/", so it is one encoded path segment; the gateway
    # decodes it. quote() leaves "." and "..", which URL joining would drop
    # as dot segments, so a dot-only key is encoded too.
    segment = quote(key, safe="")
    if segment in (".", ".."):
        segment = segment.replace(".", "%2E")
    return segment


def _body(content: str | Mapping[str, Any]) -> Any:
    # The gateway makes a string the event's {"message": ...} and takes a
    # mapping as the event's data, so both go as they are.
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        return dict(content)
    raise TypeError(f"content must be a string or a mapping, not {type(content).__name__}")


def _refusal(
    response: httpx.Response, agent: str, key: str, *, what: str = "the event"
) -> AgentInstanceError:
    status = response.status_code
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        body = {}
    code = body.get("error_code")
    code = code if isinstance(code, str) and code else None

    if code == "KEY_KIND_MISMATCH":
        return KeyKindMismatchError(str(body.get("key_kind") or "unknown"), agent=agent, key=key)
    if code in _UNAVAILABLE_REASONS:
        return AgentInstancesUnavailableError(_UNAVAILABLE_REASONS[code])
    error = body.get("error")
    if status == 404 and code is None and not error:
        # A runtime older than the events route has no such path, and answers
        # with its bare not-found. A gateway that serves the route always says
        # why, such as COMPONENT_NOT_FOUND for an agent it doesn't know.
        return AgentInstancesUnavailableError("unsupported_runtime")

    message = f"The gateway refused {what} for agent {agent!r}, key {key!r}, with HTTP {status}"
    if error:
        message = f"{message}: {error}"
    return AgentInstanceError(message, code=code, retryable=status >= 500 or status == 429)


class _InstanceHandle:
    """Everything an instance handle does but the HTTP call, for both clients."""

    _route: ClassVar[str] = "instances"

    def __init__(self, client: Client | AsyncClient, name: str, key: str) -> None:
        self._client = client
        self._name = name
        self._key = key

    def _request_parts(
        self,
        content: str | Mapping[str, Any],
        thread_id: str | None,
        idempotency_key: str | None,
    ) -> tuple[str, dict[str, str], Any]:
        """The URL, headers and JSON body of one ``send``."""
        body = _body(content)
        # The agent's name goes as it does on every other route.
        path = f"v1/agents/{self._name}/{self._route}/{_segment(self._key)}/events"
        # An event isn't pinned to the deployment this code runs in, as a run
        # isn't: only a deployment the client was given names one.
        headers = self._client._build_headers(
            session_id=thread_id, include_ambient_deployment_id=False
        )
        # One key for the whole call, made before the request, so sending the
        # same request again is the same event.
        headers["Idempotency-Key"] = idempotency_key if idempotency_key is not None else uuid4().hex
        return urljoin(self._client.gateway_url + "/", path), headers, body

    def _outbox_parts(self) -> tuple[Any, str, str, str]:
        return self._client, self._name, self._key, self._route

    def _accepted(self, response: httpx.Response) -> AcceptedEvent:
        if response.is_success:
            return AcceptedEvent(event_id=response.json()["event_id"])
        raise _refusal(response, self._name, self._key)


class AgentProxy:
    """A keyed agent, through ``Client``. Getting one sends nothing."""

    def __init__(self, client: Client, name: str) -> None:
        self._client = client
        self._name = name

    def instance(self, key: str) -> AgentInstanceProxy:
        """The agent's instance for ``key``, such as a repository.

        Surrounding whitespace is trimmed. Sends nothing, so a key that
        doesn't fit the agent's key kind is refused by the first call, with
        ``KeyKindMismatchError``.

        Raises:
            ValueError: The key is empty after trimming.
        """
        return AgentInstanceProxy(self._client, self._name, _trimmed(key, "key"))

    def user(self, user_id: str) -> AgentUserProxy:
        """A ``user`` agent's instance for ``user_id``. Sends nothing.

        Raises:
            ValueError: The user id is empty after trimming.
        """
        return AgentUserProxy(self._client, self._name, _trimmed(user_id, "user_id"))


class AgentInstanceProxy(_InstanceHandle):
    """One instance of a keyed agent, through ``Client``."""

    _client: Client

    def __init__(self, client: Client, name: str, key: str) -> None:
        super().__init__(client, name, key)

    def send(
        self,
        content: str | Mapping[str, Any],
        *,
        thread_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> AcceptedEvent:
        """Send an event to the instance (preview).

        Returns once the event is accepted, without waiting for a run. The
        instance is created on its first event.

        Args:
            content: A string becomes the event's ``{"message": content}``;
                a mapping is the event's data, unchanged.
            thread_id: The thread it joins; ``None`` joins the instance's
                ongoing thread.
            idempotency_key: The event's id, so sending it again adds
                nothing and returns the same event. ``None`` generates one for
                this call.

        Raises:
            KeyKindMismatchError: The key doesn't fit the agent's key kind.
            AgentInstancesUnavailableError: The agent keeps no instances, the
                project doesn't have them, or the runtime doesn't serve this
                route.
            AgentInstanceError: Any other refusal, with the API's ``code``;
                ``retryable`` for a 429 or a 5xx.
        """
        url, headers, body = self._request_parts(content, thread_id, idempotency_key)
        return self._accepted(self._client._client.post(url, json=body, headers=headers))


    @property
    def outbox(self) -> Outbox:
        """The messages this instance sent (preview): ``list``, ``get`` and
        ``retry``. A user handle's outbox is its ``user`` instance's."""
        from ._outbox import Outbox

        return Outbox(*self._outbox_parts())


class AgentUserProxy(AgentInstanceProxy):
    """A ``user`` agent's instance for one user, through ``Client``."""

    _route = "users"


class AsyncAgentProxy:
    """A keyed agent, through ``AsyncClient``. Getting one sends nothing."""

    def __init__(self, client: AsyncClient, name: str) -> None:
        self._client = client
        self._name = name

    def instance(self, key: str) -> AsyncAgentInstanceProxy:
        """The agent's instance for ``key``, as ``AgentProxy.instance``."""
        return AsyncAgentInstanceProxy(self._client, self._name, _trimmed(key, "key"))

    def user(self, user_id: str) -> AsyncAgentUserProxy:
        """A ``user`` agent's instance for ``user_id``, as ``AgentProxy.user``."""
        return AsyncAgentUserProxy(self._client, self._name, _trimmed(user_id, "user_id"))


class AsyncAgentInstanceProxy(_InstanceHandle):
    """One instance of a keyed agent, through ``AsyncClient``."""

    _client: AsyncClient

    def __init__(self, client: AsyncClient, name: str, key: str) -> None:
        super().__init__(client, name, key)

    async def send(
        self,
        content: str | Mapping[str, Any],
        *,
        thread_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> AcceptedEvent:
        """Send an event to the instance (preview), as ``AgentInstanceProxy.send``."""
        url, headers, body = self._request_parts(content, thread_id, idempotency_key)
        http = await self._client._ensure_client()
        return self._accepted(await http.post(url, json=body, headers=headers))


    @property
    def outbox(self) -> AsyncOutbox:
        """The messages this instance sent (preview), as
        ``AgentInstanceProxy.outbox``; its calls are awaited."""
        from ._outbox import AsyncOutbox

        return AsyncOutbox(*self._outbox_parts())


class AsyncAgentUserProxy(AsyncAgentInstanceProxy):
    """A ``user`` agent's instance for one user, through ``AsyncClient``."""

    _route = "users"
