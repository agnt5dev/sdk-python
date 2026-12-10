"""Handles on a keyed agent's instances, from the customer's backend (preview).

``client.agent(name)`` names an agent, ``.instance(key)`` one of its
instances and ``.user(user_id)`` a ``user`` agent's instance for that user.
Getting a handle sends nothing; ``send`` adds an event to the instance's
inbox and returns once the gateway has accepted it, without waiting for a run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Tuple, Union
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


def _trimmed(key: str, name: str) -> str:
    if not isinstance(key, str):
        raise TypeError(f"{name} must be a string, not {type(key).__name__}")
    trimmed = key.strip()
    if not trimmed:
        raise ValueError(f"{name} must not be empty")
    return trimmed


def _segment(key: str) -> str:
    # The key may hold "/", so it is one encoded path segment; the gateway
    # decodes it. quote() leaves "." and "..", which URL joining would drop
    # as dot segments, so a dot-only key is encoded too.
    segment = quote(key, safe="")
    if segment in (".", ".."):
        segment = segment.replace(".", "%2E")
    return segment


def _body(content: Union[str, Mapping[str, Any]]) -> Any:
    # The gateway makes a string the event's {"message": ...} and takes a
    # mapping as the event's data, so both go as they are.
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        return dict(content)
    raise TypeError(f"content must be a string or a mapping, not {type(content).__name__}")


def _request(
    client: Union["Client", "AsyncClient"],
    path: str,
    content: Union[str, Mapping[str, Any]],
    thread_id: Optional[str],
    idempotency_key: Optional[str],
) -> Tuple[str, Dict[str, str], Any]:
    body = _body(content)
    # An event isn't pinned to the deployment this code runs in, as a run
    # isn't: only a deployment the client was given names one.
    headers = client._build_headers(session_id=thread_id, include_ambient_deployment_id=False)
    # One key for the whole call, made before the request, so sending the
    # same request again is the same event.
    headers["Idempotency-Key"] = idempotency_key if idempotency_key is not None else uuid4().hex
    return urljoin(client.gateway_url + "/", path), headers, body


def _accepted(response: httpx.Response) -> AcceptedEvent:
    if response.is_success:
        return AcceptedEvent(event_id=response.json()["event_id"])
    raise _refusal(response)


def _refusal(response: httpx.Response) -> AgentInstanceError:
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
        return KeyKindMismatchError(str(body.get("key_kind") or "unknown"))
    if code in _UNAVAILABLE_REASONS:
        return AgentInstancesUnavailableError(_UNAVAILABLE_REASONS[code])
    error = body.get("error")
    if status == 404 and code is None and not error:
        # A runtime older than the events route has no such path, and answers
        # with its bare not-found. A gateway that serves the route always says
        # why, such as COMPONENT_NOT_FOUND for an agent it doesn't know.
        return AgentInstancesUnavailableError("unsupported_runtime")

    message = f"The gateway refused the event with HTTP {status}"
    if error:
        message = f"{message}: {error}"
    return AgentInstanceError(message, code=code, retryable=status >= 500 or status == 429)


class AgentProxy:
    """A keyed agent, through ``Client``. Getting one sends nothing."""

    def __init__(self, client: "Client", name: str) -> None:
        self._client = client
        self._name = name

    def instance(self, key: str) -> "AgentInstanceProxy":
        """The agent's instance for ``key``, such as a repository.

        Surrounding whitespace is trimmed. Sends nothing, so a key that
        doesn't fit the agent's key kind is refused by the first call, with
        ``KeyKindMismatchError``.

        Raises:
            ValueError: The key is empty after trimming.
        """
        return AgentInstanceProxy(self._client, self._name, _trimmed(key, "key"))

    def user(self, user_id: str) -> "AgentUserProxy":
        """A ``user`` agent's instance for ``user_id``. Sends nothing.

        Raises:
            ValueError: The user id is empty after trimming.
        """
        return AgentUserProxy(self._client, self._name, _trimmed(user_id, "user_id"))


class AgentInstanceProxy:
    """One instance of a keyed agent, through ``Client``."""

    _route = "instances"

    def __init__(self, client: "Client", name: str, key: str) -> None:
        self._client = client
        self._name = name
        self._key = key

    def _path(self) -> str:
        # The agent's name goes as it does on every other route.
        return f"v1/agents/{self._name}/{self._route}/{_segment(self._key)}/events"

    def send(
        self,
        content: Union[str, Mapping[str, Any]],
        *,
        thread_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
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
        url, headers, body = _request(
            self._client, self._path(), content, thread_id, idempotency_key
        )
        return _accepted(self._client._client.post(url, json=body, headers=headers))


class AgentUserProxy(AgentInstanceProxy):
    """A ``user`` agent's instance for one user, through ``Client``."""

    _route = "users"


class AsyncAgentProxy:
    """A keyed agent, through ``AsyncClient``. Getting one sends nothing."""

    def __init__(self, client: "AsyncClient", name: str) -> None:
        self._client = client
        self._name = name

    def instance(self, key: str) -> "AsyncAgentInstanceProxy":
        """The agent's instance for ``key``, as ``AgentProxy.instance``."""
        return AsyncAgentInstanceProxy(self._client, self._name, _trimmed(key, "key"))

    def user(self, user_id: str) -> "AsyncAgentUserProxy":
        """A ``user`` agent's instance for ``user_id``, as ``AgentProxy.user``."""
        return AsyncAgentUserProxy(self._client, self._name, _trimmed(user_id, "user_id"))


class AsyncAgentInstanceProxy:
    """One instance of a keyed agent, through ``AsyncClient``."""

    _route = "instances"

    def __init__(self, client: "AsyncClient", name: str, key: str) -> None:
        self._client = client
        self._name = name
        self._key = key

    def _path(self) -> str:
        return f"v1/agents/{self._name}/{self._route}/{_segment(self._key)}/events"

    async def send(
        self,
        content: Union[str, Mapping[str, Any]],
        *,
        thread_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
    ) -> AcceptedEvent:
        """Send an event to the instance (preview), as ``AgentInstanceProxy.send``."""
        url, headers, body = _request(
            self._client, self._path(), content, thread_id, idempotency_key
        )
        http = await self._client._ensure_client()
        return _accepted(await http.post(url, json=body, headers=headers))


class AsyncAgentUserProxy(AsyncAgentInstanceProxy):
    """A ``user`` agent's instance for one user, through ``AsyncClient``."""

    _route = "users"
