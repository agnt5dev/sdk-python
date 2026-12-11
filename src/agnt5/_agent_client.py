"""Handles on a keyed agent's instances, from the customer's backend (preview).

``client.agent(name)`` names an agent, ``.instance(key)`` one of its
instances and ``.user(user_id)`` a ``user`` agent's instance for that user.
Getting a handle sends nothing; ``send`` adds an event to the instance's
inbox and returns once the gateway has accepted it, without waiting for a run.
``create`` creates the instance with its principals, ``set_principals``
replaces them, and ``approvals`` lists and answers the instance's approval
requests.

The sync and async handles share everything but the HTTP call: the request
is built and the answer read in ``_InstanceHandle``, so the two can't drift.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar
from urllib.parse import quote, urljoin
from uuid import uuid4

import httpx

from ._approvals import AsyncInstanceApprovals, InstanceApprovals
from .exceptions import (
    _INSTANCES_UNAVAILABLE_CODES,
    AgentInstanceError,
    AgentInstancesUnavailableError,
    InstanceExistsError,
    InstanceNotFoundError,
    InvalidInstanceRequestError,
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
    "Instance",
    "Principal",
]


@dataclass(frozen=True)
class AcceptedEvent:
    """An event the instance's inbox accepted."""

    event_id: str
    """The event's id."""


@dataclass(frozen=True)
class Principal:
    """One of an instance's principals: a person it works for."""

    user_id: str
    """Your id for the person."""

    role: str
    """A label you give the person, such as ``"maintainer"``. The runtime
    treats every principal alike and only records the role."""


@dataclass(frozen=True)
class Instance:
    """An agent instance, as the runtime holds it."""

    key: str | None
    """The instance's key, such as a repository; ``None`` for an ``agent``
    instance."""

    key_kind: str
    """The agent's key kind, such as ``"resource"`` or ``"user"``."""

    generation: int
    """Counts up each time the key's instance is deleted and created again."""

    principals: tuple[Principal, ...]
    """The people it works for. A ``user`` instance's one principal is its user."""


def _principals(principals: Sequence[Principal]) -> list[dict[str, str]]:
    if isinstance(principals, (str, bytes, Mapping)):
        raise TypeError("principals must be a sequence of Principal")
    wire = []
    for principal in principals:
        if not isinstance(principal, Principal):
            raise TypeError(
                f"principals must be a sequence of Principal, not {type(principal).__name__}"
            )
        wire.append({"user_id": principal.user_id, "role": principal.role})
    return wire


def _instance(body: Mapping[str, Any]) -> Instance:
    return Instance(
        key=body.get("key"),
        key_kind=str(body.get("key_kind", "")),
        generation=int(body.get("generation", 1)),
        principals=tuple(
            Principal(user_id=str(p["user_id"]), role=str(p["role"]))
            for p in body.get("principals") or ()
        ),
    )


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
    response: httpx.Response, agent: str, key: str, what: str = "the event"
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
    if code == "INVALID_INSTANCE_REQUEST":
        return InvalidInstanceRequestError(
            str(body.get("error") or "The runtime refused the request"),
            reason=str(body.get("reason") or "invalid"),
        )
    if code == "INVALID_INBOX_ITEM":
        # A key, or an event's body, the runtime refuses: the events route's
        # code, which the create and principals routes share for a key.
        return InvalidInstanceRequestError(
            str(body.get("error") or "The runtime refused the key or the event"),
            reason="invalid_inbox_item",
            code=code,
        )
    if code == "INSTANCE_EXISTS":
        return InstanceExistsError(int(body.get("generation") or 1), agent=agent, key=key)
    if code == "INSTANCE_NOT_FOUND":
        return InstanceNotFoundError(agent=agent, key=key)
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

    def _url(self, resource: str) -> str:
        # The agent's name goes as it does on every other route.
        path = f"v1/agents/{self._name}/{self._route}/{_segment(self._key)}/{resource}"
        return urljoin(self._client.gateway_url + "/", path)

    def _request_parts(
        self,
        content: str | Mapping[str, Any],
        thread_id: str | None,
        idempotency_key: str | None,
    ) -> tuple[str, dict[str, str], Any]:
        """The URL, headers and JSON body of one ``send``."""
        body = _body(content)
        # An event isn't pinned to the deployment this code runs in, as a run
        # isn't: only a deployment the client was given names one.
        headers = self._client._build_headers(
            session_id=thread_id, include_ambient_deployment_id=False
        )
        # One key for the whole call, made before the request, so sending the
        # same request again is the same event.
        headers["Idempotency-Key"] = idempotency_key if idempotency_key is not None else uuid4().hex
        return self._url("events"), headers, body

    def _outbox_parts(self) -> tuple[Any, str, str, str]:
        return self._client, self._name, self._key, self._route

    def _accepted(self, response: httpx.Response) -> AcceptedEvent:
        if response.is_success:
            return AcceptedEvent(event_id=response.json()["event_id"])
        raise _refusal(response, self._name, self._key)

    def _principals_parts(
        self, principals: Sequence[Principal], suffix: str = ""
    ) -> tuple[str, dict[str, str], Any]:
        """The URL, headers and JSON body of a ``create`` or, with the
        ``/principals`` suffix, a ``set_principals``.

        A user handle goes through the users route, so an agent keyed by
        anything but user refuses it rather than taking the user id as its key.
        """
        path = f"v1/agents/{self._name}/{self._route}/{_segment(self._key)}{suffix}"
        headers = self._client._build_headers(include_ambient_deployment_id=False)
        body = {"principals": _principals(principals)}
        return urljoin(self._client.gateway_url + "/", path), headers, body

    def _create_parts(self, principals: Sequence[Principal]) -> tuple[str, dict[str, str], Any]:
        url, headers, body = self._principals_parts(principals)
        # The same request sent again, such as by a retrying proxy, answers
        # as the first did rather than as a second create.
        headers["Idempotency-Key"] = uuid4().hex
        return url, headers, body

    def _changed(self, response: httpx.Response, what: str) -> httpx.Response:
        if response.is_success:
            return response
        try:
            coded = isinstance(response.json().get("error_code"), str)
        except (ValueError, AttributeError):
            coded = False
        # A runtime older than these routes answers a create with the events
        # route's not-found and a replace with 405, neither with a code.
        if response.status_code in (404, 405) and not coded:
            raise AgentInstancesUnavailableError("unsupported_runtime")
        raise _refusal(response, self._name, self._key, what)

    def _created(self, response: httpx.Response) -> Instance:
        return _instance(self._changed(response, "the create").json())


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

    @property
    def approvals(self) -> InstanceApprovals:
        """The instance's approval requests (preview). Sends nothing."""
        return InstanceApprovals(self._client, self._url("approvals"))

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

    def create(self, *, principals: Sequence[Principal] = ()) -> Instance:
        """Create the instance, naming its principals (preview).

        An instance is also created by its first event, with no principals;
        ``create`` names them before any event.

        Args:
            principals: The people the instance works for, each one of your
                user ids with a role you give it. Not allowed on a ``user``
                instance, whose one principal is its user.

        Returns:
            The new instance, with its generation and principals.

        Raises:
            InstanceExistsError: The key already has a live instance.
            InvalidInstanceRequestError: The runtime refused a principal, a
                role or the list, or principals on a ``user`` instance.
            KeyKindMismatchError: The key doesn't fit the agent's key kind.
            AgentInstancesUnavailableError: The agent keeps no instances, the
                project doesn't have them, or the runtime doesn't serve this
                call.
            AgentInstanceError: Any other refusal, with the API's ``code``.
            TypeError: A principal isn't a ``Principal``.
        """
        url, headers, body = self._create_parts(principals)
        return self._created(self._client._client.post(url, json=body, headers=headers))

    def set_principals(self, principals: Sequence[Principal]) -> None:
        """Replace the instance's principals with ``principals`` (preview).

        Returns once the new list is committed. It applies from the next run
        that starts; a run already active keeps the list it started with.
        Works on every key kind but ``user``.

        Raises:
            InstanceNotFoundError: The key has no instance.
            InvalidInstanceRequestError: The runtime refused a principal, a
                role or the list, or the instance is a ``user`` instance.
            KeyKindMismatchError: The key doesn't fit the agent's key kind.
            AgentInstancesUnavailableError: As for ``create``.
            AgentInstanceError: Any other refusal, with the API's ``code``.
            TypeError: A principal isn't a ``Principal``.
        """
        url, headers, body = self._principals_parts(principals, "/principals")
        self._changed(
            self._client._client.put(url, json=body, headers=headers), "the principals change"
        )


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

    @property
    def approvals(self) -> AsyncInstanceApprovals:
        """The instance's approval requests (preview). Sends nothing."""
        return AsyncInstanceApprovals(self._client, self._url("approvals"))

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

    async def create(self, *, principals: Sequence[Principal] = ()) -> Instance:
        """Create the instance with its principals (preview), as ``AgentInstanceProxy.create``."""
        url, headers, body = self._create_parts(principals)
        http = await self._client._ensure_client()
        return self._created(await http.post(url, json=body, headers=headers))

    async def set_principals(self, principals: Sequence[Principal]) -> None:
        """Replace the principals (preview), as ``AgentInstanceProxy.set_principals``."""
        url, headers, body = self._principals_parts(principals, "/principals")
        http = await self._client._ensure_client()
        self._changed(await http.put(url, json=body, headers=headers), "the principals change")


    @property
    def outbox(self) -> AsyncOutbox:
        """The messages this instance sent (preview), as
        ``AgentInstanceProxy.outbox``; its calls are awaited."""
        from ._outbox import AsyncOutbox

        return AsyncOutbox(*self._outbox_parts())


class AsyncAgentUserProxy(AsyncAgentInstanceProxy):
    """A ``user`` agent's instance for one user, through ``AsyncClient``."""

    _route = "users"
