"""Handles on a keyed agent's instances, from the customer's backend (preview).

``client.agent(name)`` names an agent, ``.instance(key)`` one of its
instances and ``.user(user_id)`` a ``user`` agent's instance for that user.
Getting a handle sends nothing; ``send`` adds an event to the instance's
inbox and returns once the gateway has accepted it, without waiting for a run.
``crons`` sets, lists and cancels the instance's recurring crons.

The sync and async handles share everything but the HTTP call: the request
is built and the answer read in ``_InstanceHandle``, so the two can't drift.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, ClassVar, Optional, get_args
from urllib.parse import quote, urljoin
from uuid import uuid4

import httpx

from .agent.crons import Cron, MissedFire
from .exceptions import (
    _INSTANCES_UNAVAILABLE_CODES,
    AgentInstanceError,
    AgentInstancesUnavailableError,
    AGNT5Error,
    CronLimitError,
    CronNotFoundError,
    CronTooLargeError,
    InvalidCronError,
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
    "AsyncCrons",
    "Crons",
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


def _error_body(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        body = None
    return body if isinstance(body, dict) else {}


def _refusal(
    response: httpx.Response, agent: str, key: str, what: str = "the event"
) -> AgentInstanceError:
    status = response.status_code
    body = _error_body(response)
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

    def _accepted(self, response: httpx.Response) -> AcceptedEvent:
        if response.is_success:
            return AcceptedEvent(event_id=response.json()["event_id"])
        raise _refusal(response, self._name, self._key)


_MISSED_FIRES = frozenset(get_args(MissedFire))

# Python before 3.11 reads neither a trailing "Z" nor more than six digits of
# a second's fraction, and the gateway may send either.
_INSTANT = re.compile(r"^(?P<base>[^.]+?)(?:\.(?P<fraction>\d+))?(?P<zone>Z|[+-]\d{2}:\d{2})?$")


def _instant(value: Any) -> Optional[datetime]:
    """An RFC 3339 instant from the gateway, in UTC; ``None`` stays ``None``."""
    if value is None:
        return None
    match = _INSTANT.match(str(value))
    if match is None:
        raise ValueError(f"not an RFC 3339 instant: {value!r}")
    text = match["base"]
    if match["fraction"]:
        text += "." + match["fraction"][:6].ljust(6, "0")
    zone = match["zone"]
    text += "+00:00" if zone in (None, "Z") else zone
    return datetime.fromisoformat(text).astimezone(timezone.utc)


def _cron_from_json(body: Mapping[str, Any]) -> Cron:
    content = body.get("content")
    return Cron(
        key=body["key"],
        cron=body["cron"],
        timezone=body["timezone"],
        content=content if isinstance(content, Mapping) else {},
        thread_id=body.get("thread_id") or None,
        missed=body.get("missed") or "fire_once",
        version=int(body.get("version") or 0),
        next_occurrence_at=_instant(body.get("next_occurrence_at")),
        last_fired_at=_instant(body.get("last_fired_at")),
        set_by_run_id=body.get("set_by_run_id") or None,
    )


def _cron_key(key: Any) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a string, not {type(key).__name__}")
    if not key:
        raise ValueError("key must not be empty")
    return key


class _CronsHandle:
    """Everything ``crons`` does but the HTTP call, for both clients."""

    def __init__(self, instance: _InstanceHandle) -> None:
        self._instance = instance

    def _url(self, cron_key: Optional[str] = None) -> str:
        instance = self._instance
        path = f"v1/agents/{instance._name}/{instance._route}/{_segment(instance._key)}/crons"
        if cron_key is not None:
            path = f"{path}/{_segment(cron_key)}"
        return urljoin(instance._client.gateway_url + "/", path)

    def _headers(self) -> dict[str, str]:
        # A cron isn't pinned to the deployment this code runs in, as an
        # event isn't.
        return self._instance._client._build_headers(include_ambient_deployment_id=False)

    def _set_parts(
        self,
        key: str,
        cron: str,
        timezone: str,
        content: str | Mapping[str, Any],
        thread_id: str | None,
        missed: MissedFire,
        idempotency_key: str | None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """The URL, headers and JSON body of one ``set``."""
        _cron_key(key)
        for name, value in (("cron", cron), ("timezone", timezone)):
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string, not {type(value).__name__}")
        if thread_id is not None and (not isinstance(thread_id, str) or not thread_id):
            raise ValueError("thread_id must be a non-empty string or None")
        if missed not in _MISSED_FIRES:
            raise ValueError(f'missed must be "fire_once" or "skip", not {missed!r}')
        body: dict[str, Any] = {
            "cron": cron,
            "timezone": timezone,
            "content": _body(content),
            "missed": missed,
        }
        if thread_id is not None:
            body["thread_id"] = thread_id
        headers = self._headers()
        # One key for the whole call, made before the request, so sending the
        # same request again sets the cron once.
        headers["Idempotency-Key"] = idempotency_key if idempotency_key is not None else uuid4().hex
        return self._url(key), headers, body

    def _refused(self, response: httpx.Response, cron_key: Optional[str]) -> AGNT5Error:
        body = _error_body(response)
        code = body.get("error_code")
        if code == "INVALID_CRON":
            return InvalidCronError(str(body.get("reason") or body.get("error") or "refused"))
        if code == "CRON_LIMIT_REACHED":
            return CronLimitError(int(body.get("limit") or 0))
        if code == "CRON_TOO_LARGE":
            return CronTooLargeError(
                int(body.get("size_bytes") or 0), int(body.get("limit_bytes") or 0)
            )
        if code == "CRON_NOT_FOUND":
            return CronNotFoundError(str(body.get("key") or cron_key or ""))
        if code == "CRONS_NOT_ENABLED":
            return AgentInstancesUnavailableError(
                "unsupported_runtime",
                "Crons aren't enabled on this runtime: the feature is off there, "
                "or the runtime is older than this SDK.",
            )
        what = "the crons request" if cron_key is None else f"the cron {cron_key!r}"
        return _refusal(response, self._instance._name, self._instance._key, what)

    def _cron(self, response: httpx.Response, cron_key: str) -> Cron:
        if response.is_success:
            return _cron_from_json(response.json())
        raise self._refused(response, cron_key)

    def _crons(self, response: httpx.Response) -> list[Cron]:
        if response.is_success:
            return [_cron_from_json(cron) for cron in response.json().get("crons") or []]
        raise self._refused(response, None)


class Crons(_CronsHandle):
    """The recurring crons of one agent instance, through ``Client``."""

    _instance: AgentInstanceProxy

    def set(
        self,
        key: str,
        *,
        cron: str,
        timezone: str,
        content: str | Mapping[str, Any],
        thread_id: str | None = None,
        missed: MissedFire = "fire_once",
        idempotency_key: str | None = None,
    ) -> Cron:
        """Set a cron on the instance, or replace the one with ``key`` (preview).

        Each occurrence of ``cron``, five fields read in the IANA time zone
        ``timezone``, adds an event with ``content`` as its data. A
        replacement applies from the first occurrence after it is set; setting
        the definition a cron already has changes nothing. The instance is
        created if it doesn't exist.

        Args:
            key: The cron's key within the instance.
            cron: Minute, hour, day of month, month and day of week.
            timezone: An IANA time zone, such as ``"Europe/Berlin"``.
            content: A string becomes the event's ``{"message": content}``;
                a mapping is the event's data, unchanged.
            thread_id: The thread every occurrence joins; ``None`` starts a
                new thread each time.
            missed: ``"fire_once"`` adds one event for occurrences fired late;
                ``"skip"`` adds none.
            idempotency_key: Makes a retried call take effect once. ``None``
                generates one for this call.

        Raises:
            InvalidCronError: The expression, time zone or key was refused.
            CronLimitError: The instance already has the cron limit.
            CronTooLargeError: The content is over the content limit.
            KeyKindMismatchError: The key doesn't fit the agent's key kind.
            AgentInstancesUnavailableError: The agent keeps no instances, the
                project doesn't have them, or the runtime doesn't serve crons.
            AgentInstanceError: Any other refusal, with the API's ``code``,
                such as 403 ``INSUFFICIENT_SCOPES`` for an API key without the
                ``instances`` scope; ``retryable`` for a 429 or a 5xx.
        """
        url, headers, body = self._set_parts(
            key, cron, timezone, content, thread_id, missed, idempotency_key
        )
        http = self._instance._client._client
        return self._cron(http.put(url, json=body, headers=headers), key)

    def list(self) -> list[Cron]:
        """The instance's crons, by key (preview). Empty for a key with no
        instance; listing creates none.

        Raises:
            The instance errors ``set`` raises.
        """
        http = self._instance._client._client
        return self._crons(http.get(self._url(), headers=self._headers()))

    def cancel(self, key: str) -> Cron:
        """Cancel the cron with ``key`` (preview): no later occurrence fires,
        and its events still waiting are withdrawn. Returns the cron, now
        cancelled; one already cancelled is returned unchanged.

        Raises:
            CronNotFoundError: No cron on the instance has this key.
            The instance errors ``set`` raises.
        """
        url = self._url(_cron_key(key))
        http = self._instance._client._client
        return self._cron(http.delete(url, headers=self._headers()), key)


class AsyncCrons(_CronsHandle):
    """The recurring crons of one agent instance, through ``AsyncClient``."""

    _instance: AsyncAgentInstanceProxy

    async def set(
        self,
        key: str,
        *,
        cron: str,
        timezone: str,
        content: str | Mapping[str, Any],
        thread_id: str | None = None,
        missed: MissedFire = "fire_once",
        idempotency_key: str | None = None,
    ) -> Cron:
        """Set a cron on the instance (preview), as ``Crons.set``."""
        url, headers, body = self._set_parts(
            key, cron, timezone, content, thread_id, missed, idempotency_key
        )
        http = await self._instance._client._ensure_client()
        return self._cron(await http.put(url, json=body, headers=headers), key)

    async def list(self) -> list[Cron]:
        """The instance's crons, by key (preview), as ``Crons.list``."""
        http = await self._instance._client._ensure_client()
        return self._crons(await http.get(self._url(), headers=self._headers()))

    async def cancel(self, key: str) -> Cron:
        """Cancel the cron with ``key`` (preview), as ``Crons.cancel``."""
        url = self._url(_cron_key(key))
        http = await self._instance._client._ensure_client()
        return self._cron(await http.delete(url, headers=self._headers()), key)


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
    def crons(self) -> Crons:
        """The instance's recurring crons (preview). Getting it sends nothing."""
        return Crons(self)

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
    def crons(self) -> AsyncCrons:
        """The instance's recurring crons (preview). Getting it sends nothing."""
        return AsyncCrons(self)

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


class AsyncAgentUserProxy(AsyncAgentInstanceProxy):
    """A ``user`` agent's instance for one user, through ``AsyncClient``."""

    _route = "users"
