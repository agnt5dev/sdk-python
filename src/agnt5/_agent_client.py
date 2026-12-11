"""Handles on a keyed agent's instances, from the customer's backend (preview).

``client.agent(name)`` names an agent, ``.instance(key)`` one of its
instances and ``.user(user_id)`` a ``user`` agent's instance for that user.
Getting a handle sends nothing; ``send`` adds an event to the instance's
inbox and returns once the gateway has accepted it, without waiting for a run.
``create`` creates the instance with its principals, ``set_principals``
replaces them, ``approvals`` lists and answers the instance's approval
requests, ``crons`` sets, lists and cancels its recurring crons, and
``.state`` reads and changes its durable state.

The sync and async handles share everything but the HTTP call: the request
is built and the answer read in ``_InstanceHandle``, so the two can't drift.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, ClassVar, Literal
from urllib.parse import quote, urljoin
from uuid import uuid4

import httpx

from ._approvals import AsyncInstanceApprovals, InstanceApprovals
from .agent.crons import Cron, MissedFire, _check_cron_arguments, _non_empty
from .exceptions import (
    _INSTANCES_UNAVAILABLE_CODES,
    AgentInstanceError,
    AgentInstancesUnavailableError,
    AGNT5Error,
    CronLimitError,
    CronNotFoundError,
    CronTooLargeError,
    InstanceExistsError,
    InstanceNotFoundError,
    InvalidCronError,
    InvalidInstanceRequestError,
    KeyKindMismatchError,
    StateConflictError,
    StateRefusedError,
)
from .state import StateChange, StateEntry, StateKeyInfo, StateVersion, _check_key, _encode

if TYPE_CHECKING:
    from ._dead_letters import AsyncDeadLetterQueue, DeadLetterQueue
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
    "AsyncCrons",
    "AsyncInstanceStateStore",
    "Crons",
    "Instance",
    "InstanceStateStore",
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


ExpectVersion = int | Literal["new"]


# The reasons the gateway gives a 400 that are rules of state, each also a
# reason the runtime refuses a change with. ``edit_id_required`` isn't one:
# it is a rule of the API request, not of the change, so it stays a plain
# refusal of the request.
_REFUSED_REQUEST_REASONS = frozenset(
    {"key_rule", "not_json", "no_value", "expect_version_required"}
)


def _expected(expect_version: Any, *, allow_new: bool) -> Any:
    # Required on every change from outside a run, so None is no answer.
    if allow_new and expect_version == "new":
        return "new"
    if isinstance(expect_version, bool) or not isinstance(expect_version, int):
        allowed = 'an int or "new"' if allow_new else "an int"
        raise TypeError(f"expect_version must be {allowed}, not {expect_version!r}")
    if expect_version < 0:
        raise ValueError(f"expect_version must not be negative, got {expect_version}")
    return expect_version


def _edit_id(edit_id: Any) -> str:
    if not isinstance(edit_id, str):
        raise TypeError(f"edit_id must be a string, not {type(edit_id).__name__}")
    if not edit_id.strip():
        raise ValueError("edit_id must not be empty")
    return edit_id


def _entry(body: Mapping[str, Any]) -> StateEntry:
    # The store holds durable values only, so none is ephemeral.
    return StateEntry(
        key=body["key"],
        value=body.get("value"),
        version=body.get("version"),
        label=body.get("label") or "unknown",
        ephemeral=False,
        named_key=body.get("named_key"),
    )


def _created_at(text: str) -> datetime:
    # fromisoformat reads "Z" only from Python 3.11 on.
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return datetime.fromisoformat(text)


@dataclass(frozen=True)
class _Request:
    method: str
    url: str
    headers: dict[str, str]
    params: dict[str, str] | None = None
    content: bytes | None = None


class _StateRoutes:
    """Everything the state store does but the HTTP call, for both clients."""

    def __init__(self, handle: _InstanceHandle) -> None:
        self._handle = handle

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        body: dict[str, Any] | None = None,
        value: bytes | None = None,
    ) -> _Request:
        handle = self._handle
        base = f"v1/agents/{handle._name}/{handle._route}/{_segment(handle._key)}/state"
        headers = handle._client._build_headers(include_ambient_deployment_id=False)
        content = None
        if body is not None:
            content = json.dumps(body, separators=(",", ":")).encode("utf-8")
            if value is not None:
                # The value is already JSON, encoded strictly by the caller.
                content = content[:-1] + b',"value":' + value + b"}"
            headers["Content-Type"] = "application/json"
        return _Request(
            method=method,
            url=urljoin(handle._client.gateway_url + "/", base + path),
            headers=headers,
            params=params,
            content=content,
        )

    def get_entry(self, key: str) -> _Request:
        return self._request("GET", "/value", params={"key": key})

    def get_all(self, prefix: str) -> _Request:
        return self._request("GET", "", params={"prefix": prefix})

    def set(self, key: str, value: Any, expect_version: Any, edit_id: Any, cause: Any) -> _Request:
        # Checked as a run's change is, so a key the runtime would refuse is
        # refused here, with the same error, before anything is sent.
        _check_key(key)
        body = {
            "key": key,
            "expect_version": _expected(expect_version, allow_new=True),
            "edit_id": _edit_id(edit_id),
            "cause": cause,
        }
        # Encoded as a run's set encodes it, so a value JSON can't carry, such
        # as NaN, is refused here rather than sent.
        return self._request("PUT", "/value", body=body, value=_encode(key, value))

    def delete(self, key: str, expect_version: Any, edit_id: Any, cause: Any) -> _Request:
        _check_key(key)
        body = {
            "key": key,
            "expect_version": _expected(expect_version, allow_new=False),
            "edit_id": _edit_id(edit_id),
            "cause": cause,
        }
        return self._request("DELETE", "/value", body=body)

    def history(self, key: str | None, run: str | None, limit: int, before: int | None) -> _Request:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be a positive int, got {limit!r}")
        params = {"limit": str(limit)}
        if key is not None:
            params["key"] = key
        if run is not None:
            params["run"] = run
        if before is not None:
            params["before"] = str(before)
        return self._request("GET", "/history", params=params)

    # -- answers ----------------------------------------------------------------

    def _body(self, response: httpx.Response, key: str | None = None) -> dict[str, Any]:
        if response.is_success:
            return response.json()
        try:
            body = response.json()
        except ValueError:
            body = None
        body = body if isinstance(body, dict) else {}
        code = body.get("error_code")
        message = str(body.get("error") or f"HTTP {response.status_code}")
        if response.status_code == 409 and code == "STATE_CONFLICT":
            raise StateConflictError(
                message,
                reason=str(body.get("reason") or "stale_version"),
                key=body.get("key"),
                current_version=body.get("current_version"),
            )
        if response.status_code == 422 and code == "STATE_REFUSED":
            raise StateRefusedError(
                message,
                reason=str(body.get("reason") or "refused"),
                key=body.get("key"),
                limit=body.get("limit"),
            )
        reason = body.get("reason")
        if response.status_code == 400 and reason in _REFUSED_REQUEST_REASONS:
            # The gateway checks the request before the runtime sees it, and
            # refuses a missing key, value or body as a bad request. Each is a
            # rule of state as the runtime's refusals are, so it raises the
            # same error a run's change would.
            raise StateRefusedError(message, reason=reason, key=body.get("key") or key)
        if code == "INSTANCE_STATE_NOT_ENABLED":
            raise AgentInstancesUnavailableError(
                "unsupported_runtime",
                "The runtime doesn't serve durable state for this project: it is turned off "
                "there, or the runtime is older than this SDK.",
            )
        raise _refusal(response, self._handle._name, self._handle._key, "the state request")

    def entry(self, response: httpx.Response, key: str) -> StateEntry | None:
        entry = self._body(response, key).get("entry")
        return None if entry is None else _entry(entry)

    def all(self, response: httpx.Response) -> dict[str, StateEntry]:
        return {entry["key"]: _entry(entry) for entry in self._body(response).get("entries") or []}

    def infos(self, response: httpx.Response) -> list[StateKeyInfo]:
        return [
            StateKeyInfo(
                key=entry["key"],
                size=int(entry.get("size") or 0),
                version=entry.get("version"),
                label=entry.get("label") or "unknown",
                ephemeral=False,
            )
            for entry in self._body(response).get("entries") or []
        ]

    def change(self, response: httpx.Response, key: str) -> StateChange:
        body = self._body(response, key)
        return StateChange(
            state_version=int(body["state_version"]),
            value_version=body.get("value_version"),
            changed=body.get("outcome") == "applied",
        )

    def versions(self, response: httpx.Response) -> list[StateVersion]:
        return [
            StateVersion(
                number=int(version["number"]),
                keys=tuple(version.get("keys") or ()),
                actor=str(version.get("actor") or ""),
                cause=version.get("cause") or "",
                created_at=_created_at(version["created_at"]),
                edit_id=version.get("edit_id"),
                model_proposed=bool(version.get("model_proposed")),
            )
            for version in self._body(response).get("versions") or []
        ]


class InstanceStateStore:
    """An instance's durable state, from your backend through ``Client`` (preview).

    Sees durable values only, never a run's ephemeral ones. Every change
    names the value version it read as ``expect_version`` and carries an
    ``edit_id``: a retry with the same id returns the first result, and a
    stale version raises ``StateConflictError``.
    """

    def __init__(self, handle: AgentInstanceProxy) -> None:
        self._routes = _StateRoutes(handle)
        self._http = handle._client

    def _send(self, request: _Request) -> httpx.Response:
        return self._http._client.request(
            request.method,
            request.url,
            params=request.params,
            content=request.content,
            headers=request.headers,
        )

    def get_entry(self, key: str) -> StateEntry | None:
        """The current value with its value version and label, or ``None``."""
        return self._routes.entry(self._send(self._routes.get_entry(key)), key)

    def get_all(self, *, prefix: str = "") -> dict[str, StateEntry]:
        """Every durable value under ``prefix``, by key."""
        return self._routes.all(self._send(self._routes.get_all(prefix)))

    def entries(self, prefix: str = "") -> list[StateKeyInfo]:
        """Every key under ``prefix`` with its size, value version and label."""
        return self._routes.infos(self._send(self._routes.get_all(prefix)))

    def set(
        self,
        key: str,
        value: Any,
        *,
        expect_version: ExpectVersion,
        edit_id: str,
        cause: str | None = None,
    ) -> StateChange:
        """Set ``key`` to ``value`` if its value version is still ``expect_version``.

        ``expect_version="new"`` creates the key only if it has no value.

        Raises:
            StateConflictError: The value changed since that version.
            StateRefusedError: A rule or limit refused it, such as a key the
                SDK refuses before sending (``reason="key_rule"``), or
                ``edit_id`` was used for a different change.
            AgentInstanceError: Any other refusal, with the API's ``code``;
                ``retryable`` for a 429 or a 5xx.
        """
        return self._routes.change(
            self._send(self._routes.set(key, value, expect_version, edit_id, cause)), key
        )

    def delete(
        self, key: str, *, expect_version: int, edit_id: str, cause: str | None = None
    ) -> StateChange:
        """Delete ``key`` if its value version is still ``expect_version``.

        Raises the errors ``set`` raises.
        """
        return self._routes.change(
            self._send(self._routes.delete(key, expect_version, edit_id, cause)), key
        )

    def history(
        self,
        key: str | None = None,
        *,
        run: str | None = None,
        limit: int = 50,
        before: int | None = None,
    ) -> list[StateVersion]:
        """The change log, newest first: every change, or those to ``key``, or
        those run ``run`` made, before state version ``before``."""
        return self._routes.versions(self._send(self._routes.history(key, run, limit, before)))


class AsyncInstanceStateStore:
    """An instance's durable state, through ``AsyncClient``, as ``InstanceStateStore``."""

    def __init__(self, handle: AsyncAgentInstanceProxy) -> None:
        self._routes = _StateRoutes(handle)
        self._http = handle._client

    async def _send(self, request: _Request) -> httpx.Response:
        http = await self._http._ensure_client()
        return await http.request(
            request.method,
            request.url,
            params=request.params,
            content=request.content,
            headers=request.headers,
        )

    async def get_entry(self, key: str) -> StateEntry | None:
        """As ``InstanceStateStore.get_entry``."""
        return self._routes.entry(await self._send(self._routes.get_entry(key)), key)

    async def get_all(self, *, prefix: str = "") -> dict[str, StateEntry]:
        """As ``InstanceStateStore.get_all``."""
        return self._routes.all(await self._send(self._routes.get_all(prefix)))

    async def entries(self, prefix: str = "") -> list[StateKeyInfo]:
        """As ``InstanceStateStore.entries``."""
        return self._routes.infos(await self._send(self._routes.get_all(prefix)))

    async def set(
        self,
        key: str,
        value: Any,
        *,
        expect_version: ExpectVersion,
        edit_id: str,
        cause: str | None = None,
    ) -> StateChange:
        """As ``InstanceStateStore.set``."""
        request = self._routes.set(key, value, expect_version, edit_id, cause)
        return self._routes.change(await self._send(request), key)

    async def delete(
        self, key: str, *, expect_version: int, edit_id: str, cause: str | None = None
    ) -> StateChange:
        """As ``InstanceStateStore.delete``."""
        request = self._routes.delete(key, expect_version, edit_id, cause)
        return self._routes.change(await self._send(request), key)

    async def history(
        self,
        key: str | None = None,
        *,
        run: str | None = None,
        limit: int = 50,
        before: int | None = None,
    ) -> list[StateVersion]:
        """As ``InstanceStateStore.history``."""
        request = self._routes.history(key, run, limit, before)
        return self._routes.versions(await self._send(request))


def _instant(value: Any) -> datetime | None:
    """An RFC 3339 instant from the gateway, in UTC; ``None`` stays ``None``."""
    if value is None:
        return None
    return datetime.fromisoformat(str(value)).astimezone(timezone.utc)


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
    return _non_empty(key, "key")


class _CronsHandle:
    """Everything ``crons`` does but the HTTP call, for both clients."""

    def __init__(self, instance: _InstanceHandle) -> None:
        self._instance = instance

    def _url(self, cron_key: str | None = None) -> str:
        if cron_key is None:
            return self._instance._url("crons")
        return self._instance._url(f"crons/{_segment(cron_key)}")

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
        _check_cron_arguments(key, cron, timezone, thread_id, missed)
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

    def _refused(self, response: httpx.Response, cron_key: str | None) -> AGNT5Error:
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
        the definition a cron already has changes nothing. A key with no
        instance yet gets one with the cron's first event.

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
    def state(self) -> InstanceStateStore:
        """The instance's durable state (preview). Getting it sends nothing."""
        return InstanceStateStore(self)

    @property
    def outbox(self) -> Outbox:
        """The messages this instance sent (preview): ``list``, ``get`` and
        ``retry``. A user handle's outbox is its ``user`` instance's."""
        from ._outbox import Outbox

        return Outbox(*self._outbox_parts())

    @property
    def dead_letters(self) -> DeadLetterQueue:
        """The events this instance couldn't handle (preview): ``list``,
        ``retry`` and ``discard``. Getting it sends nothing."""
        from ._dead_letters import DeadLetterQueue

        return DeadLetterQueue(*self._outbox_parts())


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
    def state(self) -> AsyncInstanceStateStore:
        """The instance's durable state (preview). Getting it sends nothing."""
        return AsyncInstanceStateStore(self)

    @property
    def outbox(self) -> AsyncOutbox:
        """The messages this instance sent (preview), as
        ``AgentInstanceProxy.outbox``; its calls are awaited."""
        from ._outbox import AsyncOutbox

        return AsyncOutbox(*self._outbox_parts())

    @property
    def dead_letters(self) -> AsyncDeadLetterQueue:
        """The events this instance couldn't handle (preview), as
        ``AgentInstanceProxy.dead_letters``; its calls are awaited."""
        from ._dead_letters import AsyncDeadLetterQueue

        return AsyncDeadLetterQueue(*self._outbox_parts())


class AsyncAgentUserProxy(AsyncAgentInstanceProxy):
    """A ``user`` agent's instance for one user, through ``AsyncClient``."""

    _route = "users"
