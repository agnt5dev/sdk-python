"""An agent instance's dead-letter queue, from the customer's backend (preview).

``dead_letters`` on an instance handle lists the events the instance couldn't
handle, newest first: the events of a run that failed after its last attempt,
or that the run time limit or the run cost cap ended. ``retry`` puts one back
to waiting, as the same event, before the events of its thread accepted after
it; ``discard`` removes it. ``DeadLetterQueue`` is the ``Client`` handles' and
``AsyncDeadLetterQueue`` the ``AsyncClient`` handles'; the request is built
and the answer read in ``_DeadLetterRequests``, so the two can't drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Mapping, Optional, Union
from urllib.parse import urljoin
from uuid import uuid4

import httpx

from .exceptions import DeadLetterNotFoundError, InboxFullError

if TYPE_CHECKING:
    from .client import AsyncClient, Client

__all__ = ["AsyncDeadLetterQueue", "DeadLetter", "DeadLetterQueue"]

#: The most dead letters one ``list`` call returns.
MAX_LIST_LIMIT = 200


@dataclass(frozen=True)
class DeadLetter:
    """An event an agent instance couldn't handle."""

    event_id: str
    """The event's id: the idempotency key it was sent with, or the one the
    runtime gave it."""
    thread_id: str
    channel: str
    """How it arrived, such as ``"api"``, ``"chat"``, ``"batch"`` or
    ``"followup"``."""
    run_id: str
    """The run that failed."""
    reason: str
    """Why the run failed: ``"run_failed"`` for its error, ``"run_time_limit"``
    or ``"run_cost_cap"``."""
    dead_lettered_at: datetime
    """When the run ended, in UTC."""


def _dead_letter(body: Mapping[str, Any]) -> DeadLetter:
    from ._agent_client import _created_at

    return DeadLetter(
        event_id=body["event_id"],
        thread_id=body.get("thread_id") or "",
        channel=body.get("channel") or "",
        run_id=body["run_id"],
        reason=body["reason"],
        dead_lettered_at=_created_at(body["dead_lettered_at"]),
    )


class _DeadLetterRequests:
    """Everything a dead-letter queue does but the HTTP call, for both clients."""

    def __init__(self, client: Union[Client, AsyncClient], name: str, key: str, route: str) -> None:
        self._client = client
        self._name = name
        self._key = key
        self._route = route

    def _url(self, *rest: str) -> str:
        from ._agent_client import _segment

        path = "/".join(
            [f"v1/agents/{self._name}/{self._route}/{_segment(self._key)}/dead-letters", *rest]
        )
        return urljoin(self._client.gateway_url + "/", path)

    def _headers(self) -> dict[str, str]:
        # An instance's queue isn't pinned to the deployment this code runs
        # in, as sending it an event isn't.
        return self._client._build_headers(include_ambient_deployment_id=False)

    def _list_request(self, limit: int, before: Optional[str]) -> tuple[str, dict[str, Any]]:
        if not 1 <= limit <= MAX_LIST_LIMIT:
            raise ValueError(f"limit must be between 1 and {MAX_LIST_LIMIT}, got {limit}")
        params: dict[str, Any] = {"limit": limit}
        if before is not None:
            params["before"] = before
        return self._url(), params

    def _change_request(self, event_id: str, action: str) -> tuple[str, dict[str, str]]:
        if not isinstance(event_id, str) or not event_id:
            raise ValueError("event_id must be a non-empty string")
        headers = self._headers()
        # One key for the whole call, made before the request, so a call
        # sent again, such as by a retrying proxy, is decided once.
        headers["Idempotency-Key"] = uuid4().hex
        from ._agent_client import _segment

        return self._url(_segment(event_id), action), headers

    def _raise_for(self, response: httpx.Response, event_id: Optional[str]) -> None:
        if response.is_success:
            return
        from ._agent_client import _error_body, _refusal

        body = _error_body(response)
        code = body.get("error_code")
        if code == "DEAD_LETTER_NOT_FOUND":
            raise DeadLetterNotFoundError(str(body.get("event_id") or event_id or ""))
        if code == "INBOX_FULL":
            raise InboxFullError(int(body.get("waiting_limit") or 0))
        raise _refusal(response, self._name, self._key, what="the dead letters request")

    def _dead_letters(self, response: httpx.Response) -> list[DeadLetter]:
        self._raise_for(response, None)
        return [_dead_letter(body) for body in response.json().get("dead_letters") or ()]


class DeadLetterQueue(_DeadLetterRequests):
    """An instance's dead-lettered events, through ``Client`` (preview)."""

    _client: Client

    def list(self, *, limit: int = 50, before: Optional[str] = None) -> list[DeadLetter]:
        """The instance's dead-lettered events, newest first.

        Args:
            limit: At most this many, from 1 to 200.
            before: An event id from an earlier page: the page after it.

        Raises:
            ValueError: ``limit`` is outside 1 to 200.
            DeadLetterNotFoundError: ``before`` names no dead letter.
            AgentInstancesUnavailableError: The agent keeps no instances, or
                the runtime doesn't serve the dead letters route.
            AgentInstanceError: Any other refusal, with the API's ``code``.
        """
        url, params = self._list_request(limit, before)
        return self._dead_letters(
            self._client._client.get(url, params=params, headers=self._headers())
        )

    def retry(self, event_id: str) -> None:
        """Put the event back to waiting, as the same event.

        It waits before the events of its thread accepted after it, and the
        instance's next run for that thread takes it first. Needs an API key
        with the ``instances`` scope.

        Raises:
            DeadLetterNotFoundError: The instance has no dead letter with that
                id: never had, or it was already retried, discarded, or past
                its 30 days.
            InboxFullError: The instance's inbox holds its waiting limit.
                Retryable once it has worked through some.
            AgentInstanceError: Any other refusal, with the API's ``code``.
        """
        url, headers = self._change_request(event_id, "retry")
        self._raise_for(self._client._client.post(url, headers=headers), event_id)

    def discard(self, event_id: str) -> None:
        """Remove the event from the queue; its outcome is discarded.

        Needs an API key with the ``instances`` scope.

        Raises:
            DeadLetterNotFoundError: As for ``retry``.
            AgentInstanceError: Any other refusal, with the API's ``code``.
        """
        url, headers = self._change_request(event_id, "discard")
        self._raise_for(self._client._client.post(url, headers=headers), event_id)


class AsyncDeadLetterQueue(_DeadLetterRequests):
    """An instance's dead-lettered events, through ``AsyncClient`` (preview).

    The same calls as ``DeadLetterQueue``, awaited.
    """

    _client: AsyncClient

    async def list(self, *, limit: int = 50, before: Optional[str] = None) -> list[DeadLetter]:
        """The instance's dead-lettered events, newest first, as ``DeadLetterQueue.list``."""
        url, params = self._list_request(limit, before)
        http = await self._client._ensure_client()
        return self._dead_letters(await http.get(url, params=params, headers=self._headers()))

    async def retry(self, event_id: str) -> None:
        """Put the event back to waiting, as ``DeadLetterQueue.retry``."""
        url, headers = self._change_request(event_id, "retry")
        http = await self._client._ensure_client()
        self._raise_for(await http.post(url, headers=headers), event_id)

    async def discard(self, event_id: str) -> None:
        """Remove the event from the queue, as ``DeadLetterQueue.discard``."""
        url, headers = self._change_request(event_id, "discard")
        http = await self._client._ensure_client()
        self._raise_for(await http.post(url, headers=headers), event_id)
