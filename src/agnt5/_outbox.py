"""An agent instance's message history, from the customer's backend (preview).

``outbox`` on an instance handle lists the messages the instance sent, newest
first, with their status and the attempts of each delivery, reads one, and
retries a failed one. ``Outbox`` is the ``Client`` handles' and ``AsyncOutbox``
the ``AsyncClient`` handles'; the request is built and the answer read in
``_OutboxRequests``, so the two can't drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Literal, Mapping, Optional, Union
from urllib.parse import quote, urljoin

import httpx

from .exceptions import MessageNotFoundError, MessageNotRetryableError

if TYPE_CHECKING:
    from .client import AsyncClient, Client

__all__ = [
    "AsyncOutbox",
    "Message",
    "MessageAttempt",
    "MessageDelivery",
    "MessageStatus",
    "Outbox",
]

MessageStatus = Literal[
    "queued",
    "sending",
    "delivered",
    "failed",
    "undeliverable",
    "partly_failed",
]

#: The most messages one ``list`` call returns.
MAX_LIST_LIMIT = 200

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)

# The API's codes for a message the instance doesn't have, or no longer keeps.
_NOT_FOUND_CODES = frozenset({"MESSAGE_NOT_FOUND", "MESSAGE_EXPIRED"})


@dataclass(frozen=True)
class MessageAttempt:
    """One attempt at a delivery and how it ended."""

    at: datetime
    """When it was made, in UTC."""
    result: Literal["delivered", "retry", "rejected", "exhausted", "deferred"]
    status_code: Optional[int]
    """The destination's HTTP status, when it answered."""
    reason: Optional[str]


@dataclass(frozen=True)
class MessageDelivery:
    """A message's delivery to one webhook subscription."""

    delivery_id: str
    """The id the receiver sees in the ``agnt5-webhook-id`` header."""
    subscription_id: str
    status: MessageStatus
    """Never ``"partly_failed"``."""
    reason: Optional[str]
    attempts: tuple[MessageAttempt, ...]
    """The last 10 attempts, oldest first."""


@dataclass(frozen=True)
class Message:
    """A message an agent instance sent, with its status."""

    message_id: str
    key: Optional[str]
    """The send's key, shown as a label."""
    thread_id: str
    recipient: str
    text: str
    status: MessageStatus
    reason: Optional[str]
    """Why it is Failed, Undeliverable or Partly failed, such as
    ``"no_destination"``."""
    sender_run_id: str
    created_at: datetime
    """When it was recorded, in UTC."""
    delivered_at: Optional[datetime]
    deliveries: tuple[MessageDelivery, ...]
    """One per matching webhook subscription."""


def _from_ms(ms: int) -> datetime:
    return _EPOCH + timedelta(milliseconds=int(ms))


def _attempt(body: Mapping[str, Any]) -> MessageAttempt:
    return MessageAttempt(
        at=_from_ms(body["at_ms"]),
        result=body["result"],
        status_code=body.get("status_code"),
        reason=body.get("reason"),
    )


def _delivery(body: Mapping[str, Any]) -> MessageDelivery:
    return MessageDelivery(
        delivery_id=body["delivery_id"],
        subscription_id=body["subscription_id"],
        status=body["status"],
        reason=body.get("reason"),
        attempts=tuple(_attempt(attempt) for attempt in body.get("attempts") or ()),
    )


def _message(body: Mapping[str, Any]) -> Message:
    delivered = body.get("delivered_at_ms")
    return Message(
        message_id=body["message_id"],
        key=body.get("key"),
        thread_id=body["thread_id"],
        recipient=body["recipient"],
        text=body["text"],
        status=body["status"],
        reason=body.get("reason"),
        sender_run_id=body["sender_run_id"],
        created_at=_from_ms(body["created_at_ms"]),
        delivered_at=_from_ms(delivered) if delivered is not None else None,
        deliveries=tuple(_delivery(delivery) for delivery in body.get("deliveries") or ()),
    )


class _OutboxRequests:
    """Everything an outbox does but the HTTP call, for both clients."""

    def __init__(self, client: Union[Client, AsyncClient], name: str, key: str, route: str) -> None:
        self._client = client
        self._name = name
        self._key = key
        self._route = route

    def _url(self, *rest: str) -> str:
        from ._agent_client import _segment

        path = "/".join(
            [f"v1/agents/{self._name}/{self._route}/{_segment(self._key)}/messages", *rest]
        )
        return urljoin(self._client.gateway_url + "/", path)

    def _headers(self) -> dict[str, str]:
        # Reading an instance's history isn't pinned to the deployment this
        # code runs in, as sending it an event isn't.
        return self._client._build_headers(include_ambient_deployment_id=False)

    def _list_request(
        self,
        thread_id: Optional[str],
        status: Optional[str],
        recipient: Optional[str],
        limit: int,
        before: Optional[str],
    ) -> tuple[str, dict[str, Any]]:
        if not 1 <= limit <= MAX_LIST_LIMIT:
            raise ValueError(f"limit must be between 1 and {MAX_LIST_LIMIT}, got {limit}")
        params: dict[str, Any] = {}
        for name, value in (("thread_id", thread_id), ("status", status), ("recipient", recipient)):
            if value is not None:
                params[name] = value
        params["limit"] = limit
        if before is not None:
            params["before"] = before
        return self._url(), params

    def _message_url(self, message_id: str, *rest: str) -> str:
        if not isinstance(message_id, str) or not message_id:
            raise ValueError("message_id must be a non-empty string")
        return self._url(quote(message_id, safe=""), *rest)

    def _raise_for(self, response: httpx.Response, message_id: Optional[str]) -> None:
        if response.is_success:
            return
        from ._agent_client import _refusal

        try:
            body = response.json()
        except ValueError:
            body = None
        body = body if isinstance(body, dict) else {}
        code = body.get("error_code")
        if message_id is not None and response.status_code == 404 and code in _NOT_FOUND_CODES:
            raise MessageNotFoundError(message_id, code=code)
        if message_id is not None and code == "MESSAGE_NOT_RETRYABLE":
            raise MessageNotRetryableError(message_id, str(body.get("status") or "unknown"))
        raise _refusal(response, self._name, self._key, what="the messages request")

    def _messages(self, response: httpx.Response) -> list[Message]:
        self._raise_for(response, None)
        return [_message(body) for body in response.json().get("messages") or ()]

    def _one(self, response: httpx.Response, message_id: str) -> Message:
        self._raise_for(response, message_id)
        return _message(response.json())


class Outbox(_OutboxRequests):
    """An instance's message history, through ``Client`` (preview)."""

    _client: Client

    def list(
        self,
        *,
        thread_id: Optional[str] = None,
        status: Optional[MessageStatus] = None,
        recipient: Optional[str] = None,
        limit: int = 50,
        before: Optional[str] = None,
    ) -> list[Message]:
        """The instance's messages, newest first.

        Args:
            thread_id: Only the messages of this thread.
            status: Only the messages with this status.
            recipient: Only the messages to this user id.
            limit: At most this many, from 1 to 200.
            before: A message id: the page of messages older than it.

        Raises:
            ValueError: ``limit`` is outside 1 to 200.
            AgentInstancesUnavailableError: The agent keeps no instances, or
                the runtime doesn't serve the messages route.
            AgentInstanceError: Any other refusal, with the API's ``code``.
        """
        url, params = self._list_request(thread_id, status, recipient, limit, before)
        return self._messages(self._client._client.get(url, params=params, headers=self._headers()))

    def get(self, message_id: str) -> Message:
        """One message, with each delivery's last 10 attempts.

        Raises:
            MessageNotFoundError: The instance has no message with that id,
                or its history expired.
        """
        url = self._message_url(message_id)
        return self._one(self._client._client.get(url, headers=self._headers()), message_id)

    def retry(self, message_id: str) -> Message:
        """Make a Failed, Partly failed, or no-destination Undeliverable
        message Queued again, with the same id and a fresh retry budget.

        A Partly failed message retries only its deliveries that weren't
        delivered; a no-destination one is matched again to today's
        subscriptions. Returns the message as it now stands.

        Raises:
            MessageNotFoundError: The instance has no message with that id.
            MessageNotRetryableError: The message is Queued, Sending,
                Delivered, or Undeliverable for another reason.
        """
        url = self._message_url(message_id, "retry")
        return self._one(self._client._client.post(url, headers=self._headers()), message_id)


class AsyncOutbox(_OutboxRequests):
    """An instance's message history, through ``AsyncClient`` (preview).

    The same calls as ``Outbox``, awaited.
    """

    _client: AsyncClient

    async def list(
        self,
        *,
        thread_id: Optional[str] = None,
        status: Optional[MessageStatus] = None,
        recipient: Optional[str] = None,
        limit: int = 50,
        before: Optional[str] = None,
    ) -> list[Message]:
        """The instance's messages, newest first, as ``Outbox.list``."""
        url, params = self._list_request(thread_id, status, recipient, limit, before)
        http = await self._client._ensure_client()
        return self._messages(await http.get(url, params=params, headers=self._headers()))

    async def get(self, message_id: str) -> Message:
        """One message, as ``Outbox.get``."""
        url = self._message_url(message_id)
        http = await self._client._ensure_client()
        return self._one(await http.get(url, headers=self._headers()), message_id)

    async def retry(self, message_id: str) -> Message:
        """Retry a message, as ``Outbox.retry``."""
        url = self._message_url(message_id, "retry")
        http = await self._client._ensure_client()
        return self._one(await http.post(url, headers=self._headers()), message_id)
