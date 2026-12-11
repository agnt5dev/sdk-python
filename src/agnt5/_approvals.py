"""An agent instance's approval requests, from the customer's backend (preview).

``client.agent(name).instance(key).approvals``, or ``.user(user_id).approvals``,
lists the requests a run of that instance is waiting on and answers them. The
API key must hold the ``approvals`` scope to list, read or answer them.

The sync and async forms share everything but the HTTP call, so the request
and the reading of the answer live in plain functions here.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, Optional
from urllib.parse import quote
from uuid import uuid4

import httpx

from .exceptions import (
    ApprovalConflictError,
    ApprovalNotFoundError,
    ApproverNotAllowedError,
    ToolPolicyError,
)

if TYPE_CHECKING:
    from .client import AsyncClient, Client

__all__ = [
    "ApprovalOutcome",
    "ApprovalRequest",
    "AsyncInstanceApprovals",
    "InstanceApprovals",
]


def _text(body: Mapping[str, Any], name: str) -> str:
    value = body.get(name)
    return value if isinstance(value, str) else ""


def _optional_text(body: Mapping[str, Any], name: str) -> Optional[str]:
    value = body.get(name)
    return value if isinstance(value, str) else None


# More than six fractional digits, which Python's datetime can't hold.
_EXTRA_FRACTION = re.compile(r"(\.\d{6})\d+")


def _instant(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    # The gateway may write nanoseconds; microseconds are all a datetime holds.
    return datetime.fromisoformat(_EXTRA_FRACTION.sub(r"\1", value))


@dataclass(frozen=True)
class ApprovalRequest:
    """One approval request of an agent instance's run."""

    approval_id: str
    token: str
    """What ``answer`` needs to answer this request. Empty once the request is
    no longer waiting, or for a caller who may not answer it."""
    run_id: str
    thread_id: str
    step_id: str
    tool: str
    arguments: Mapping[str, Any]
    """The call's arguments as the policy sees them."""
    untrusted_by: Optional[str]
    """What made the run untrusted, such as an event from outside the
    instance's principals; ``None`` while runs aren't labelled."""
    asked: tuple[str, ...]
    """Who may answer: principals' user ids, ``"approvers"`` for the approver
    role, or ``"state_owners"``."""
    expires_at: Optional[datetime]
    """When the request expires; ``None`` for one made before requests
    expired."""
    state: Literal["waiting", "approved", "rejected", "expired", "cancelled"]
    call: Optional[Literal["waiting_to_run", "ran", "expired_before_run", "denied_by_rule_change"]]
    """For an approved request, whether its call has run."""

    @classmethod
    def _from_json(cls, body: Mapping[str, Any]) -> ApprovalRequest:
        arguments = body.get("arguments")
        asked = body.get("asked")
        return cls(
            approval_id=_text(body, "approval_id"),
            token=_text(body, "token"),
            run_id=_text(body, "run_id"),
            thread_id=_text(body, "thread_id"),
            step_id=_text(body, "step_id"),
            tool=_text(body, "tool"),
            arguments=dict(arguments) if isinstance(arguments, Mapping) else {},
            untrusted_by=_optional_text(body, "untrusted_by"),
            asked=tuple(str(who) for who in asked) if isinstance(asked, list) else (),
            expires_at=_instant(body.get("expires_at")),
            state=_text(body, "state"),  # type: ignore[arg-type]
            call=_optional_text(body, "call"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class ApprovalOutcome:
    """How an approval request was decided."""

    approval_id: str
    state: Literal["approved", "rejected", "expired", "cancelled"]
    decided_by: str
    """The principal or member who answered, the API key's id when an answer
    named no one, or ``"agnt5"`` for an expiry."""
    channel: str
    """Where the answer came from, such as ``"api"``, ``"web"`` or
    ``"expiry"``."""

    @classmethod
    def _from_json(cls, body: Mapping[str, Any]) -> ApprovalOutcome:
        return cls(
            approval_id=_text(body, "approval_id"),
            state=_text(body, "state"),  # type: ignore[arg-type]
            decided_by=_text(body, "decided_by"),
            channel=_text(body, "channel"),
        )


def _approval_id(approval_id: str) -> str:
    if not isinstance(approval_id, str):
        raise TypeError(f"approval_id must be a string, not {type(approval_id).__name__}")
    if not approval_id.strip():
        raise ValueError("approval_id must not be empty")
    # One path segment, so an id can't reach another route.
    return quote(approval_id.strip(), safe="")


def _body(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _check(response: httpx.Response, approval_id: Optional[str]) -> dict[str, Any]:
    """The answer's JSON, or the error the gateway's refusal stands for."""
    body = _body(response)
    if response.is_success:
        return body
    status = response.status_code
    code = body.get("code")
    said = body.get("error")
    said = f" The gateway said: {said}" if isinstance(said, str) and said else ""
    # The listing names no request, so its 404 is about the agent or the
    # instance, and stays the client's HTTP error.
    if status == 404 and code == "not_found" and approval_id is not None:
        raise ApprovalNotFoundError(
            f"This instance has no approval request {approval_id!r}. List the waiting "
            f"ones with approvals.pending().{said}",
            approval_id=approval_id,
        )
    if status == 409 and code == "conflict" and isinstance(body.get("winner"), Mapping):
        winner = ApprovalOutcome._from_json(body["winner"])
        raise ApprovalConflictError(
            f"Approval request {winner.approval_id!r} was already decided: "
            f"{winner.state} by {winner.decided_by!r} through {winner.channel!r}. "
            f"This answer changed nothing.{said}",
            winner=winner,
        )
    if status == 403 and code == "approver_not_allowed":
        raise ApproverNotAllowedError(
            "This client can't answer approval requests. Use an API key that holds the "
            f"approvals scope.{said}"
        )
    # A wrong token is the likeliest mistake (another request's, or a stale
    # one), so it gets the approvals errors' base with its own code rather
    # than an untyped HTTP error.
    if status == 403 and code == "invalid_token":
        raise ToolPolicyError(
            "The token doesn't match this approval request. Answer with the token "
            f"from approvals.get() or approvals.pending() for the same request.{said}",
            code="invalid_token",
            retryable=False,
        )
    response.raise_for_status()
    return body


def _answer_body(approve: bool, token: str, principal: Optional[str]) -> dict[str, Any]:
    body: dict[str, Any] = {"approve": approve, "token": token}
    if principal is not None:
        body["principal"] = principal
    return body


class _Approvals:
    def __init__(self, client: Client | AsyncClient, base_url: str) -> None:
        self._client = client
        # The instance's approvals route, built by its handle.
        self._base_url = base_url

    def _headers(self, *, idempotent: bool = False) -> dict[str, str]:
        # A request isn't pinned to the deployment this code runs in, as an
        # event isn't.
        headers = self._client._build_headers(include_ambient_deployment_id=False)
        if idempotent:
            # The gateway takes a key with every answer. A repeated answer is
            # recognized by the request it decides, not by the key, so a fresh
            # one per call is enough.
            headers["Idempotency-Key"] = uuid4().hex
        return headers


class InstanceApprovals(_Approvals):
    """An agent instance's approval requests, through ``Client`` (preview)."""

    _client: Client

    def pending(self) -> list[ApprovalRequest]:
        """The instance's waiting requests, oldest first.

        Raises:
            ApproverNotAllowedError: This client can't read them.
        """
        response = self._client._client.get(
            self._base_url, params={"state": "waiting"}, headers=self._headers()
        )
        items = _check(response, None).get("approvals")
        return [
            ApprovalRequest._from_json(item) for item in items or [] if isinstance(item, Mapping)
        ]

    def get(self, approval_id: str) -> ApprovalRequest:
        """One request and its state, including whether an approved call ran.

        Raises:
            ValueError: ``approval_id`` is empty.
            ApprovalNotFoundError: The instance has no such request.
            ApproverNotAllowedError: This client can't read it.
        """
        url = f"{self._base_url}/{_approval_id(approval_id)}"
        response = self._client._client.get(url, headers=self._headers())
        return ApprovalRequest._from_json(_check(response, approval_id))

    def answer(
        self,
        approval_id: str,
        *,
        approve: bool,
        token: str,
        principal: Optional[str] = None,
    ) -> ApprovalOutcome:
        """Approve or reject one request with its token.

        The client's API key must hold the ``approvals`` scope. Answering again
        the way the request was decided returns the same outcome.

        Args:
            approval_id: The request's id.
            approve: ``True`` to approve the call, ``False`` to reject it.
            token: The request's ``token``, from ``pending`` or ``get``.
            principal: Who is answering, one of your user ids. It is recorded,
                not checked; on a ``user`` instance it defaults to that user.

        Raises:
            ValueError: ``approval_id`` is empty.
            ApprovalNotFoundError: The instance has no such request.
            ApprovalConflictError: Another answer or the expiry decided it
                first; ``winner`` says how.
            ApproverNotAllowedError: This client can't answer, such as an API
                key without the ``approvals`` scope.
            ToolPolicyError: ``token`` isn't this request's; its ``code`` is
                ``invalid_token``.
            httpx.HTTPStatusError: Any other refusal, such as a 409 with no
                winner because the run no longer waits on the request.
        """
        url = f"{self._base_url}/{_approval_id(approval_id)}/answer"
        response = self._client._client.post(
            url,
            json=_answer_body(approve, token, principal),
            headers=self._headers(idempotent=True),
        )
        return ApprovalOutcome._from_json(_check(response, approval_id))


class AsyncInstanceApprovals(_Approvals):
    """An agent instance's approval requests, through ``AsyncClient`` (preview)."""

    _client: AsyncClient

    async def pending(self) -> list[ApprovalRequest]:
        """The instance's waiting requests, oldest first, as ``InstanceApprovals.pending``."""
        http = await self._client._ensure_client()
        response = await http.get(
            self._base_url, params={"state": "waiting"}, headers=self._headers()
        )
        items = _check(response, None).get("approvals")
        return [
            ApprovalRequest._from_json(item) for item in items or [] if isinstance(item, Mapping)
        ]

    async def get(self, approval_id: str) -> ApprovalRequest:
        """One request and its state, as ``InstanceApprovals.get``."""
        url = f"{self._base_url}/{_approval_id(approval_id)}"
        http = await self._client._ensure_client()
        response = await http.get(url, headers=self._headers())
        return ApprovalRequest._from_json(_check(response, approval_id))

    async def answer(
        self,
        approval_id: str,
        *,
        approve: bool,
        token: str,
        principal: Optional[str] = None,
    ) -> ApprovalOutcome:
        """Approve or reject one request with its token, as ``InstanceApprovals.answer``."""
        url = f"{self._base_url}/{_approval_id(approval_id)}/answer"
        http = await self._client._ensure_client()
        response = await http.post(
            url,
            json=_answer_body(approve, token, principal),
            headers=self._headers(idempotent=True),
        )
        return ApprovalOutcome._from_json(_check(response, approval_id))
