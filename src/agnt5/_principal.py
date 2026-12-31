"""One of your users, from your backend (preview).

``client.principal(user_id)`` names one of your own users. ``connect_link``
makes a link where that person connects their account at a provider, such as
GitHub, and ``accounts`` lists and revokes the accounts they connected. Getting
a handle sends nothing. Every call needs an API key with the ``accounts`` scope.

The sync and async handles share everything but the HTTP call: the request is
built and the answer read in ``_PrincipalRequests``, so the two can't drift.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import httpx

from ._agent_client import _created_at, _error_body, _segment, _trimmed
from .exceptions import (
    ConnectedAccountNotFoundError,
    ConnectLinkError,
    CredentialBrokerError,
)

if TYPE_CHECKING:
    from .client import AsyncClient, Client

__all__ = [
    "AsyncPrincipalAccounts",
    "AsyncPrincipalProxy",
    "ConnectLink",
    "ConnectedAccountInfo",
    "PrincipalAccounts",
    "PrincipalProxy",
]

_T = TypeVar("_T")


@dataclass(frozen=True)
class ConnectLink:
    """A one-time link where one person connects their account."""

    # Whoever opens the link connects their account as this person, so it
    # stays out of the repr, and with that out of logs and tracebacks.
    url: str = field(repr=False)
    """Where to send the person. Treat it as a secret: give it to them alone,
    and don't log it. The link's ``repr`` leaves it out."""

    expires_at: datetime
    """When the link stops working."""


@dataclass(frozen=True)
class ConnectedAccountInfo:
    """An account a person connected. It never holds a token or a key."""

    connected_account_id: str
    """The connected account's id. Connecting again keeps it."""

    provider: str
    """The provider, such as ``"github"``."""

    state: Literal["pending", "active", "needs_reconnect", "revoked"]
    """Whether agents can use it. A newer runtime can answer other states."""

    scopes: tuple[str, ...]
    """The scopes the person granted; empty for a pasted key."""

    provider_account_id: str | None
    """What the account is known by at the provider, such as a GitHub login;
    ``None`` when the provider didn't say, as for some pasted keys."""

    connected_at: datetime
    """When the person last connected it."""

    reason: str | None = None
    """Why it can't be used now, or ``None``: ``"access_removed"``,
    ``"access_lost"`` or ``"permission_missing"``, which connecting again fixes;
    ``"setup_broken"``, when your OAuth app has to be fixed in Studio first; or
    ``"revoked"``. An ``"active"`` account can have one: with
    ``"permission_missing"`` it still works for agents that need less. A newer
    runtime can answer other reasons."""

    reason_since: datetime | None = None
    """When that began; ``None`` with no ``reason``."""

    missing_scopes: tuple[str, ...] = ()
    """The scopes your agents need and the person hasn't granted, for
    ``"permission_missing"``."""


def _text(body: Any, name: str) -> str:
    value = body[name]
    if not isinstance(value, str) or not value:
        raise ValueError(name)
    return value


def _connect_link(body: Any) -> ConnectLink:
    return ConnectLink(url=_text(body, "url"), expires_at=_created_at(_text(body, "expires_at")))


def _accounts(body: Any) -> list[ConnectedAccountInfo]:
    return [
        ConnectedAccountInfo(
            connected_account_id=_text(account, "connected_account_id"),
            provider=_text(account, "provider"),
            state=_text(account, "state"),  # type: ignore[arg-type]
            scopes=tuple(account.get("scopes") or ()),
            provider_account_id=account.get("provider_account_id") or None,
            connected_at=_created_at(_text(account, "connected_at")),
            reason=account.get("reason") or None,
            reason_since=_created_at(account["reason_since"])
            if account.get("reason_since")
            else None,
            missing_scopes=tuple(account.get("missing_scopes") or ()),
        )
        for account in body["accounts"]
    ]


def _refusal(response: httpx.Response, what: str) -> CredentialBrokerError:
    status = response.status_code
    body = _error_body(response)
    code = body.get("error_code")
    said = body.get("error")
    said = said if isinstance(said, str) else ""

    if code == "CONNECT_LINK_REFUSED":
        return ConnectLinkError(
            said or "The gateway refused to make the connect link",
            reason=str(body.get("reason") or ""),
        )
    if code == "CONNECTED_ACCOUNT_NOT_FOUND":
        return ConnectedAccountNotFoundError(
            said or "This person has no connected account with that id"
        )
    if code == "INSUFFICIENT_SCOPES":
        return CredentialBrokerError(
            "This API key can't make connect links, or list or revoke connected accounts. "
            "Use a key with the `accounts` scope.",
            code="scope_required",
        )
    if not isinstance(code, str) or not code:
        # The gateway names every refusal of these routes, so a bare 404 is
        # from one older than they are.
        code = "CONNECTED_ACCOUNTS_NOT_ENABLED" if status == 404 else f"http_{status}"
        said = said or ("it doesn't serve connected accounts" if status == 404 else "")
    message = f"The gateway refused {what} with HTTP {status}"
    return CredentialBrokerError(
        f"{message}: {said}" if said else message,
        code=code,
        retryable=status >= 500 or status == 429,
    )


def _read(response: httpx.Response, what: str, parse: Callable[[Any], _T]) -> _T:
    if not response.is_success:
        raise _refusal(response, what)
    try:
        return parse(response.json())
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    # Raised out here so it doesn't carry the parser's error, which holds the
    # whole answer and with it the link.
    raise CredentialBrokerError(
        f"The gateway's answer to {what} can't be read", code="invalid_response"
    )


def _check_revoked(body: Any) -> None:
    if body["state"] != "revoked":
        raise ValueError("the account isn't revoked")


class _PrincipalRequests:
    """Everything a principal's handles do but the HTTP call, for both clients."""

    def __init__(self, client: Client | AsyncClient, user_id: str) -> None:
        self._client = client
        self._user_id = _trimmed(user_id, "user_id")

    def _url(self, resource: str) -> str:
        return f"{self._client.gateway_url}/v1/principals/{_segment(self._user_id)}/{resource}"

    def _headers(self) -> dict[str, str]:
        # A person's accounts belong to the key's environment, not to the
        # deployment this code runs in.
        return self._client._build_headers(include_ambient_deployment_id=False)

    def _link_request(self, provider: str, return_to: str | None) -> dict[str, Any]:
        body = {"provider": provider}
        if return_to is not None:
            body["return_to"] = return_to
        return {"url": self._url("connect-links"), "json": body, "headers": self._headers()}

    def _link(self, response: httpx.Response) -> ConnectLink:
        return _read(response, "the connect link", _connect_link)

    def _list_request(self) -> dict[str, Any]:
        return {"url": self._url("accounts"), "headers": self._headers()}

    def _listed(self, response: httpx.Response) -> list[ConnectedAccountInfo]:
        return _read(response, "the list of connected accounts", _accounts)

    def _revoke_request(self, connected_account_id: str) -> dict[str, Any]:
        account = _segment(_trimmed(connected_account_id, "connected_account_id"))
        return {"url": self._url(f"accounts/{account}"), "headers": self._headers()}

    def _revoked(self, connected_account_id: str, response: httpx.Response) -> None:
        try:
            _read(response, "revoking the connected account", _check_revoked)
        except ConnectedAccountNotFoundError as error:
            error.connected_account_id = connected_account_id.strip()
            raise


class PrincipalAccounts(_PrincipalRequests):
    """The accounts a person connected, through ``Client`` (preview)."""

    _client: Client

    def list(self) -> list[ConnectedAccountInfo]:
        """The person's connected accounts, with no token or key.

        The accounts in use come first, then revoked ones, newest first, at
        most 100 in all. A person has one account in use for each provider, so
        only old revoked ones can be left out.

        Raises:
            CredentialBrokerError: The gateway refused, with the reason as its
                ``code``: ``"scope_required"`` for an API key without the
                ``accounts`` scope. ``retryable`` for a 429 or a 5xx.
        """
        return self._listed(self._client._client.get(**self._list_request()))

    def revoke(self, connected_account_id: str) -> None:
        """Disconnect one of the person's accounts.

        AGNT5 stops using the account within 30 seconds, in runs under way
        too, deletes its copy of the token and asks the provider to revoke it.
        A key the person pasted keeps working at its provider until they
        delete it there. Revoking a revoked account changes nothing, and
        connecting again makes a new account with a new id.

        Args:
            connected_account_id: The id, from ``list``.

        Raises:
            ConnectedAccountNotFoundError: The person has no connected account
                with this id.
            CredentialBrokerError: Any other refusal, as for ``list``.
        """
        request = self._revoke_request(connected_account_id)
        self._revoked(connected_account_id, self._client._client.delete(**request))


class PrincipalProxy(_PrincipalRequests):
    """One of your users, through ``Client`` (preview)."""

    _client: Client

    @property
    def accounts(self) -> PrincipalAccounts:
        """The accounts the person connected. Getting it sends nothing."""
        return PrincipalAccounts(self._client, self._user_id)

    def connect_link(self, provider: str, *, return_to: str | None = None) -> ConnectLink:
        """Make a link where the person connects their account at ``provider``.

        The page behind it asks for their consent or for a key, whichever the
        provider uses. Each call makes a new link, so calling again after a
        failure is safe.

        Args:
            provider: The provider, such as ``"github"``.
            return_to: Where the page sends the person afterwards: an
                ``https`` address on one of the environment's allowed redirect
                hosts. Without it they end on a page that says the account is
                connected.

        Raises:
            ConnectLinkError: The link can't be made; ``reason`` says why.
            CredentialBrokerError: Any other refusal, as for ``accounts.list``.
        """
        return self._link(self._client._client.post(**self._link_request(provider, return_to)))


class AsyncPrincipalAccounts(_PrincipalRequests):
    """The accounts a person connected, through ``AsyncClient`` (preview)."""

    _client: AsyncClient

    async def list(self) -> list[ConnectedAccountInfo]:
        """The person's connected accounts, as ``PrincipalAccounts.list``."""
        http = await self._client._ensure_client()
        return self._listed(await http.get(**self._list_request()))

    async def revoke(self, connected_account_id: str) -> None:
        """Disconnect one of the person's accounts, as ``PrincipalAccounts.revoke``."""
        http = await self._client._ensure_client()
        request = self._revoke_request(connected_account_id)
        self._revoked(connected_account_id, await http.delete(**request))


class AsyncPrincipalProxy(_PrincipalRequests):
    """One of your users, through ``AsyncClient`` (preview)."""

    _client: AsyncClient

    @property
    def accounts(self) -> AsyncPrincipalAccounts:
        """The accounts the person connected. Getting it sends nothing."""
        return AsyncPrincipalAccounts(self._client, self._user_id)

    async def connect_link(self, provider: str, *, return_to: str | None = None) -> ConnectLink:
        """Make a link where the person connects their account, as
        ``PrincipalProxy.connect_link``."""
        http = await self._client._ensure_client()
        return self._link(await http.post(**self._link_request(provider, return_to)))
