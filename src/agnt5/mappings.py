"""Verified mappings: one outside identity of a person, mapped to a user id.

A mapping says that an identity at a provider, such as GitHub login
``"alex-dev"``, is one of your users, such as ``"u_123"``, in the client's
environment. A webhook trigger on an agent declared ``per="user"`` names the
provider whose mappings resolve its key, so the event reaches that user's
agent instance. Reach them through ``Client.mappings`` or
``AsyncClient.mappings``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import httpx

from .exceptions import AgentInstancesUnavailableError, InvalidMappingError

if TYPE_CHECKING:
    from .client import AsyncClient, Client

__all__ = ["AsyncMappings", "Mapping", "Mappings"]


@dataclass(frozen=True)
class Mapping:
    """One outside identity of a person and the user id it maps to."""

    provider: str
    external_id: str
    user_id: str
    """Always one person."""
    from_connected_account: bool
    """Whether the person proved the identity by connecting their account,
    rather than your backend setting it."""


def _require(name: str, value: str) -> None:
    # An empty value can't name anyone; refuse it before the request, with
    # the same error the gateway gives.
    if not isinstance(value, str) or not value.strip():
        raise InvalidMappingError(f"{name} must be a non-empty string")


def _identity_path(provider: str, external_id: str) -> str:
    _require("provider", provider)
    _require("external_id", external_id)
    # Each part is one path segment, so a "/" in an id can't change the route.
    return f"/v1/mappings/{quote(provider, safe='')}/{quote(external_id, safe='')}"


def _list_params(
    provider: Optional[str], user_id: Optional[str], limit: int, before: Optional[str]
) -> Dict[str, Any]:
    params: Dict[str, Any] = {"limit": limit}
    if provider is not None:
        params["provider"] = provider
    if user_id is not None:
        params["user_id"] = user_id
    if before is not None:
        params["before"] = before
    return params


def _parse(item: Dict[str, Any]) -> Mapping:
    return Mapping(
        provider=item["provider"],
        external_id=item["external_id"],
        user_id=item["user_id"],
        from_connected_account=bool(item.get("from_connected_account", False)),
    )


def _check(response: httpx.Response) -> None:
    if response.is_success:
        return
    try:
        body = response.json()
    except ValueError:
        body = {}
    if isinstance(body, dict) and body.get("error_code") == "INVALID_MAPPING":
        raise InvalidMappingError(str(body.get("error") or "the gateway refused the mapping"))
    if isinstance(body, dict) and body.get("error_code") == "INSTANCES_NOT_ENABLED":
        # The gateway serves mappings only while agent ingress is on for the
        # project.
        raise AgentInstancesUnavailableError("instances_not_enabled")
    response.raise_for_status()


def _request(
    method: str, path: str, *, user_id: Optional[str] = None
) -> Tuple[str, str, Optional[Dict[str, Any]]]:
    if user_id is not None:
        _require("user_id", user_id)
        return method, path, {"user_id": user_id}
    return method, path, None


class Mappings:
    """Verified mappings in the client's environment, through ``Client``."""

    def __init__(self, client: "Client") -> None:
        self._client = client

    def _send(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        url = self._client.gateway_url + path
        response = self._client._client.request(
            method, url, headers=self._client._build_headers(), **kwargs
        )
        _check(response)
        return response

    def set(self, provider: str, external_id: str, user_id: str) -> Mapping:
        """Map an outside identity to a user id, replacing any earlier user id.

        Events routed after the call use the new user id; events already
        accepted keep theirs.

        Raises:
            InvalidMappingError: An empty provider, outside id or user id.
            AgentInstancesUnavailableError: Agent instances aren't enabled
                for the project.
        """
        method, path, body = _request("PUT", _identity_path(provider, external_id), user_id=user_id)
        return _parse(self._send(method, path, json=body).json())

    def remove(self, provider: str, external_id: str) -> None:
        """Remove a mapping. Later events for the identity are quarantined.

        Removing a mapping that doesn't exist changes nothing.
        """
        self._send("DELETE", _identity_path(provider, external_id))

    def list(
        self,
        *,
        provider: Optional[str] = None,
        user_id: Optional[str] = None,
        limit: int = 100,
        before: Optional[str] = None,
    ) -> List[Mapping]:
        """The environment's mappings, ordered by provider and outside id.

        Pass the last mapping's ``f"{provider}/{external_id}"`` as ``before``
        to read the next page.
        """
        response = self._send(
            "GET", "/v1/mappings", params=_list_params(provider, user_id, limit, before)
        )
        return [_parse(item) for item in response.json().get("items", [])]


class AsyncMappings:
    """Verified mappings in the client's environment, through ``AsyncClient``."""

    def __init__(self, client: "AsyncClient") -> None:
        self._client = client

    async def _send(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        http = await self._client._ensure_client()
        url = self._client.gateway_url + path
        response = await http.request(method, url, headers=self._client._build_headers(), **kwargs)
        _check(response)
        return response

    async def set(self, provider: str, external_id: str, user_id: str) -> Mapping:
        """Map an outside identity to a user id, replacing any earlier user id.

        Events routed after the call use the new user id; events already
        accepted keep theirs.

        Raises:
            InvalidMappingError: An empty provider, outside id or user id.
            AgentInstancesUnavailableError: Agent instances aren't enabled
                for the project.
        """
        method, path, body = _request("PUT", _identity_path(provider, external_id), user_id=user_id)
        return _parse((await self._send(method, path, json=body)).json())

    async def remove(self, provider: str, external_id: str) -> None:
        """Remove a mapping. Later events for the identity are quarantined.

        Removing a mapping that doesn't exist changes nothing.
        """
        await self._send("DELETE", _identity_path(provider, external_id))

    async def list(
        self,
        *,
        provider: Optional[str] = None,
        user_id: Optional[str] = None,
        limit: int = 100,
        before: Optional[str] = None,
    ) -> List[Mapping]:
        """The environment's mappings, ordered by provider and outside id.

        Pass the last mapping's ``f"{provider}/{external_id}"`` as ``before``
        to read the next page.
        """
        response = await self._send(
            "GET", "/v1/mappings", params=_list_params(provider, user_id, limit, before)
        )
        return [_parse(item) for item in response.json().get("items", [])]
