"""client.mappings against a fake gateway that keeps mappings as the real one does."""

from __future__ import annotations

import json
from typing import Dict, List, Tuple
from urllib.parse import unquote

import httpx
import pytest

from agnt5 import AsyncClient, Client, Mapping
from agnt5.exceptions import (
    AgentEventError,
    AgentInstancesUnavailableError,
    AGNT5Error,
    InvalidMappingError,
)


class FakeGateway:
    """The gateway's /v1/mappings routes over an in-memory table."""

    def __init__(self) -> None:
        self.mappings: Dict[Tuple[str, str], str] = {}
        self.requests: List[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert request.headers["x-api-key"] == "agnt5_sk_test"
        parts = request.url.raw_path.decode().split("?")[0].split("/")[3:]
        if request.method == "GET" and not parts:
            params = request.url.params
            items = [
                {"provider": p, "external_id": e, "user_id": u, "from_connected_account": False}
                for (p, e), u in sorted(self.mappings.items())
                if params.get("provider") in (None, p)
                and params.get("user_id") in (None, u)
                and (params.get("before") is None or f"{p}/{e}" > params["before"])
            ]
            limit = int(params.get("limit", "100"))
            return httpx.Response(200, json={"items": items[:limit], "next_before": ""})
        provider, external_id = (unquote(part) for part in parts)
        if request.method == "PUT":
            user_id = json.loads(request.content)["user_id"]
            if not user_id:
                return httpx.Response(
                    400,
                    json={
                        "error": "user_id must be 1 to 256 bytes",
                        "error_code": "INVALID_MAPPING",
                    },
                )
            self.mappings[(provider, external_id)] = user_id
            return httpx.Response(
                200,
                json={
                    "provider": provider,
                    "external_id": external_id,
                    "user_id": user_id,
                    "from_connected_account": False,
                    "updated_at": "2026-12-04T00:00:00Z",
                },
            )
        if request.method == "DELETE":
            self.mappings.pop((provider, external_id), None)
            return httpx.Response(204)
        return httpx.Response(405)


@pytest.fixture
def gateway() -> FakeGateway:
    return FakeGateway()


@pytest.fixture
def client(gateway: FakeGateway) -> Client:
    client = Client(gateway_url="http://gw.test", api_key="agnt5_sk_test")
    client._client = httpx.Client(transport=httpx.MockTransport(gateway))
    return client


# EVT-29: the customer's backend sets, lists and removes mappings, and each
# change shows at once.
def test_mappings_set_remove_list(client: Client, gateway: FakeGateway) -> None:
    mapping = client.mappings.set("github", "alex-dev", "u_123")
    assert mapping == Mapping("github", "alex-dev", "u_123", from_connected_account=False)
    client.mappings.set("github", "sam", "u_456")

    assert [m.external_id for m in client.mappings.list()] == ["alex-dev", "sam"]
    assert client.mappings.list(user_id="u_456") == [Mapping("github", "sam", "u_456", False)]

    client.mappings.remove("github", "alex-dev")
    client.mappings.remove("github", "alex-dev")  # removing it again changes nothing
    assert client.mappings.list() == [Mapping("github", "sam", "u_456", False)]

    sent = gateway.requests[-1]
    assert sent.url.params["limit"] == "100"


# EVT-31: an identity maps to one user; setting it again replaces the user id.
def test_setting_a_mapping_again_replaces_it(client: Client) -> None:
    client.mappings.set("github", "alex-dev", "u_123")
    client.mappings.set("github", "alex-dev", "u_999")
    assert client.mappings.list() == [Mapping("github", "alex-dev", "u_999", False)]


def test_an_outside_id_is_one_path_segment(client: Client, gateway: FakeGateway) -> None:
    client.mappings.set("github", "team/alex dev", "u_1")
    assert gateway.requests[-1].url.raw_path.endswith(b"/v1/mappings/github/team%2Falex%20dev")
    assert gateway.mappings == {("github", "team/alex dev"): "u_1"}


@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.mappings.set("", "alex-dev", "u_1"),
        lambda c: c.mappings.set("github", " ", "u_1"),
        lambda c: c.mappings.set("github", "alex-dev", ""),
        lambda c: c.mappings.remove("github", ""),
    ],
)
def test_an_empty_value_is_refused_before_the_request(
    client: Client, gateway: FakeGateway, call
) -> None:
    with pytest.raises(InvalidMappingError) as caught:
        call(client)
    assert caught.value.code == "INVALID_MAPPING"
    assert caught.value.retryable is False
    assert gateway.requests == []


def test_the_gateways_refusal_carries_its_reason(gateway: FakeGateway) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": "provider must be 1 to 64 lowercase letters",
                "error_code": "INVALID_MAPPING",
            },
        )

    client = Client(gateway_url="http://gw.test", api_key="agnt5_sk_test")
    client._client = httpx.Client(transport=httpx.MockTransport(refuse))
    with pytest.raises(InvalidMappingError) as caught:
        client.mappings.set("GitHub", "alex-dev", "u_1")
    assert caught.value.reason == "provider must be 1 to 64 lowercase letters"
    assert isinstance(caught.value, AgentEventError) and isinstance(caught.value, AGNT5Error)


def test_mappings_while_instances_are_off_raise_a_typed_error() -> None:
    def not_enabled(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={
                "error": "agent instances are not enabled for this project",
                "error_code": "INSTANCES_NOT_ENABLED",
            },
        )

    client = Client(gateway_url="http://gw.test", api_key="agnt5_sk_test")
    client._client = httpx.Client(transport=httpx.MockTransport(not_enabled))
    for call in (
        lambda: client.mappings.list(),
        lambda: client.mappings.set("github", "alex-dev", "u_1"),
        lambda: client.mappings.remove("github", "alex-dev"),
    ):
        with pytest.raises(AgentInstancesUnavailableError) as caught:
            call()
        assert caught.value.reason == "instances_not_enabled"
        assert caught.value.retryable is False
        assert "aren't enabled for this project" in str(caught.value)


def test_other_refusals_raise_the_http_error() -> None:
    def unavailable(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error_code": "MAPPINGS_UNAVAILABLE"})

    client = Client(gateway_url="http://gw.test", api_key="agnt5_sk_test")
    client._client = httpx.Client(transport=httpx.MockTransport(unavailable))
    with pytest.raises(httpx.HTTPStatusError):
        client.mappings.list()


@pytest.mark.asyncio
async def test_async_mappings_set_remove_list(gateway: FakeGateway) -> None:
    client = AsyncClient(gateway_url="http://gw.test", api_key="agnt5_sk_test")
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(gateway))
    assert await client.mappings.set("github", "alex-dev", "u_123") == Mapping(
        "github", "alex-dev", "u_123", False
    )
    await client.mappings.set("github", "alex-dev", "u_999")
    assert await client.mappings.list(provider="github") == [
        Mapping("github", "alex-dev", "u_999", False)
    ]
    await client.mappings.remove("github", "alex-dev")
    assert await client.mappings.list() == []
    await client.close()
