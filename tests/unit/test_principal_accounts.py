"""The customer's backend asks for connect links, and lists and revokes accounts
through ``client.principal(user_id)``, against a local gateway."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import traceback
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Callable

import httpx
import pytest

import agnt5
from agnt5 import AsyncClient, Client, ConnectedAccountInfo, ConnectLink
from agnt5.exceptions import (
    AGNT5Error,
    ConnectedAccountNotFoundError,
    ConnectLinkError,
    CredentialBrokerError,
)

MODES = ["sync", "async"]
KEY = "agnt5_sk_test"
SECRET = "MARKERtoken"
LINK_URL = f"https://connect.example.com/connect/{SECRET}"
LINK = {"url": LINK_URL, "expires_at": "2026-12-23T18:15:00Z"}
GITHUB = {
    "connected_account_id": "3f0c0f0e-6a55-4a37-8a0c-0d7f0f1f2a11",
    "provider": "github",
    "state": "active",
    "scopes": ["read:user", "repo"],
    "provider_account_id": "octocat",
    "connected_at": "2026-12-23T18:00:00Z",
}
# What the API answers for an account connected with a pasted key.
RESEND = {
    **GITHUB,
    "provider": "resend",
    "scopes": [],
    "provider_account_id": None,
    "connected_at": "2026-12-23T18:00:00.123456789Z",
}
PRINCIPAL_CALLS = [
    lambda principal: principal.connect_link("github"),
    lambda principal: principal.accounts.list(),
    lambda principal: principal.accounts.revoke("account-1"),
]


class Gateway:
    """A local HTTP server that gives one answer and keeps what it was sent."""

    def __init__(self) -> None:
        self.status, self.body = 200, b""
        self.requests: list[tuple[str, str, dict[str, str], bytes]] = []
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def answer(self) -> None:
                sent = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                headers = {name.lower(): value for name, value in self.headers.items()}
                gateway.requests.append((self.command, self.path, headers, sent))
                self.send_response(gateway.status)
                self.send_header("Content-Length", str(len(gateway.body)))
                self.end_headers()
                self.wfile.write(gateway.body)

            do_GET = do_POST = do_DELETE = answer  # noqa: N815

            def log_message(self, *args: Any) -> None:
                pass

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(
            target=self._server.serve_forever, args=(0.01,), daemon=True
        )
        self._thread.start()

    def answers(self, status: int, body: Any) -> Gateway:
        self.status = status
        self.body = body if isinstance(body, bytes) else json.dumps(body).encode()
        return self

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()


@pytest.fixture
def gateway(monkeypatch):
    for name in ("AGNT5_API_KEY", "AGNT5_DEPLOYMENT_ID", "AGNT5_TENANT_ID"):
        monkeypatch.delenv(name, raising=False)
    server = Gateway()
    yield server
    server.close()


def call(mode: str, gateway: Gateway, ask: Callable[[Any], Any], user_id: str = "u_sam") -> Any:
    """Make one call on a principal, from a sync or an async client."""
    if mode == "sync":
        client = Client(gateway.url, api_key=KEY)
        try:
            return ask(client.principal(user_id))
        finally:
            client.close()

    async def go() -> Any:
        async with AsyncClient(gateway.url, api_key=KEY) as client:
            return await ask(client.principal(user_id))

    return asyncio.run(go())


@pytest.mark.parametrize("mode", MODES)
def test_connect_link_returns_the_url_and_its_expiry(mode, gateway):
    gateway.answers(201, LINK)
    link = call(
        mode,
        gateway,
        lambda p: p.connect_link("github", return_to="https://app.example.com/settings"),
    )
    assert link == ConnectLink(
        url=LINK_URL, expires_at=datetime(2026, 12, 23, 18, 15, tzinfo=timezone.utc)
    )
    [(method, path, headers, sent)] = gateway.requests
    assert (method, path) == ("POST", "/v1/principals/u_sam/connect-links")
    assert headers["x-api-key"] == KEY
    assert json.loads(sent) == {
        "provider": "github",
        "return_to": "https://app.example.com/settings",
    }


@pytest.mark.parametrize("mode", MODES)
def test_connect_link_sends_return_to_only_when_given(mode, gateway):
    gateway.answers(201, LINK)
    call(mode, gateway, lambda p: p.connect_link("github"))
    # An empty address is the caller's mistake, which the API refuses.
    call(mode, gateway, lambda p: p.connect_link("github", return_to=""))
    assert [json.loads(request[3]) for request in gateway.requests] == [
        {"provider": "github"},
        {"provider": "github", "return_to": ""},
    ]


@pytest.mark.parametrize("mode", MODES)
def test_list_returns_the_principals_accounts(mode, gateway):
    gateway.answers(200, {"accounts": [GITHUB, RESEND]})
    accounts = call(mode, gateway, lambda p: p.accounts.list())
    assert accounts == [
        ConnectedAccountInfo(
            connected_account_id=GITHUB["connected_account_id"],
            provider="github",
            state="active",
            scopes=("read:user", "repo"),
            provider_account_id="octocat",
            connected_at=datetime(2026, 12, 23, 18, tzinfo=timezone.utc),
        ),
        ConnectedAccountInfo(
            connected_account_id=GITHUB["connected_account_id"],
            provider="resend",
            state="active",
            scopes=(),
            provider_account_id=None,
            connected_at=datetime(2026, 12, 23, 18, 0, 0, 123456, tzinfo=timezone.utc),
        ),
    ]
    [(method, path, headers, _)] = gateway.requests
    assert (method, path) == ("GET", "/v1/principals/u_sam/accounts")
    assert headers["x-api-key"] == KEY


@pytest.mark.parametrize("mode", MODES)
def test_list_says_why_an_account_cant_be_used(mode, gateway):
    lacks_scope = {
        **GITHUB,
        "reason": "permission_missing",
        "reason_since": "2026-12-24T09:30:00Z",
        "missing_scopes": ["gist"],
    }
    works = {**GITHUB, "reason": None, "reason_since": None, "missing_scopes": []}
    gateway.answers(200, {"accounts": [lacks_scope, works]})
    first, second = call(mode, gateway, lambda p: p.accounts.list())
    assert (first.state, first.reason, first.missing_scopes) == (
        "active",
        "permission_missing",
        ("gist",),
    )
    assert first.reason_since == datetime(2026, 12, 24, 9, 30, tzinfo=timezone.utc)
    assert (second.reason, second.reason_since, second.missing_scopes) == (None, None, ())


@pytest.mark.parametrize("mode", MODES)
def test_revoke_ends_one_account(mode, gateway):
    gateway.answers(
        200, {"connected_account_id": "a/b", "state": "revoked", "key_still_valid": True}
    )
    assert call(mode, gateway, lambda p: p.accounts.revoke(" a/b ")) is None
    [(method, path, headers, sent)] = gateway.requests
    assert (method, path, sent) == ("DELETE", "/v1/principals/u_sam/accounts/a%2Fb", b"")
    assert headers["x-api-key"] == KEY


@pytest.mark.parametrize("mode", MODES)
def test_revoking_an_account_the_person_doesnt_have_raises_not_found(mode, gateway):
    gateway.answers(404, {"error": "No such account.", "error_code": "CONNECTED_ACCOUNT_NOT_FOUND"})
    with pytest.raises(ConnectedAccountNotFoundError, match="No such account") as refused:
        call(mode, gateway, lambda p: p.accounts.revoke("someone-elses"))
    assert refused.value.code == "connected_account_not_found"
    assert refused.value.connected_account_id == "someone-elses"
    assert not refused.value.retryable


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("body", [b"{", {}, {"state": "active"}, []])
def test_an_answer_that_doesnt_say_revoked_raises(mode, gateway, body):
    gateway.answers(200, body)
    with pytest.raises(CredentialBrokerError) as refused:
        call(mode, gateway, lambda p: p.accounts.revoke("account-1"))
    assert refused.value.code == "invalid_response"


@pytest.mark.parametrize("mode", MODES)
def test_revoke_needs_an_id(mode, gateway):
    with pytest.raises(ValueError):
        call(mode, gateway, lambda p: p.accounts.revoke(" "))
    assert gateway.requests == []


@pytest.mark.parametrize("mode", MODES)
def test_list_is_empty_for_a_principal_with_no_accounts(mode, gateway):
    gateway.answers(200, {"accounts": []})
    assert call(mode, gateway, lambda p: p.accounts.list()) == []


@pytest.mark.parametrize("mode", MODES)
def test_list_takes_states_and_fields_a_newer_runtime_adds(mode, gateway):
    gateway.answers(200, {"accounts": [{**GITHUB, "state": "sleeping", "new": 1}], "next": "x"})
    [account] = call(mode, gateway, lambda p: p.accounts.list())
    assert account.state == "sleeping"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("user_id", "segment"),
    [
        ("u/sam", "u%2Fsam"),
        ("../../runs", "..%2F..%2Fruns"),
        (".", "%2E"),
        ("..", "%2E%2E"),
        ("sam smith", "sam%20smith"),
        ("sam?x=1#y", "sam%3Fx%3D1%23y"),
        ("50%2F", "50%252F"),
        ("zoë", "zo%C3%AB"),
        ("  u_sam\n", "u_sam"),
    ],
)
def test_the_user_id_is_one_encoded_path_segment(mode, gateway, user_id, segment):
    gateway.answers(201, LINK)
    call(mode, gateway, lambda p: p.connect_link("github"), user_id)
    gateway.answers(200, {"accounts": []})
    call(mode, gateway, lambda p: p.accounts.list(), user_id)
    assert [request[1] for request in gateway.requests] == [
        f"/v1/principals/{segment}/connect-links",
        f"/v1/principals/{segment}/accounts",
    ]


@pytest.mark.parametrize("client_type", [Client, AsyncClient])
def test_principal_refuses_an_id_that_names_no_one(client_type):
    client = client_type("http://gateway.test")
    for empty in ("", " \t\n"):
        with pytest.raises(ValueError, match="user_id"):
            client.principal(empty)
    with pytest.raises(TypeError, match="user_id"):
        client.principal(None)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "reason",
    ["provider_not_supported", "no_oauth_app", "return_to_not_allowed", "a_newer_reason"],
)
def test_a_refused_link_raises_connect_link_error(mode, gateway, reason):
    said = "This environment has no OAuth app for github. Set one up first."
    gateway.answers(
        400,
        {
            "error": said,
            "error_code": "CONNECT_LINK_REFUSED",
            "reason": reason,
            "provider": "github",
        },
    )
    with pytest.raises(ConnectLinkError) as caught:
        call(mode, gateway, PRINCIPAL_CALLS[0])
    error = caught.value
    assert isinstance(error, CredentialBrokerError) and isinstance(error, AGNT5Error)
    assert (error.reason, error.code, error.retryable) == (reason, "CONNECT_LINK_REFUSED", False)
    assert said in str(error)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("ask", PRINCIPAL_CALLS)
def test_a_key_without_the_accounts_scope_raises_scope_required(mode, gateway, ask):
    gateway.answers(
        403,
        {
            "error": "insufficient scope: this operation requires the `accounts` scope",
            "error_code": "INSUFFICIENT_SCOPES",
            "required_scope": "accounts",
        },
    )
    with pytest.raises(CredentialBrokerError, match="`accounts` scope") as caught:
        call(mode, gateway, ask)
    assert type(caught.value) is CredentialBrokerError
    assert (caught.value.code, caught.value.retryable) == ("scope_required", False)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("ask", PRINCIPAL_CALLS)
@pytest.mark.parametrize(
    ("status", "body", "code", "retryable"),
    [
        (400, {"error": "bad", "error_code": "INVALID_PRINCIPAL"}, "INVALID_PRINCIPAL", False),
        (401, {"error": "bad", "error_code": "INVALID_API_KEY"}, "INVALID_API_KEY", False),
        (
            403,
            {"error": "bad", "error_code": "KEY_NOT_FOR_ENVIRONMENT"},
            "KEY_NOT_FOR_ENVIRONMENT",
            False,
        ),
        (
            404,
            {"error": "off", "error_code": "CONNECTED_ACCOUNTS_NOT_ENABLED"},
            "CONNECTED_ACCOUNTS_NOT_ENABLED",
            False,
        ),
        (
            503,
            {"error": "try again", "error_code": "CONNECT_LINKS_UNAVAILABLE"},
            "CONNECT_LINKS_UNAVAILABLE",
            True,
        ),
        (429, {"error": "slow down"}, "http_429", True),
        # A gateway older than these routes has no such path.
        (404, b"", "CONNECTED_ACCOUNTS_NOT_ENABLED", False),
        (401, {"error": "authentication required"}, "http_401", False),
        (502, b"<html>bad gateway</html>", "http_502", True),
        (400, [1], "http_400", False),
    ],
)
def test_any_other_refusal_keeps_the_apis_code(mode, gateway, ask, status, body, code, retryable):
    gateway.answers(status, body)
    with pytest.raises(CredentialBrokerError) as caught:
        call(mode, gateway, ask)
    assert type(caught.value) is CredentialBrokerError
    assert (caught.value.code, caught.value.retryable) == (code, retryable)
    # Asking again is the caller's choice.
    assert len(gateway.requests) == 1


@pytest.mark.parametrize("mode", MODES)
def test_a_links_url_is_in_no_repr_or_log(mode, gateway, caplog):
    caplog.set_level(logging.DEBUG)
    gateway.answers(201, LINK)
    link = call(mode, gateway, PRINCIPAL_CALLS[0])
    assert link.url == LINK_URL
    for shown in (repr(link), str(link), f"{link}", repr([link]), caplog.text):
        assert SECRET not in shown
    assert "2026" in repr(link)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "body",
    [
        json.dumps(LINK).encode()[:-1],
        {"url": LINK_URL},
        {"url": LINK_URL, "expires_at": SECRET},
        {"url": [LINK_URL], "expires_at": LINK["expires_at"]},
        {"url": "", "expires_at": LINK["expires_at"]},
        [LINK_URL],
    ],
)
def test_an_unreadable_link_raises_an_error_without_it(mode, gateway, body):
    gateway.answers(201, body)
    with pytest.raises(CredentialBrokerError) as caught:
        call(mode, gateway, PRINCIPAL_CALLS[0])
    assert caught.value.code == "invalid_response"
    assert SECRET not in "".join(traceback.format_exception(caught.value))
    # A JSON error carries the whole document it failed on.
    assert caught.value.__cause__ is None and caught.value.__context__ is None


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "body",
    [b"{", {}, {"accounts": ["x"]}, {"accounts": [{**GITHUB, "connected_at": None}]}],
)
def test_an_unreadable_list_raises_rather_than_reading_as_empty(mode, gateway, body):
    gateway.answers(200, body)
    with pytest.raises(CredentialBrokerError) as caught:
        call(mode, gateway, PRINCIPAL_CALLS[1])
    assert caught.value.code == "invalid_response"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("ask", PRINCIPAL_CALLS)
def test_a_gateway_that_cant_be_reached_raises_the_clients_own_error(mode, ask):
    gone = Gateway()
    gone.close()
    with pytest.raises(httpx.ConnectError):
        call(mode, gone, ask)


def test_a_call_isnt_pinned_to_the_ambient_deployment(gateway, monkeypatch):
    monkeypatch.setenv("AGNT5_DEPLOYMENT_ID", "dep-ambient")
    gateway.answers(200, {"accounts": []})
    for mode in MODES:
        call(mode, gateway, PRINCIPAL_CALLS[1])
    assert all("x-deployment-id" not in request[2] for request in gateway.requests)


def test_the_handles_are_exported_and_typed_per_client():
    sync = Client("http://gateway.test").principal("u_sam")
    waiting = AsyncClient("http://gateway.test").principal("u_sam")
    assert type(sync) is agnt5.PrincipalProxy
    assert type(sync.accounts) is agnt5.PrincipalAccounts
    assert type(waiting) is agnt5.AsyncPrincipalProxy
    assert type(waiting.accounts) is agnt5.AsyncPrincipalAccounts
    names = {
        "AsyncPrincipalAccounts",
        "AsyncPrincipalProxy",
        "ConnectLink",
        "ConnectLinkError",
        "ConnectedAccountInfo",
        "PrincipalAccounts",
        "PrincipalProxy",
    }
    assert names <= set(agnt5.__all__)
    for accounts in (sync.accounts, waiting.accounts):
        assert not hasattr(accounts, "audit")
