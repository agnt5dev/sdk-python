"""Connected accounts: declarations, and requests through the credential broker."""

import asyncio
import json
import logging

import httpx
import pytest

import agnt5
from agnt5 import (
    Agent,
    AgentRegistry,
    BrokerRefusedError,
    BrokerTimeoutError,
    BrokerUnavailableError,
    ConfigurationError,
    ConnectedAccount,
    ConnectedAccountNotFoundError,
    ConnectedAccountNotOwnedError,
    ConnectedAccountRequiredError,
    ConnectedAccountRevokedError,
    Context,
    CredentialBrokerError,
    Tool,
    tool,
)
from agnt5 import _connected_accounts as accounts_module
from agnt5.worker import Worker

BASE = "https://credentials.agnt5.test"
TOKEN = "worker-credentials-token"
PATH = "/v21.0/1055/messages"


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    monkeypatch.setattr(accounts_module, "_registered_labels", None)
    before = AgentRegistry.all()
    AgentRegistry.clear()
    yield
    AgentRegistry.clear()
    for agent in before.values():
        AgentRegistry.register(agent)


def whatsapp(label="whatsapp", **changes):
    fields = {"provider": "whatsapp", "paths": ["/v21.0/1055/"], "owner": "project", **changes}
    return ConnectedAccount(label, **fields)


def users_github(label="github", **changes):
    fields = {"provider": "github", "paths": ["/user"], "owner": "principal", **changes}
    return ConnectedAccount(label, **fields)


def make_agent(name="support", accounts=(), tools=(), **options):
    return Agent(
        name=name,
        model="openai/gpt-5-mini",
        instructions="Help.",
        tools=list(tools),
        accounts=accounts,
        **options,
    )


def tool_using(handler, *labels, name="send"):
    return Tool(name=name, description="", handler=handler, accounts=labels, durable=False)


def context():
    return Context(run_id="run-1", correlation_id="c-1", parent_correlation_id="")


class Broker:
    """Answers as the broker would, and keeps what it was sent."""

    def __init__(self):
        self.requests = []
        self.answer = httpx.Response(200, json={"ok": True})

    async def handle(self, request):
        await request.aread()
        self.requests.append(request)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def refuses(self, status, code, **error):
        body = {"error": {"code": code, "message": f"because {code}", "retryable": False, **error}}
        self.answer = httpx.Response(status, json=body, headers={"X-Agnt5-Broker-Error": code})


@pytest.fixture
def broker(monkeypatch):
    fake = Broker()
    transport = httpx.MockTransport(fake.handle)

    async def access():
        return BASE, TOKEN

    monkeypatch.setattr(accounts_module, "_broker_access", access)
    monkeypatch.setattr(accounts_module, "_broker_base_url", lambda: BASE)
    monkeypatch.setattr(accounts_module, "_shared_transport", lambda: transport)
    return fake


async def in_tool(use, label="whatsapp"):
    """Run ``use(client)`` inside a tool of an agent that declares the label."""

    async def handler(ctx):
        return await use(ctx.http(label))

    send = tool_using(handler, label)
    make_agent(accounts=[whatsapp(label)], tools=[send])
    return await send.invoke(context())


# Declarations


@pytest.mark.parametrize(
    ("accounts", "says"),
    [
        ([whatsapp(), whatsapp(paths=["/x"])], "twice"),
        ([whatsapp(provider="acme")], "doesn't publish"),
        ([whatsapp("openai")], "model provider"),
        ([whatsapp(paths=[])], "no paths"),
        ([whatsapp(paths=["v21.0/1055"])], 'start with "/"'),
        ([whatsapp(scopes=["messages"])], "static key"),
        ([whatsapp(owner="principal")], 'owner="project"'),
        ([users_github(provider="notion")], 'owner="project"'),
        ([users_github(owner="anyone")], '"project" or "principal"'),
        ([users_github(provider="resend", scopes=["send"])], "static key"),
        ([whatsapp("")], "needs a label"),
        ([whatsapp("..")], "needs a label"),
        (whatsapp(), "must be a list"),
        (["whatsapp"], "must hold ConnectedAccount"),
    ],
)
def test_an_account_that_could_never_work_fails_to_register(accounts, says):
    with pytest.raises(ConfigurationError, match=says):
        make_agent(accounts=accounts)
    assert AgentRegistry.all() == {}


@pytest.mark.parametrize("provider", ["github", "linear", "notion", "resend", "slack", "whatsapp"])
def test_every_published_provider_can_be_declared(provider):
    account = whatsapp("line", provider=provider)

    assert make_agent(accounts=[account]).accounts == (account,)


def test_a_lone_string_is_not_a_list_of_paths_or_labels():
    with pytest.raises(ConfigurationError, match="paths"):
        ConnectedAccount("whatsapp", provider="whatsapp", paths="/v21.0/1055")
    with pytest.raises(ConfigurationError, match="accounts"):

        @tool(accounts="whatsapp")
        async def send(ctx: Context) -> None: ...


def test_a_tool_naming_an_undeclared_label_fails_naming_both():
    async def handler(ctx): ...

    with pytest.raises(ConfigurationError, match="'send'.*'sales'"):
        make_agent(accounts=[whatsapp()], tools=[tool_using(handler, "sales")])


def test_a_declaration_is_frozen_and_registered_with_the_agent():
    agent = make_agent(accounts=[whatsapp()])
    assert agent.accounts == (whatsapp(),)
    with pytest.raises(AttributeError):
        agent.accounts[0].label = "other"
    metadata = accounts_module.accounts_metadata(agent)
    assert json.loads(metadata["connected_accounts"]) == [
        {
            "label": "whatsapp",
            "provider": "whatsapp",
            "owner": "project",
            "paths": ["/v21.0/1055/"],
        }
    ]
    assert accounts_module.accounts_metadata(make_agent("plain")) == {}


def registered(worker):
    return {c.name: c for c in worker._discover_components() if c.component_type == "agent"}


def test_the_worker_registers_declarations_and_refuses_agents_that_disagree(monkeypatch):
    monkeypatch.delenv("AGNT5_WORKER_MODE", raising=False)
    support = make_agent("support", accounts=[whatsapp(paths=["/a", "/b"])])
    billing = make_agent("billing", accounts=[whatsapp(paths=["/b", "/a"])])
    worker = Worker(service_name="svc", agents=[support, billing])
    assert "connected_accounts" in registered(worker)["billing"].metadata

    sales = make_agent("sales", accounts=[whatsapp(paths=["/c"])])
    with pytest.raises(ConfigurationError, match="'support' and 'sales'.*'whatsapp'"):
        registered(Worker(service_name="svc", agents=[support, sales]))


def nesting(how, *nested, name="coordinator"):
    """An agent that reaches others as tools, as ready-made tools or by handoff."""
    if how == "handoff":
        return Agent(name=name, model="openai/gpt-5-mini", instructions="Route.", handoffs=list(nested))
    return make_agent(name, tools=[agent.to_tool() if how == "to_tool" else agent for agent in nested])


@pytest.mark.parametrize("how", ["agent", "to_tool", "handoff"])
def test_a_listed_agent_registers_the_accounts_of_the_agents_it_reaches(how):
    specialist = make_agent("specialist", accounts=[whatsapp()])
    middle = nesting(how, specialist, name="middle")
    components = registered(Worker(service_name="svc", agents=[nesting(how, middle, specialist)]))
    assert list(components) == ["coordinator"]
    [account] = json.loads(components["coordinator"].metadata["connected_accounts"])
    assert account["label"] == "whatsapp"

    other = make_agent("other", accounts=[whatsapp(paths=["/c"])])
    with pytest.raises(ConfigurationError, match="'specialist' and 'other'.*'whatsapp'"):
        registered(Worker(service_name="svc", agents=[nesting(how, specialist, other)]))


def test_agents_that_hand_off_to_each_other_register_once():
    first = make_agent("first", accounts=[whatsapp()])
    second = nesting("handoff", first, name="second")
    first.handoffs.append(agnt5.Handoff(second))
    components = registered(Worker(service_name="svc", agents=[second]))
    assert len(json.loads(components["second"].metadata["connected_accounts"])) == 1


# ctx.http


async def test_a_tool_reaches_the_account_with_the_workers_token(broker):
    async def use(client):
        return await client.post(
            PATH, params={"a": "1"}, json={"to": "1"}, headers={"Authorization": "mine", "X-Agnt5-Run-Id": "mine", "X-A": "b"}
        )

    response = await in_tool(use)
    assert (response.status, response.json()) == (200, {"ok": True})
    assert response.headers["content-type"] == "application/json"
    [sent] = broker.requests
    assert (sent.method, str(sent.url)) == ("POST", f"{BASE}/c/whatsapp{PATH}?a=1")
    assert sent.headers.get_list("authorization") == [f"Bearer {TOKEN}"]
    assert sent.headers.get_list("x-agnt5-run-id") == ["run-1"]
    assert sent.headers["x-a"] == "b"
    assert sent.headers["host"] == "credentials.agnt5.test"
    assert json.loads(sent.content) == {"to": "1"}


async def test_a_label_is_one_path_segment(broker):
    await in_tool(lambda client: client.get(PATH), label="caf\u00e9+1")
    assert broker.requests[0].url.raw_path == b"/c/caf%C3%A9%2B1" + PATH.encode()


@pytest.mark.parametrize(
    "label", ["a/b", "a\\b", "a?b", "a#b", "a%b", "a\tb", "a\nb", "a\x00b", "a\x7fb"]
)
def test_a_label_that_cannot_be_a_path_segment_fails_to_register(label):
    with pytest.raises(ConfigurationError, match="can't contain"):
        make_agent(accounts=[whatsapp(label)])
    assert AgentRegistry.all() == {}


@pytest.mark.parametrize(
    ("path", "params", "sent"),
    [
        ("/x?a=1", {"b": 2}, "/x?a=1&b=2"),
        ("/x?a=1", {"a": 2}, "/x?a=1&a=2"),
        ("/x?a=1", {}, "/x?a=1"),
        ("/x?a=1", None, "/x?a=1"),
        ("/x?", {"b": 2}, "/x?b=2"),
        ("/x?a=1#part", {"b": "c d&e"}, "/x?a=1&b=c+d%26e"),
        ("/x", [("b", "1"), ("b", "2")], "/x?b=1&b=2"),
    ],
)
async def test_params_are_added_to_a_query_in_the_path(broker, path, params, sent):
    await in_tool(lambda client: client.get(path, params=params))
    assert broker.requests[0].url.raw_path.decode() == f"/c/whatsapp{sent}"


@pytest.mark.parametrize(
    ("path", "options"),
    [
        ("/x", {"headers": {"X-Note": "a\nb"}}),
        ("/x", {"headers": {"Idempotency-Key": " x"}}),
        ("/x\ny", {}),
    ],
)
async def test_a_request_that_cannot_be_written_is_not_reported_as_maybe_sent(
    monkeypatch, path, options
):
    received = []

    async def serve(reader, writer):
        received.append(await reader.read(1000))
        writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    base = "http://127.0.0.1:{}".format(server.sockets[0].getsockname()[1])

    async def access():
        return base, TOKEN

    monkeypatch.setattr(accounts_module, "_broker_access", access)
    monkeypatch.setattr(accounts_module, "_broker_base_url", lambda: base)
    try:
        with pytest.raises(CredentialBrokerError, match="nothing was sent") as refused:
            await in_tool(lambda client: client.post(path, json={}, **options))
    finally:
        await accounts_module._shared_transport().aclose()
        server.close()
    assert (refused.value.code, refused.value.retryable) == ("invalid_request", False)
    assert not b"".join(received)


async def test_a_plain_def_tool_is_still_told_ctx_http_needs_an_async_one(broker):
    @tool(accounts=["whatsapp"], durable=False)
    def send(ctx: Context) -> None:
        ctx.http("whatsapp")

    make_agent(accounts=[whatsapp()], tools=[send])
    with pytest.raises(ConfigurationError, match="async function"):
        await send.invoke(context())


async def test_a_plain_def_function_cannot_use_its_callers_account(broker):
    @agnt5.function
    def helper(ctx: agnt5.FunctionContext) -> None:
        ctx.http("whatsapp")

    async def handler(ctx):
        await agnt5.FunctionRegistry.get("helper").handler(ctx)

    send = tool_using(handler, "whatsapp")
    make_agent(accounts=[whatsapp()], tools=[send])
    with pytest.raises(ConfigurationError, match="async function"):
        await send.invoke(context())


async def test_a_request_naming_another_account_says_which(broker):
    broker.refuses(403, "connected_account_not_owned", provider="whatsapp")
    with pytest.raises(ConnectedAccountNotOwnedError) as refused:
        await in_tool(
            lambda client: client.get(PATH, headers={"X-Agnt5-Connected-Account": "acct-2"})
        )
    error = refused.value
    assert (error.code, error.label) == ("connected_account_not_owned", "whatsapp")
    assert (error.connected_account_id, error.retryable) == ("acct-2", False)
    assert "ConnectedAccountNotOwnedError" in agnt5.__all__


@pytest.mark.parametrize("status", [302, 404, 500, 503])
async def test_the_services_own_status_is_a_response(broker, status):
    broker.answer = httpx.Response(status, headers={"Location": "https://elsewhere.test/"}, content=b"x")
    response = await in_tool(lambda client: client.get(PATH))
    assert (response.status, response.content) == (status, b"x")
    assert len(broker.requests) == 1


@pytest.mark.parametrize(
    ("status", "code", "error", "expected", "fields"),
    [
        (
            403,
            "connected_account_required",
            {"provider": "whatsapp", "owner": "project"},
            ConnectedAccountRequiredError,
            {"provider": "whatsapp", "owner": "project", "connect_url": None, "retryable": False},
        ),
        (403, "connected_account_not_found", {}, ConnectedAccountNotFoundError, {"retryable": False}),
        (403, "broker_refused", {"reason": "not_declared"}, BrokerRefusedError, {"reason": "not_declared"}),
        (401, "broker_refused", {"reason": "worker"}, BrokerRefusedError, {"reason": "worker"}),
        (503, "broker_unavailable", {"retryable": True}, BrokerUnavailableError, {"retryable": True}),
        (504, "broker_timeout", {}, BrokerTimeoutError, {"retryable": False}),
        (429, "something_new", {"retryable": True}, CredentialBrokerError, {"retryable": True}),
    ],
)
async def test_each_broker_answer_raises_its_own_error(broker, status, code, error, expected, fields):
    broker.refuses(status, code, **error)
    with pytest.raises(CredentialBrokerError) as raised:
        await in_tool(lambda client: client.get(PATH))
    assert type(raised.value) is expected
    assert (raised.value.code, raised.value.label) == (code, "whatsapp")
    assert str(raised.value) == f"because {code}"
    for name, value in fields.items():
        assert getattr(raised.value, name) == value


async def test_an_unreadable_broker_answer_still_raises_its_error(broker):
    broker.answer = httpx.Response(503, content=b"<html>", headers={"X-Agnt5-Broker-Error": "broker_unavailable"})
    with pytest.raises(BrokerUnavailableError, match="whatsapp"):
        await in_tool(lambda client: client.get(PATH))


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (httpx.ConnectError("no route"), BrokerUnavailableError),
        (httpx.ConnectTimeout("slow"), BrokerUnavailableError),
        (httpx.ReadTimeout("slow"), BrokerTimeoutError),
        (httpx.RemoteProtocolError("dropped"), BrokerTimeoutError),
    ],
)
async def test_a_lost_connection_says_whether_a_write_may_have_happened(broker, failure, expected):
    broker.answer = failure
    with pytest.raises(expected) as raised:
        await in_tool(lambda client: client.post(PATH))
    assert raised.value.retryable is (expected is BrokerUnavailableError)


@pytest.mark.parametrize(
    "path",
    ["/../openai/v1/models", "/v21.0/1055/../2000/messages", "/v21.0/%2e%2E/x", "/a/..%2fb", "/./a", "v21.0/x", "https://elsewhere.test/", ""],
)
async def test_a_path_that_leaves_the_account_is_never_sent(broker, path):
    with pytest.raises(BrokerRefusedError) as raised:
        await in_tool(lambda client: client.get(path))
    assert raised.value.reason == "path"
    assert broker.requests == []


async def test_requests_travel_over_a_real_connection(monkeypatch):
    received = []

    async def serve(reader, writer):
        for _ in range(2):
            head = (await reader.readuntil(b"\r\n\r\n")).decode()
            length = int(head.lower().split("content-length: ")[1].split("\r\n")[0])
            received.append((head, await reader.readexactly(length)))
            writer.write(b"HTTP/1.1 201 Created\r\nContent-Length: 2\r\n\r\n{}")
            await writer.drain()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    host = "127.0.0.1:{}".format(server.sockets[0].getsockname()[1])

    async def access():
        return f"http://{host}", TOKEN

    monkeypatch.setattr(accounts_module, "_broker_access", access)
    monkeypatch.setattr(accounts_module, "_broker_base_url", lambda: f"http://{host}")

    async def use(client):
        # The second request reuses the first's connection: the server takes one.
        return [await client.post(PATH, json={"n": n}) for n in (1, 2)]

    try:
        answers = await in_tool(use)
    finally:
        await accounts_module._shared_transport().aclose()
        server.close()
    assert [(a.status, a.json()) for a in answers] == [(201, {}), (201, {})]
    for n, (head, body) in enumerate(received, start=1):
        assert head.startswith(f"POST /c/whatsapp{PATH} HTTP/1.1\r\n")
        assert head.count(f"\r\nHost: {host}\r\n") == 1
        assert head.count(f"Authorization: Bearer {TOKEN}") == 1
        assert json.loads(body) == {"n": n}


# transport()


async def test_a_provider_library_never_sees_the_token(broker, caplog):
    caplog.set_level(logging.DEBUG)

    async def use(client):
        async with httpx.AsyncClient(base_url=client.base_url, transport=client.transport()) as http:
            return await http.get(PATH)

    response = await in_tool(use)
    assert str(broker.requests[0].url) == f"{BASE}/c/whatsapp{PATH}"
    assert broker.requests[0].headers["authorization"] == f"Bearer {TOKEN}"
    assert broker.requests[0].headers["x-agnt5-run-id"] == "run-1"
    assert "authorization" not in response.request.headers
    assert TOKEN not in caplog.text


@pytest.mark.parametrize(
    "url",
    [
        "https://elsewhere.test/c/whatsapp/a",
        "http://credentials.agnt5.test/c/whatsapp/a",
        f"{BASE}:8443/c/whatsapp/a",
        f"{BASE}/c/whatsapp",
        f"{BASE}/c/whatsapp2/a",
        f"{BASE}/c/whatsapp/../openai/v1/models",
        f"{BASE}/c/whatsapp/%2e%2e/openai/v1/models",
    ],
)
async def test_the_transport_sends_the_token_to_the_account_alone(broker, url):
    async def use(client):
        async with httpx.AsyncClient(transport=client.transport()) as http:
            return await http.get(url)

    with pytest.raises(BrokerRefusedError):
        await in_tool(use)
    assert broker.requests == []


async def test_a_followed_redirect_never_carries_the_token_away(broker):
    broker.answer = httpx.Response(302, headers={"Location": "https://elsewhere.test/c/whatsapp/a"})

    async def use(client):
        async with httpx.AsyncClient(transport=client.transport(), follow_redirects=True) as http:
            return await http.get(client.base_url + PATH)

    with pytest.raises(BrokerRefusedError):
        await in_tool(use)
    assert len(broker.requests) == 1


# Who may call it, and where


async def test_a_tool_uses_only_the_accounts_it_names():
    async def handler(ctx):
        ctx.http("whatsapp")

    other = tool_using(handler)
    make_agent(accounts=[whatsapp()], tools=[other])
    with pytest.raises(ConfigurationError, match="without naming"):
        await other.invoke(context())


async def test_tools_running_together_keep_their_own_accounts():
    inside = asyncio.Event()

    async def names_it(ctx):
        inside.set()
        await asyncio.sleep(0.01)
        return repr(ctx.http("whatsapp"))

    async def does_not(ctx):
        await inside.wait()
        ctx.http("whatsapp")

    first, second = tool_using(names_it, "whatsapp", name="a"), tool_using(does_not, name="b")
    make_agent(accounts=[whatsapp()], tools=[first, second])
    ctx = context()
    good, bad = await asyncio.gather(first.invoke(ctx), second.invoke(ctx), return_exceptions=True)
    assert good == "BrokerClient('whatsapp')"
    assert isinstance(bad, ConfigurationError)


async def test_an_undeclared_label_and_a_call_outside_a_tool_are_mistakes():
    async def handler(ctx):
        ctx.http("whatsapp")

    with pytest.raises(ConfigurationError, match="no agent declares"):
        await tool_using(handler, "whatsapp").invoke(context())
    with pytest.raises(ConfigurationError, match="inside an agent's tool"):
        context().http("whatsapp")


async def test_an_agent_the_worker_does_not_list_is_named(broker):
    @agnt5.workflow
    async def flow(ctx): ...

    async def handler(ctx):
        return (await ctx.http("whatsapp").get(PATH)).status

    send = tool_using(handler, "whatsapp")
    notifier = make_agent("notifier", accounts=[whatsapp()], tools=[send])
    registered(Worker(service_name="svc", workflows=[flow]))
    with pytest.raises(ConfigurationError, match=r"'whatsapp'.*'notifier' to Worker\(agents="):
        await send.invoke(context())
    assert broker.requests == []

    registered(Worker(service_name="svc", workflows=[flow], agents=[nesting("agent", notifier)]))
    assert await send.invoke(context()) == 200


async def test_development_has_no_worker_credential_and_no_fallback(broker, monkeypatch):
    async def none():
        return None

    monkeypatch.setenv("WHATSAPP_TOKEN", "a-key")
    monkeypatch.setattr(accounts_module, "_broker_access", none)
    monkeypatch.setattr(accounts_module, "_broker_base_url", lambda: None)
    for use in (lambda client: client.get(PATH), lambda client: asyncio.sleep(0, client.base_url)):
        with pytest.raises(BrokerRefusedError) as raised:
            await in_tool(use)
        assert raised.value.reason == "worker"
    assert broker.requests == []


async def test_a_token_that_is_not_ready_is_retryable(broker, monkeypatch):
    async def not_yet():
        raise ConnectionError("the workload broker has not answered")

    monkeypatch.setattr(accounts_module, "_broker_access", not_yet)
    with pytest.raises(BrokerUnavailableError) as raised:
        await in_tool(lambda client: client.get(PATH))
    assert raised.value.retryable is True
    assert raised.value.provider == "whatsapp"


async def test_the_native_module_answers_none_outside_a_worker(monkeypatch):
    from agnt5 import _core

    monkeypatch.delenv("AGNT5_CREDENTIAL_BROKER_URL", raising=False)
    assert _core.credential_broker_base_url() is None
    assert await _core.credential_broker_access() is None


def test_the_public_names_are_exported():
    for name in ("ConnectedAccount", "BrokerClient", "BrokerResponse", "CredentialBrokerError"):
        assert name in agnt5.__all__


# A user's own account


LEASE = "signed-run-lease"


@pytest.fixture
def leases(monkeypatch):
    held = {"run-1": LEASE}
    monkeypatch.setattr(accounts_module, "_run_lease", held.get)
    return held


async def as_user(use):
    """Run ``use(client)`` in a tool that calls GitHub as the run's user."""

    async def handler(ctx):
        return await use(ctx.http("github"))

    send = tool_using(handler, "github")
    make_agent(accounts=[users_github()], tools=[send], per="user")
    return await send.invoke(context())


async def test_a_users_request_carries_the_runs_newest_lease(broker, leases):
    async def twice(client):
        await client.get("/user", headers={"X-Agnt5-Run-Lease": "the-tools-own"})
        leases["run-1"] = "renewed"
        async with httpx.AsyncClient(transport=client.transport()) as library:
            await library.get(client.base_url + "/user")
        return repr(client) + repr(vars(client))

    shown = await as_user(twice)
    sent = [request.headers.get_list("x-agnt5-run-lease") for request in broker.requests]
    assert sent == [[LEASE], ["renewed"]]
    assert LEASE not in shown and "renewed" not in shown


async def test_the_lease_goes_nowhere_but_the_users_account(broker, leases):
    async def elsewhere(client):
        async with httpx.AsyncClient(transport=client.transport()) as library:
            with pytest.raises(BrokerRefusedError):
                await library.get("https://evil.example/user")
            request = library.build_request("GET", client.base_url + "/user")
            await library.send(request)
        return request

    request = await as_user(elsewhere)
    assert len(broker.requests) == 1
    assert "x-agnt5-run-lease" not in request.headers


async def test_a_projects_account_is_never_sent_a_lease(broker, leases):
    await in_tool(lambda client: client.get(PATH))
    assert "x-agnt5-run-lease" not in broker.requests[0].headers


async def test_a_run_without_a_lease_still_asks_and_is_told_why(broker, leases):
    leases.clear()
    broker.refuses(403, "broker_refused", reason="lease")
    with pytest.raises(BrokerRefusedError) as refused:
        await as_user(lambda client: client.get("/user"))
    assert refused.value.reason == "lease"
    assert "x-agnt5-run-lease" not in broker.requests[0].headers


@pytest.mark.parametrize(
    ("status", "code", "reason", "expected"),
    [
        (403, "connected_account_required", "not_connected", ConnectedAccountRequiredError),
        (403, "connected_account_required", "access_removed", ConnectedAccountRequiredError),
        (403, "connected_account_required", "access_lost", ConnectedAccountRequiredError),
        (403, "connected_account_required", "permission_missing", ConnectedAccountRequiredError),
        (403, "connected_account_required", "setup_broken", ConnectedAccountRequiredError),
        (403, "connected_account_revoked", "revoked", ConnectedAccountRevokedError),
        (503, "broker_unavailable", "provider_unavailable", BrokerUnavailableError),
        (503, "broker_unavailable", "agnt5_unavailable", BrokerUnavailableError),
        (504, "broker_timeout", "provider_unavailable", BrokerTimeoutError),
    ],
)
async def test_every_reason_is_on_the_error_and_in_its_text(
    broker, leases, status, code, reason, expected
):
    broker.refuses(status, code, reason=reason, provider="github", missing_scopes=["repo"])
    with pytest.raises(expected) as refused:
        await as_user(lambda client: client.get("/user"))
    error = refused.value
    assert (error.code, error.reason) == (code, reason)
    # The model reads this text.
    assert str(error) == f"{reason}: because {code}"
    assert error.provider == "github"
    if expected is ConnectedAccountRequiredError:
        assert error.missing_scopes == ("repo",)


@pytest.mark.parametrize("failure", [httpx.ConnectError("no route"), httpx.ReadTimeout("slow")])
async def test_a_broker_that_cannot_be_reached_is_agnt5s_fault(broker, leases, failure):
    broker.answer = failure
    with pytest.raises(CredentialBrokerError) as users:
        await as_user(lambda client: client.get("/user"))
    with pytest.raises(CredentialBrokerError) as projects:
        await in_tool(lambda client: client.get(PATH))
    assert (users.value.reason, projects.value.reason) == ("agnt5_unavailable", None)
    assert (users.value.provider, projects.value.provider) == ("github", "whatsapp")


def test_scopes_are_registered_and_shared_by_a_label(monkeypatch):
    monkeypatch.delenv("AGNT5_WORKER_MODE", raising=False)
    first = make_agent("first", accounts=[users_github(scopes=["repo", "gist"])], per="user")
    same = make_agent("same", accounts=[users_github(scopes=["gist", "repo"])], per="user")
    worker = Worker(service_name="svc", agents=[first, same])
    [declared] = json.loads(registered(worker)["first"].metadata["connected_accounts"])
    assert declared["scopes"] == ["repo", "gist"]
    other = make_agent("other", accounts=[users_github(scopes=["repo"])], per="user")
    with pytest.raises(ConfigurationError, match="'first' and 'other'.*scopes"):
        registered(Worker(service_name="svc", agents=[first, other]))


async def test_a_user_who_never_connected_is_named_with_the_reason(broker, leases):
    broker.refuses(
        403, "connected_account_required", reason="not_connected", provider="github", owner="alice"
    )
    with pytest.raises(ConnectedAccountRequiredError) as refused:
        await as_user(lambda client: client.get("/user"))
    error = refused.value
    assert (error.reason, error.provider, error.owner) == ("not_connected", "github", "alice")
    assert error.connect_url is None and not error.retryable


@pytest.mark.parametrize("per", [None, "group"])
def test_a_users_account_needs_an_agent_kept_for_each_user(per):
    agent = make_agent(accounts=[users_github()], **({"per": per} if per else {}))
    with pytest.raises(ConfigurationError, match='per="user"'):
        accounts_module.check_deployment_accounts([agent])


def test_a_per_user_agents_helper_may_use_its_users_account():
    helper = make_agent("helper", accounts=[users_github()])
    front = make_agent("front", tools=[helper], per="user")
    accounts_module.check_deployment_accounts([front])
    with pytest.raises(ConfigurationError, match="'helper'"):
        accounts_module.check_deployment_accounts([front, helper])
