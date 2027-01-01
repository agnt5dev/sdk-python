"""Connected accounts: what an agent declares, and the client its tools use.

A tool calls an outside service through AGNT5's credential broker, which adds
the project's key, or the token of the user the run acts for, to the request.
The worker shows the broker its own short-lived token instead, and the run's
signed lease for a user's account. Only the transport here ever holds those.
"""

from __future__ import annotations

import asyncio
import contextvars
import json as jsonlib
import unicodedata
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Literal, Mapping, Optional, Sequence
from urllib.parse import quote, unquote

import httpx

from ._threads import run_in_thread
from .exceptions import (
    BrokerRefusedError,
    BrokerTimeoutError,
    BrokerUnavailableError,
    ConfigurationError,
    ConnectedAccountNotFoundError,
    ConnectedAccountNotOwnedError,
    ConnectedAccountRequiredError,
    ConnectedAccountRevokedError,
    CredentialBrokerError,
)

# The services AGNT5 publishes. Each takes a static key that a project member
# adds in Studio, which has no scopes.
_PUBLISHED_PROVIDERS = frozenset({"github", "linear", "notion", "resend", "slack", "whatsapp"})

# The services where a user can connect an account of their own.
_CONNECTABLE_PROVIDERS = frozenset({"github", "linear", "resend", "slack"})

# Of those, the ones where the user pastes a key, which has no scopes.
_PASTED_KEY_PROVIDERS = frozenset({"resend"})

# The broker serves model calls at /c/<provider> beside accounts at /c/<label>,
# so an account can't take one of these names.
_MODEL_PROVIDERS = frozenset(
    {
        "anthropic",
        "baseten",
        "deepseek",
        "fireworks",
        "google",
        "groq",
        "huggingface",
        "mistral",
        "moonshot",
        "openai",
        "openrouter",
        "together",
        "xai",
    }
)

# Set on an answer that is the broker's own rather than the provider's.
_BROKER_ERROR_HEADER = "x-agnt5-broker-error"

# Names the run a request is for in the broker's audit entry. The broker keeps
# it from the service.
_RUN_ID_HEADER = b"X-Agnt5-Run-Id"

# The run's signed lease, which says whose run it is. The broker keeps it from
# the service.
_RUN_LEASE_HEADER = b"X-Agnt5-Run-Lease"

# Where a request may name the account it means, by its id. The broker only
# checks it against the run's own.
_ACCOUNT_HEADER = "X-Agnt5-Connected-Account"

# The broker gives a provider 30 seconds and then answers itself, so this only
# has to outlast it.
_TIMEOUT = httpx.Timeout(45.0, connect=10.0)


@dataclass(frozen=True)
class ConnectedAccount:
    """(Preview) An outside service an agent's tools call with a key they never hold.

    Attributes:
        label: The name tools use for it, as in ``ctx.http("whatsapp")``. Two
            agents of one deployment that use the same label must declare it
            the same way.
        provider: The service, which fixes the host: ``"github"``, ``"linear"``,
            ``"notion"``, ``"resend"``, ``"slack"`` or ``"whatsapp"``.
        scopes: The access the tools need at a user's own account, by the
            service's names for it, such as ``["repo"]`` at GitHub. A user whose
            account lacks one gets ``ConnectedAccountRequiredError``. The
            project's OAuth app has to ask for them too. A service with a
            static key, such as WhatsApp or Resend, has none.
        paths: The paths of the service's API the tools may call. Each covers
            itself and everything under it: ``"/v21.0/1055"`` covers
            ``/v21.0/1055/messages`` and not ``/v21.0/10556``.
        owner: ``"project"`` for a key the project added in Studio.
            ``"principal"`` for the account of the user the run acts for, which
            they connected at ``"github"``, ``"linear"``, ``"resend"`` or
            ``"slack"``. Only an agent declared ``per="user"`` has such a user.
    """

    label: str
    provider: str
    scopes: Sequence[str] = ()
    paths: Sequence[str] = ()
    owner: Literal["principal", "project"] = "principal"

    def __post_init__(self) -> None:
        for name in ("scopes", "paths"):
            object.__setattr__(self, name, _strings(getattr(self, name), f"ConnectedAccount {name}"))


def _strings(value: Any, what: str) -> tuple[str, ...]:
    """``value`` as a tuple. A lone string is refused: it would be read as a
    list of its letters."""
    if isinstance(value, (str, bytes)):
        raise ConfigurationError(f"{what} must be a list of strings, such as [{value!r}]")
    items = tuple(value or ())
    for item in items:
        if not isinstance(item, str) or not item:
            raise ConfigurationError(f"{what} must be a list of strings, got {item!r} in it")
    return items


def check_accounts(
    agent: str, accounts: Optional[Iterable[Any]], tools: Iterable[Any]
) -> tuple[ConnectedAccount, ...]:
    """An agent's declared accounts, refused where the platform would refuse
    them or where no request through one could work."""
    if isinstance(accounts, (str, ConnectedAccount)):
        raise ConfigurationError(
            f"agent {agent!r}: accounts must be a list of ConnectedAccount(...), got {accounts!r}"
        )
    declared: dict[str, ConnectedAccount] = {}
    for account in accounts or ():
        if not isinstance(account, ConnectedAccount):
            raise ConfigurationError(
                f"agent {agent!r}: accounts must hold ConnectedAccount(...), got {account!r}"
            )
        _check_account(agent, account)
        if account.label in declared:
            raise ConfigurationError(
                f"agent {agent!r} declares the connected account {account.label!r} twice"
            )
        declared[account.label] = account
    for tool in tools:
        for label in getattr(tool, "accounts", ()):
            if label not in declared:
                raise ConfigurationError(
                    f"agent {agent!r}: tool {tool.name!r} uses the connected account {label!r}, "
                    f"which the agent doesn't declare. Add ConnectedAccount({label!r}, ...) "
                    "to its accounts"
                )
    return tuple(declared.values())


def _check_account(agent: str, account: ConnectedAccount) -> None:
    where = f"agent {agent!r}: connected account {account.label!r}"
    if not isinstance(account.label, str) or not account.label.strip("."):
        raise ConfigurationError(f"{where} needs a label, such as \"whatsapp\"")
    # The label is one segment of the broker's address. Escaped, these still
    # come apart on the way there, and every request would be refused.
    if any(
        char in "/\\?#%" or unicodedata.category(char) == "Cc" for char in account.label
    ):
        raise ConfigurationError(
            f"{where} has a label that can't be part of an address. It can't contain "
            "/, \\, ?, #, % or control characters"
        )
    if account.label in _MODEL_PROVIDERS:
        raise ConfigurationError(
            f"{where} has the name of a model provider, which the credential broker keeps "
            "for model calls. Choose another label"
        )
    if account.provider not in _PUBLISHED_PROVIDERS:
        names = ", ".join(sorted(_PUBLISHED_PROVIDERS))
        raise ConfigurationError(
            f"{where} names the provider {account.provider!r}, which AGNT5 doesn't publish. "
            f"The providers are: {names}"
        )
    if account.owner not in ("project", "principal"):
        raise ConfigurationError(
            f"{where} has owner={account.owner!r}. It must be \"project\" or \"principal\""
        )
    if account.owner == "principal" and account.provider not in _CONNECTABLE_PROVIDERS:
        names = ", ".join(sorted(_CONNECTABLE_PROVIDERS))
        raise ConfigurationError(
            f"{where} needs owner=\"project\": a user can't connect their own "
            f"{account.provider} account. They can at: {names}"
        )
    if account.scopes and (
        account.owner == "project" or account.provider in _PASTED_KEY_PROVIDERS
    ):
        raise ConfigurationError(
            f"{where} lists scopes, but {account.provider} takes a static key, which has none"
        )
    if not account.paths:
        raise ConfigurationError(
            f"{where} lists no paths. Name the paths its tools call, such as "
            '"/v21.0/1055/messages"'
        )
    for path in account.paths:
        if not path.startswith("/"):
            raise ConfigurationError(f"{where} has the path {path!r}, which must start with \"/\"")


def _with_nested(agents: Iterable[Any]) -> list[Any]:
    """The agents, and every agent they reach as a tool or by a handoff.

    A nested agent runs in this worker without being listed on it, so its
    accounts have to be registered by the agents that lead to it.
    """
    found: list[Any] = []
    waiting = list(agents)
    while waiting:
        agent = waiting.pop(0)
        if any(agent is seen for seen in found):
            continue
        found.append(agent)
        waiting += [
            tool.wrapped_agent
            for tool in agent.tools.values()
            if getattr(tool, "wrapped_agent", None) is not None
        ]
        waiting += [handoff.agent for handoff in agent.handoffs]
    return found


def check_deployment_accounts(agents: Iterable[Any]) -> None:
    """A label is the whole deployment's, so agents that share one must mean
    the same account, scopes and paths by it. And a user's account needs a run that
    acts for a user, which only a ``per="user"`` agent's does, for itself and
    for the agents it reaches."""
    agents = list(agents)
    for agent in agents:
        if getattr(agent, "per", None) == "user":
            continue
        for reached in _with_nested([agent]):
            for account in reached.accounts:
                if account.owner == "principal":
                    raise ConfigurationError(
                        f"agent {agent.name!r} uses the connected account {account.label!r}, which "
                        f"is a user's own, but its runs act for no user. Declare {agent.name!r} "
                        "with per=\"user\", or the account with owner=\"project\""
                    )
    first: dict[str, tuple[str, ConnectedAccount]] = {}
    for agent in _with_nested(agents):
        for account in agent.accounts:
            seen_by, seen = first.setdefault(account.label, (agent.name, account))
            if (seen.provider, seen.owner, set(seen.scopes), set(seen.paths)) != (
                account.provider,
                account.owner,
                set(account.scopes),
                set(account.paths),
            ):
                raise ConfigurationError(
                    f"agents {seen_by!r} and {agent.name!r} declare the connected account "
                    f"{account.label!r} differently. A label is shared by the whole deployment: "
                    "give both the same provider, owner, scopes and paths, or use two labels"
                )


# The labels this process's workers registered, or None before one did.
_registered_labels: Optional[set[str]] = None


def note_registered(agents: Iterable[Any]) -> None:
    """Remember the labels the listed agents register, so that ``ctx.http`` can
    name the agent that was left out."""
    global _registered_labels
    labels = {account.label for agent in _with_nested(agents) for account in agent.accounts}
    _registered_labels = (_registered_labels or set()) | labels


def accounts_metadata(agent: Any) -> dict[str, str]:
    """The declarations of an agent and the agents nested in it, as registered
    metadata, whose values are strings."""
    accounts = {
        account.label: account for each in _with_nested([agent]) for account in each.accounts
    }
    if not accounts:
        return {}
    return {
        "connected_accounts": jsonlib.dumps(
            [
                {
                    "label": account.label,
                    "provider": account.provider,
                    "owner": account.owner,
                    "paths": list(account.paths),
                    **({"scopes": list(account.scopes)} if account.scopes else {}),
                }
                for account in accounts.values()
            ]
        )
    }


# The tool whose handler is running. A context is shared by tools that run at
# the same time, so it can't say which one is asking.
running_tool: contextvars.ContextVar[Optional[Any]] = contextvars.ContextVar(
    "agnt5_running_tool", default=None
)


async def run_plain_handler(func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run a plain ``def`` handler in a thread, so it doesn't block the event loop.

    The thread gets the caller's context, so a run the handler starts is a
    child of this one and acts for the same user. It doesn't get the running
    tool: ``ctx.http`` works only in an async tool, and says so.
    """

    def call() -> Any:
        running_tool.set(None)
        return func(*args, **kwargs)

    return await run_in_thread(call)


def client_for(label: str, run_id: str) -> "BrokerClient":
    """The client for a label the running tool names, in the run it is part of."""
    tool = running_tool.get()
    if tool is None:
        raise ConfigurationError(
            f"ctx.http({label!r}) works only inside an agent's tool that is an async function"
        )
    if label not in getattr(tool, "accounts", ()):
        raise ConfigurationError(
            f"tool {tool.name!r} calls ctx.http({label!r}) without naming the account. "
            f"Declare it with @tool(accounts=[{label!r}])"
        )
    from .agent import AgentRegistry

    declarations = {
        agent.name: account
        for agent in AgentRegistry.all().values()
        for account in getattr(agent, "accounts", ())
        if account.label == label
    }
    declaring = sorted(declarations)
    if not declaring:
        raise ConfigurationError(
            f"no agent declares the connected account {label!r}. Add "
            f"ConnectedAccount({label!r}, ...) to the agent's accounts"
        )
    # An agent that only a workflow or function calls can't be found from the
    # worker's lists, so its accounts are unknown to the broker.
    if _registered_labels is not None and label not in _registered_labels:
        names = " or ".join(repr(name) for name in declaring)
        raise ConfigurationError(
            f"the connected account {label!r} isn't registered, because the worker doesn't list "
            f"the agent that declares it. Add {names} to Worker(agents=[...])"
        )
    # Every agent of a deployment means the same owner by a label.
    acts_as_user = any(account.owner == "principal" for account in declarations.values())
    return BrokerClient(label, run_id, acts_as_user, declarations[declaring[0]].provider)


@dataclass(frozen=True)
class BrokerResponse:
    """(Preview) A service's answer to a request made through ``ctx.http``.

    An error status such as ``404`` is an answer too, so check ``status``.
    """

    status: int
    headers: Mapping[str, str]
    content: bytes

    def json(self) -> Any:
        """The body, read as JSON."""
        return jsonlib.loads(self.content)


class BrokerClient:
    """(Preview) Sends requests to one connected account, as ``ctx.http(label)`` returns it.

    AGNT5's credential broker adds the account's key, so neither the request
    nor this object holds one.
    """

    def __init__(
        self, label: str, run_id: str = "", acts_as_user: bool = False, provider: str = ""
    ) -> None:
        self._label = label
        self._run_id = run_id
        self._acts_as_user = acts_as_user
        self._provider = provider

    def __repr__(self) -> str:
        return f"BrokerClient({self._label!r})"

    @property
    def base_url(self) -> str:
        """Where the account's API is, for a library that takes a base URL. Use
        it with ``transport()``.

        Raises:
            BrokerRefusedError: With reason ``"worker"``, outside a deployed worker.
        """
        base = _broker_base_url()
        if base is None:
            raise _no_worker(self._label)
        return _account_url(base, self._label)

    def transport(self) -> httpx.AsyncBaseTransport:
        """An ``httpx`` transport for a provider library built on it.

        Give the library's ``httpx.AsyncClient`` this and ``base_url``. It sends
        nothing anywhere but this account, and raises the same errors as the
        methods here for the broker's refusals. A failed connection raises
        ``httpx``'s own errors.
        """
        return _BrokerTransport(self._label, self._run_id, self._acts_as_user, self._provider)

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: Any = None,
        json: Any = None,
        content: Optional[bytes] = None,
        headers: Optional[Mapping[str, str]] = None,
    ) -> BrokerResponse:
        """Send one request and return the service's answer, whatever its status.

        Args:
            method: The HTTP method.
            path: The path in the service's API, such as ``"/v21.0/1055/messages"``.
            params: Query parameters, added to any already in ``path``.
            json: A body to send as JSON.
            content: A body to send as it is.
            headers: Headers to add. The key isn't yours to set.

        Raises:
            CredentialBrokerError: One of its subclasses, when the broker
                refuses the request or no answer came.
        """
        if not path.startswith("/") or _has_dot_segment(path):
            raise _bad_path(self._label)
        # httpx would replace a query already in the path with params.
        query = str(httpx.QueryParams(params)) if params else ""
        if query:
            path = path.partition("#")[0]
            joint = "" if path.endswith(("?", "&")) else "&" if "?" in path else "?"
            path += joint + query
        # A redirect is returned, not followed: it could lead to another path.
        async with httpx.AsyncClient(
            transport=self.transport(), timeout=_TIMEOUT, follow_redirects=False
        ) as client:
            try:
                response = await client.request(
                    method,
                    self.base_url + path,
                    json=json,
                    content=content,
                    headers=headers,
                )
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as error:
                raise BrokerUnavailableError(
                    f"The credential broker can't be reached for {self._label!r}. "
                    "Nothing was sent; try again",
                    label=self._label,
                    provider=self._provider,
                    reason=self._agnt5_unavailable(),
                ) from error
            except (
                httpx.InvalidURL,
                httpx.UnsupportedProtocol,
                # Raised for the request's headers, before any of it is written.
                httpx.LocalProtocolError,
            ) as error:
                raise _bad_request(self._label) from error
            except httpx.TransportError as error:
                raise BrokerTimeoutError(
                    f"No answer came for the request to {self._label!r}. It may have reached "
                    "the service, so check before sending a write again",
                    label=self._label,
                    provider=self._provider,
                    reason=self._agnt5_unavailable(),
                ) from error
        return BrokerResponse(
            status=response.status_code, headers=response.headers, content=response.content
        )

    def _agnt5_unavailable(self) -> Optional[str]:
        """Why a user's account didn't answer when the broker itself didn't."""
        return "agnt5_unavailable" if self._acts_as_user else None

    async def get(self, path: str, **kw: Any) -> BrokerResponse:
        """``request("GET", path, ...)``."""
        return await self.request("GET", path, **kw)

    async def post(self, path: str, **kw: Any) -> BrokerResponse:
        """``request("POST", path, ...)``."""
        return await self.request("POST", path, **kw)

    async def put(self, path: str, **kw: Any) -> BrokerResponse:
        """``request("PUT", path, ...)``."""
        return await self.request("PUT", path, **kw)

    async def patch(self, path: str, **kw: Any) -> BrokerResponse:
        """``request("PATCH", path, ...)``."""
        return await self.request("PATCH", path, **kw)

    async def delete(self, path: str, **kw: Any) -> BrokerResponse:
        """``request("DELETE", path, ...)``."""
        return await self.request("DELETE", path, **kw)


class _BrokerTransport(httpx.AsyncBaseTransport):
    """Adds the worker's token, and the run's lease for a user's account, to
    requests for one account. Refuses any other address, so a redirect or an
    absolute URL can't carry them away."""

    def __init__(self, label: str, run_id: str, acts_as_user: bool, provider: str) -> None:
        self._label = label
        self._run_id = run_id
        self._acts_as_user = acts_as_user
        self._provider = provider

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        try:
            access = await _broker_access()
        except ConnectionError as error:
            raise BrokerUnavailableError(
                f"This worker's credential for the credential broker isn't ready, so nothing was "
                f"sent to {self._label!r}. Try again",
                label=self._label,
                provider=self._provider,
                reason="agnt5_unavailable" if self._acts_as_user else None,
            ) from error
        if access is None:
            raise _no_worker(self._label)
        base, token = access
        if not _is_under(request.url, httpx.URL(_account_url(base, self._label))):
            raise _bad_path(self._label)
        # A new request, since the caller can read the headers of its own.
        headers = [
            (name, value)
            for name, value in request.headers.raw
            if name.lower()
            not in (b"authorization", b"host", _RUN_ID_HEADER.lower(), _RUN_LEASE_HEADER.lower())
        ]
        headers.append((b"Host", request.url.netloc))
        headers.append((b"Authorization", f"Bearer {token}".encode()))
        if self._run_id:
            headers.append((_RUN_ID_HEADER, self._run_id.encode()))
        # Read for each request, since a renewal replaces it. Without one the
        # broker refuses the request and says why.
        lease = _run_lease(self._run_id) if self._acts_as_user else None
        if lease:
            headers.append((_RUN_LEASE_HEADER, lease.encode()))
        response = await _shared_transport().handle_async_request(
            httpx.Request(
                request.method,
                request.url,
                headers=headers,
                stream=request.stream,
                extensions=request.extensions,
            )
        )
        if _BROKER_ERROR_HEADER in response.headers:
            try:
                body = await response.aread()
            finally:
                await response.aclose()
            raise _broker_error(
                response.headers[_BROKER_ERROR_HEADER],
                body,
                self._label,
                self._provider,
                request.headers.get(_ACCOUNT_HEADER, ""),
            )
        return response


def _broker_error(
    code: str, body: bytes, label: str, provider: str, connected_account_id: str
) -> CredentialBrokerError:
    try:
        error = jsonlib.loads(body)["error"]
        message = str(error["message"])
    except (ValueError, KeyError, TypeError):
        error, message = {}, f"The credential broker refused the request to {label!r}: {code}"
    reason = error.get("reason") or None
    provider = error.get("provider") or provider
    if reason and code != "broker_refused":
        # The text is all the model reads when the tool doesn't handle this.
        message = f"{reason}: {message}"
    if code == "connected_account_required":
        return ConnectedAccountRequiredError(
            message,
            label=label,
            provider=provider,
            owner=error.get("owner") or "",
            reason=reason,
            missing_scopes=error.get("missing_scopes") or (),
        )
    if code == "connected_account_revoked":
        return ConnectedAccountRevokedError(message, label=label, provider=provider)
    if code == "connected_account_not_found":
        return ConnectedAccountNotFoundError(message, label=label)
    if code == "connected_account_not_owned":
        return ConnectedAccountNotOwnedError(
            message, label=label, connected_account_id=connected_account_id
        )
    if code == "broker_refused":
        return BrokerRefusedError(message, reason=reason or "", label=label)
    if code == "broker_unavailable":
        return BrokerUnavailableError(message, label=label, provider=provider, reason=reason)
    if code == "broker_timeout":
        return BrokerTimeoutError(message, label=label, provider=provider, reason=reason)
    return CredentialBrokerError(
        message, code=code, retryable=error.get("retryable") is True, label=label
    )


def _no_worker(label: str) -> BrokerRefusedError:
    return BrokerRefusedError(
        f"ctx.http({label!r}) works only in a deployed worker that AGNT5 runs, in a project with "
        "project credentials on. This process has no worker credential, so nothing was sent",
        reason="worker",
        label=label,
    )


def _bad_path(label: str) -> BrokerRefusedError:
    return BrokerRefusedError(
        f"The path for {label!r} must start with \"/\" and stay inside the account, with no "
        '"." or ".." in it. Nothing was sent',
        reason="path",
        label=label,
    )


def _bad_request(label: str) -> CredentialBrokerError:
    return CredentialBrokerError(
        f"The request to {label!r} has an address or a header that HTTP doesn't allow, such as "
        "one with a line break, so nothing was sent",
        code="invalid_request",
        label=label,
    )


def _account_url(base: str, label: str) -> str:
    return f"{base}/c/{quote(label, safe='')}"


def _has_dot_segment(path: str) -> bool:
    # httpx resolves ".." itself, which would turn a path of this account into
    # one of another account before the broker sees it.
    path = path.split("?", 1)[0].split("#", 1)[0]
    return any(part in (".", "..") for part in unquote(path).replace("\\", "/").split("/"))


def _is_under(url: httpx.URL, account: httpx.URL) -> bool:
    path = url.raw_path.decode("ascii")
    return (
        (url.scheme, url.host, url.port) == (account.scheme, account.host, account.port)
        and path.startswith(account.raw_path.decode("ascii") + "/")
        and not _has_dot_segment(path)
    )


def _broker_base_url() -> Optional[str]:
    from . import _core

    return _core.credential_broker_base_url()


async def _broker_access() -> Optional[tuple[str, str]]:
    from . import _core

    return await _core.credential_broker_access()


def _run_lease(run_id: str) -> Optional[str]:
    from . import _core

    return _core.credential_broker_run_lease(run_id)


# Connections to the broker, kept open between requests. They belong to the
# event loop that opened them.
_transports: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncHTTPTransport]" = (
    weakref.WeakKeyDictionary()
)


def _shared_transport() -> httpx.AsyncBaseTransport:
    loop = asyncio.get_running_loop()
    transport = _transports.get(loop)
    if transport is None:
        transport = _transports[loop] = httpx.AsyncHTTPTransport()
    return transport
