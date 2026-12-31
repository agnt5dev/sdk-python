"""AGNT5 Client SDK for invoking components."""

import asyncio
import json
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, AsyncIterator, Dict, Iterator, List, Optional, Union

if TYPE_CHECKING:
    from .batch import BatchItemInput, BatchResult, BatchStatusResult, CancelBatchResult
    from .batch_eval import BatchEvalItem, BatchEvalResult
    from .eval import Correctness, Faithfulness, LLMJudge
from urllib.parse import quote, urljoin

import httpx

from ._agent_client import AgentProxy, AsyncAgentProxy
from ._principal import AsyncPrincipalProxy, PrincipalProxy
from .mappings import AsyncMappings, Mappings
from .responses import (
    EvalResponse,
    EventsResponse,
    RunResponse,
    StatusResponse,
    SubmitResponse,
    parse_eval_response,
    parse_events_response,
    parse_run_response,
    parse_status_response,
    parse_submit_response,
)

# Environment variables
AGNT5_API_KEY_ENV = "AGNT5_API_KEY"
AGNT5_GATEWAY_URL_ENV = "AGNT5_GATEWAY_URL"
AGNT5_TENANT_ID_ENV = "AGNT5_TENANT_ID"
AGNT5_DEPLOYMENT_ID_ENV = "AGNT5_DEPLOYMENT_ID"


def _with_idempotency_key(
    headers: Dict[str, str], idempotency_key: Optional[str]
) -> Dict[str, str]:
    if idempotency_key is not None:
        headers["Idempotency-Key"] = idempotency_key
    return headers


def _calling_run() -> tuple[Optional[str], Optional[str]]:
    """The run this call is made from, and that run's root, when it is made
    from inside a run; otherwise ``(None, None)``."""
    from ._telemetry import get_current_run_id
    from .context import get_current_context

    ctx = get_current_context()
    run_id = (ctx.run_id if ctx is not None else None) or get_current_run_id()
    if not run_id:
        return None, None
    root_run_id = (ctx.metadata.get("root_run_id") if ctx is not None else None) or run_id
    return run_id, root_run_id


def _with_run_lease(headers: Dict[str, str]) -> Dict[str, str]:
    """Send the calling run's signed lease, so a run it starts acts for the
    same user.

    The parent's run id is only a claim, which anyone with the project's key
    can make. A run that acts for nobody has no lease.
    """
    from ._connected_accounts import _run_lease

    run_id, _ = _calling_run()
    lease = _run_lease(run_id) if run_id else None
    if lease and "x-agnt5-run-lease" not in {name.lower() for name in headers}:
        headers["X-Agnt5-Run-Lease"] = lease
    return headers


def _with_calling_run(headers: Dict[str, str]) -> Dict[str, str]:
    """Name the run a call is made from, as the gateway reads it.

    A per-user agent runs one run at a time, so a run that waits on its own
    instance would wait forever; the gateway refuses that call at once when it
    can tell the caller is that instance's active run. Headers the caller set
    themselves win.
    """
    run_id, root_run_id = _calling_run()
    # Header names are case-insensitive, so a caller's "x-parent-run-id" must
    # stop us adding a second, conflicting "X-Parent-Run-ID".
    present = {name.lower() for name in headers}
    if run_id and "x-parent-run-id" not in present:
        headers["X-Parent-Run-ID"] = run_id
    if root_run_id and "x-root-run-id" not in present:
        headers["X-Root-Run-ID"] = root_run_id
    return _with_run_lease(headers)


def _with_batch_calling_run(
    headers: Dict[str, str],
    metadata: Optional[Dict[str, str]],
    items: List[Dict[str, Any]],
) -> Dict[str, str]:
    """Name the calling run as the parent of every item that names none.

    A header would win over the parents the caller named, so when an item names
    its own, the others carry the calling run in their metadata.
    """
    if (metadata or {}).get("parent_run_id"):
        return _with_run_lease(headers)
    unnamed = [item for item in items if not (item.get("metadata") or {}).get("parent_run_id")]
    if len(unnamed) == len(items):
        return _with_calling_run(headers)
    run_id, root_run_id = _calling_run()
    if run_id:
        calling = {"parent_run_id": run_id, "root_run_id": root_run_id or run_id}
        for item in unnamed:
            # A new dict, since this one is the caller's own.
            item["metadata"] = {**(item.get("metadata") or {}), **calling}
    return _with_run_lease(headers)


def _response_wait_ms(seconds: float) -> int:
    import math

    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, (int, float))
        or not math.isfinite(seconds)
        or seconds < 0
        or seconds > 86400
    ):
        raise ValueError("wait_timeout must be a finite number from 0 to 86400 seconds")
    return math.ceil(seconds * 1000)


@dataclass
class ReceivedEvent:
    """Event received from SSE stream.

    This is a simple container for events received via Server-Sent Events
    from the platform. It provides access to the event type and data payload
    without requiring the full typed event hierarchy used internally by the SDK.
    """

    event_type: str
    """Event type string (e.g., 'agent.started', 'lm.content_block.delta')."""

    data: Dict[str, Any]
    """Event data payload as a dictionary."""

    content_index: int = 0
    """Content block index for streaming events."""

    sequence: int = 0
    """Sequence number for ordering events."""

    run_id: Optional[str] = None
    """Run identifier from the gateway event envelope, when available."""


def _parse_error_response(error_data: Dict[str, Any], run_id: Optional[str] = None) -> "RunError":
    """Parse error response from platform and create RunError with structured fields.

    Args:
        error_data: Error response dict from platform (contains error, error_code, metadata, etc.)
        run_id: Optional run ID if not in error_data

    Returns:
        RunError with structured fields populated from the response
    """
    # Import here to avoid circular import
    from .client import RunError

    # Extract error message - handle both old format (string) and new format (dict)
    error = error_data.get("error", "Unknown error")
    if isinstance(error, dict):
        # New format: {"code": "...", "message": "..."}
        message = error.get("message", "Unknown error")
        error_code = error.get("code") or error_data.get("error_code")
    else:
        # Old format: error is a string
        message = error
        error_code = error_data.get("error_code")

    run_id = error_data.get("runId") or error_data.get("run_id") or run_id

    # Extract retry metadata if present
    metadata = error_data.get("metadata")
    attempts = None
    max_attempts = None

    if metadata:
        if isinstance(metadata, dict):
            attempts = metadata.get("attempts")
            max_attempts = metadata.get("max_attempts")
        elif isinstance(metadata, str):
            # Parse JSON string metadata
            try:
                parsed = json.loads(metadata)
                attempts = parsed.get("attempts")
                max_attempts = parsed.get("max_attempts")
                metadata = parsed
            except (json.JSONDecodeError, TypeError):
                metadata = {"raw": metadata}

    return RunError(
        message,
        run_id=run_id,
        error_code=error_code,
        attempts=attempts,
        max_attempts=max_attempts,
        metadata=metadata if isinstance(metadata, dict) else None,
    )


def _parse_sse_to_event(
    event_type_str: str,
    data: Dict[str, Any],
    default_sequence: int = 0,
) -> ReceivedEvent:
    """Convert SSE event type and data to ReceivedEvent.

    Args:
        event_type_str: The event type string from SSE (e.g., "agent.started")
        data: The parsed JSON data from the SSE data field

    Returns:
        ReceivedEvent with event_type string and data payload
    """
    payload = _sse_payload(data)
    return ReceivedEvent(
        event_type=event_type_str,
        data=payload,
        content_index=payload.get(
            "index",
            payload.get("content_index", payload.get("contentIndex", data.get("index", 0))),
        ),
        sequence=payload.get("sequence", data.get("sequence", default_sequence)),
        run_id=data.get("run_id")
        or data.get("runId")
        or payload.get("run_id")
        or payload.get("runId"),
    )


def _sse_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    """Return the record payload from the gateway SSE envelope.

    The gateway sends record metadata at the top level and the SDK event body
    under ``data``. Flat payloads remain supported for older gateways.
    """
    nested = data.get("data")
    is_gateway_envelope = any(key in data for key in ("event_type", "eventType", "run_id", "runId"))
    if is_gateway_envelope and isinstance(nested, dict):
        return nested
    return data


def _stream_chunk(payload: Dict[str, Any]) -> Any:
    for key in ("content", "delta", "output_data", "chunk"):
        if key in payload:
            return payload[key]
    return None


def _is_unavailable(error: httpx.HTTPStatusError) -> bool:
    """A 503: the server can't answer for now, which says nothing about the run."""
    return error.response.status_code == 503


def _unavailable_result(run_id: str, response: httpx.Response) -> RunResponse[Any]:
    """The result for a 503. A proxy can answer with a body of its own, so only
    the error is read from it: nothing in it counts as the run's status or output."""
    try:
        data = response.json()
    except ValueError:
        data = None
    if not isinstance(data, dict):
        data = {}
    error = data.get("error")
    detail = error if isinstance(error, dict) else {"message": error}
    metadata = data.get("metadata")
    return parse_run_response(
        {
            "run_id": run_id,
            "status_code": 500,
            "status": "unknown",
            "error": {
                "code": str(detail.get("code") or data.get("error_code") or "SERVICE_UNAVAILABLE"),
                "message": str(detail.get("message") or "Service unavailable"),
                "details": detail.get("details"),
            },
            "metadata": metadata if isinstance(metadata, dict) else None,
        }
    )


class Client:
    """Client for invoking AGNT5 components.

    This client provides a simple interface for calling functions, workflows,
    and other components deployed on AGNT5.

    Example:
        ```python
        from agnt5 import Client

        # Local development (no auth needed)
        client = Client("http://localhost:34181")
        result = client.run("greet", {"name": "Alice"})
        print(result)  # {"message": "Hello, Alice!"}

        # Production with API key
        client = Client(
            gateway_url="https://api.agnt5.com",
            api_key="agnt5_sk_xxxxxxxxxxxxxxxxxxxxxxxxxxxx"
        )

        # Or use AGNT5_API_KEY environment variable
        # export AGNT5_API_KEY=agnt5_sk_xxxxxxxxxxxxxxxxxxxxxxxxxxxx
        client = Client(gateway_url="https://api.agnt5.com")
        ```
    """

    def __init__(
        self,
        gateway_url: Optional[str] = None,
        timeout: float = 45.0,
        api_key: Optional[str] = None,
        tenant_id: Optional[str] = None,
        deployment_id: Optional[str] = None,
    ):
        """Initialize the AGNT5 client.

        Args:
            gateway_url: Base URL of the AGNT5 gateway. Falls back to
                         AGNT5_GATEWAY_URL env var, then https://gw.agnt5.com.
            timeout: Request timeout in seconds (default: 45.0)
            api_key: Service key for authentication. Falls back to
                     AGNT5_API_KEY env var. Keys start with "agnt5_sk_".
            tenant_id: Default sub-tenant for all invocations (sent as
                       X-TENANT-ID). Use this to segment traffic for your
                       own customers / end-users — drives per-tenant
                       metrics and ingress fairness at the gateway.
                       Opaque string; must match [A-Za-z0-9_-]{1,64}.
                       Falls back to AGNT5_TENANT_ID env var. Per-call
                       override available via `tenant=` on run/submit.
            deployment_id: Deployment ID for routing. Falls back to
                           AGNT5_DEPLOYMENT_ID env var.
        """
        self.gateway_url = (
            gateway_url or os.environ.get(AGNT5_GATEWAY_URL_ENV) or "https://gw.agnt5.com"
        ).rstrip("/")
        self.timeout = timeout

        # Use provided values or fallback to environment variables
        self.api_key = api_key or os.environ.get(AGNT5_API_KEY_ENV)
        self.tenant_id = tenant_id or os.environ.get(AGNT5_TENANT_ID_ENV)
        ambient_deployment_id = os.environ.get(AGNT5_DEPLOYMENT_ID_ENV)
        self.deployment_id = deployment_id or ambient_deployment_id
        self._deployment_id_is_ambient = deployment_id is None and bool(ambient_deployment_id)

        # Validate if the key starts with "agnt5_sk_"
        if self.api_key and not self.api_key.startswith("agnt5_sk_"):
            raise ValueError("Invalid API key format. Keys must start with 'agnt5_sk_'")

        self._client = httpx.Client(timeout=timeout)

    def _build_headers(
        self,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        tenant_override: Optional[str] = None,
        deployment_id: Optional[str] = None,
        include_ambient_deployment_id: bool = True,
    ) -> Dict[str, str]:
        """Build request headers with authentication and optional session/user context.

        Args:
            session_id: Session identifier for multi-turn conversations
            user_id: User identifier for user-scoped memory
            tenant_override: Per-call sub-tenant override. Wins over the
                             client-level `tenant_id` when set.
            deployment_id: Per-call deployment ID override.
            include_ambient_deployment_id: Include AGNT5_DEPLOYMENT_ID-derived
                deployment context when no explicit deployment is provided.

        Returns:
            Dictionary of HTTP headers
        """
        effective_tenant = tenant_override if tenant_override is not None else self.tenant_id
        effective_deployment_id = deployment_id
        if effective_deployment_id is None:
            if include_ambient_deployment_id or not self._deployment_id_is_ambient:
                effective_deployment_id = self.deployment_id

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-KEY"] = self.api_key
        if effective_tenant:
            headers["X-TENANT-ID"] = effective_tenant
        if effective_deployment_id:
            headers["X-DEPLOYMENT-ID"] = effective_deployment_id
        if session_id:
            headers["X-Session-ID"] = session_id
        if user_id:
            headers["X-User-ID"] = user_id

        return headers

    def run(
        self,
        component: str,
        input_data: Optional[Dict[str, Any]] = None,
        component_type: str = "function",
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        tenant: Optional[str] = None,
        timeout: Optional[float] = None,
        headers: Optional[Dict[str, str]] = None,
        deployment_id: Optional[str] = None,
        *,
        idempotency_key: Optional[str] = None,
        wait_timeout: float = 300.0,
    ) -> RunResponse[Any]:
        """Execute a component synchronously and wait for the result.

        This is a blocking call that waits for the component to complete execution.
        Returns a typed RunResponse with full metadata (trace_id, duration, timestamps).

        Args:
            component: Name of the component to execute
            input_data: Input data for the component (will be sent as JSON body)
            component_type: Type of component - "function", "workflow", "agent", "tool" (default: "function")
            session_id: Session identifier for multi-turn conversations (optional)
            user_id: User identifier for user-scoped memory (optional)
            tenant: Sub-tenant override for this call (X-TENANT-ID). Opaque
                customer string. Wins over client-level tenant_id when set.
                See Client.__init__ docstring for semantics.
            deployment_id: Explicit deployment ID for this call. Ambient
                AGNT5_DEPLOYMENT_ID is not used for component execution.
            timeout: Optional HTTP timeout in seconds. Defaults to at least wait_timeout + 10.
            wait_timeout: Gateway response wait in seconds (default: 300; maximum: 86400).
            headers: Additional HTTP headers to include in the request (optional, e.g., {"Idempotency-Key": "key"})
            idempotency_key: Stable caller key for safely retrying this invocation.

        Returns:
            RunResponse containing the output and metadata

        Raises:
            httpx.HTTPError: If the HTTP request fails

        Example:
            ```python
            # Simple function call
            response = client.run("greet", {"name": "Alice"})
            print(response.output)      # "Hello, Alice!"
            print(response.elapsed)     # timedelta(milliseconds=16)
            print(response.trace_id)    # "8ac58da6..."

            # Check for errors
            if response.is_error:
                print(f"Error: {response.error}")
                response.raise_for_status()  # Raises RunError

            # Workflow execution
            response = client.run("order_fulfillment", {"order_id": "123"}, component_type="workflow")

            # Multi-turn conversation with session
            response = client.run("chat", {"message": "Hello"}, session_id="session-123")
            ```
        """
        wait_ms = _response_wait_ms(wait_timeout)
        timeout = max(self.timeout, wait_timeout + 10.0) if timeout is None else timeout
        if input_data is None:
            input_data = {}

        # Build URL with component type (plural form)
        url = urljoin(self.gateway_url + "/", f"v1/{component_type}s/{component}/run")

        # Build headers and merge with custom headers
        request_headers = self._build_headers(
            session_id=session_id,
            user_id=user_id,
            tenant_override=tenant,
            deployment_id=deployment_id,
            include_ambient_deployment_id=False,
        )
        if headers:
            request_headers.update(headers)
        _with_idempotency_key(request_headers, idempotency_key)
        _with_calling_run(request_headers)

        # Make request with auth and session headers
        request_headers["X-AGNT5-Wait-Timeout-Ms"] = str(wait_ms)
        response = self._client.post(
            url,
            json=input_data,
            headers=request_headers,
            timeout=timeout,
        )

        # Handle HTTP errors that don't return JSON
        if response.status_code == 404:
            try:
                error_data = response.json()
                return parse_run_response(
                    {
                        "run_id": error_data.get("runId", ""),
                        "status_code": 500,
                        "status": "failed",
                        "error": {
                            "code": "NOT_FOUND",
                            "message": error_data.get("error", "Component not found"),
                        },
                    }
                )
            except ValueError:
                return parse_run_response(
                    {
                        "run_id": "",
                        "status_code": 500,
                        "status": "failed",
                        "error": {
                            "code": "NOT_FOUND",
                            "message": f"Component '{component}' not found",
                        },
                    }
                )

        if response.status_code == 503:
            try:
                error_data = response.json()
                return parse_run_response(
                    {
                        "run_id": error_data.get("runId", ""),
                        "status_code": 500,
                        "status": "failed",
                        "error": {
                            "code": "SERVICE_UNAVAILABLE",
                            "message": error_data.get("error", "Service unavailable"),
                        },
                    }
                )
            except ValueError:
                return parse_run_response(
                    {
                        "run_id": "",
                        "status_code": 500,
                        "status": "failed",
                        "error": {"code": "SERVICE_UNAVAILABLE", "message": "Service unavailable"},
                    }
                )

        if response.status_code == 504:
            try:
                error_data = response.json()
                return parse_run_response(
                    {
                        "run_id": error_data.get("runId", ""),
                        "status_code": 500,
                        "status": "timeout",
                        "error": {"code": "TIMEOUT", "message": "Execution timeout"},
                    }
                )
            except ValueError:
                return parse_run_response(
                    {
                        "run_id": "",
                        "status_code": 500,
                        "status": "timeout",
                        "error": {"code": "TIMEOUT", "message": "Execution timeout"},
                    }
                )

        # For other non-2xx status codes, try to parse JSON or raise
        if response.status_code >= 400:
            try:
                data = response.json()
                return parse_run_response(data)
            except ValueError:
                response.raise_for_status()

        return parse_run_response(response.json())

    def submit(
        self,
        component: str,
        input_data: Optional[Dict[str, Any]] = None,
        component_type: str = "function",
        metadata: Optional[Dict[str, str]] = None,
        tenant: Optional[str] = None,
        deployment_id: Optional[str] = None,
        *,
        idempotency_key: Optional[str] = None,
    ) -> SubmitResponse:
        """Submit a component for async execution and return immediately.

        This is a non-blocking call that returns a SubmitResponse with the run ID.
        Use get_status() to check progress and get_result() to retrieve the output.

        In managed edition, submitted jobs are written to a durable queue and
        survive worker disconnects and platform restarts.

        Args:
            component: Name of the component to execute
            input_data: Input data for the component (will be sent as JSON body)
            component_type: Type of component - "function", "workflow", "agent", "tool" (default: "function")
            metadata: Optional metadata key-value pairs passed through to the execution.
                In managed edition, metadata is stored on the job queue entry and
                forwarded to the worker handling the job.
            tenant: Sub-tenant override for this call (X-TENANT-ID). See
                Client.__init__ docstring.
            deployment_id: Explicit deployment ID for this call. Ambient
                AGNT5_DEPLOYMENT_ID is not used for component execution.
            idempotency_key: Stable caller key for safely retrying this invocation.

        Returns:
            SubmitResponse containing run_id and metadata

        Raises:
            httpx.HTTPError: If the HTTP request fails

        Example:
            ```python
            # Submit async function
            response = client.submit("process_video", {"url": "https://..."})
            print(f"Submitted: {response.run_id}")
            print(f"Status URL: {response.status_url}")

            # Submit with metadata for job queue tracking
            response = client.submit(
                "process_video",
                {"url": "https://..."},
                metadata={"priority_group": "high", "source": "api"},
            )

            # Check status later
            status = client.get_status(response.run_id)
            if status.status == RunStatus.COMPLETED:
                result = client.get_result(response.run_id)
            ```
        """
        if input_data is None:
            input_data = {}

        # Build URL with component type (plural form)
        url = urljoin(self.gateway_url + "/", f"v1/{component_type}s/{component}/submit")

        # Build request body - wrap input_data with metadata if provided
        if metadata:
            request_body: Any = {"input": input_data, "metadata": metadata}
        else:
            request_body = input_data

        # Make request with auth headers
        request_headers = _with_calling_run(
            _with_idempotency_key(
                self._build_headers(
                    tenant_override=tenant,
                    deployment_id=deployment_id,
                    include_ambient_deployment_id=False,
                ),
                idempotency_key,
            )
        )
        response = self._client.post(
            url,
            json=request_body,
            headers=request_headers,
        )

        # Handle errors
        response.raise_for_status()

        # Parse response
        data = response.json()
        return parse_submit_response(data)

    def get_status(self, run_id: str) -> StatusResponse:
        """Get the current status of a run.

        Args:
            run_id: The run ID returned from submit()

        Returns:
            StatusResponse containing status information

        Raises:
            httpx.HTTPError: If the HTTP request fails

        Example:
            ```python
            status = client.get_status(run_id)
            print(f"Status: {status.status}")

            if status.is_complete:
                result = client.get_result(run_id)
            elif status.is_running:
                print(f"Started at: {status.started_at}")
            ```
        """
        url = urljoin(self.gateway_url + "/", f"v1/status/{run_id}")

        response = self._client.get(url, headers=self._build_headers())
        response.raise_for_status()

        return parse_status_response(response.json())

    def get_result(self, run_id: str) -> RunResponse[Any]:
        """Get the result of a completed run.

        Every HTTP 503, as in a brief server outage, returns the status
        ``RunStatus.UNKNOWN``, whatever its body holds. ``is_error`` is true for
        it too, but it doesn't mean the run failed: call again, or use
        ``wait_for_result``, which keeps trying until its timeout.

        Args:
            run_id: The run ID returned from submit()

        Returns:
            RunResponse containing the output (check is_error for failures,
            and status for ``RunStatus.UNKNOWN`` first)

        Raises:
            httpx.HTTPError: If the HTTP request fails, or the server answers
                with an error other than 404 or 503 that isn't JSON

        Example:
            ```python
            result = client.get_result(run_id)
            if result.is_success:
                print(result.output)
            elif result.status == RunStatus.UNKNOWN:
                print(f"No result yet: {result.error}")
            elif result.is_error:
                print(f"Run failed: {result.error}")
                result.raise_for_status()  # Raises RunError
            ```
        """
        return self._read_result(run_id, self._fetch_result(run_id))

    def _fetch_result(self, run_id: str) -> httpx.Response:
        url = urljoin(self.gateway_url + "/", f"v1/result/{run_id}")
        return self._client.get(url, headers=self._build_headers())

    def _finished_result(self, run_id: str) -> RunResponse[Any]:
        """``get_result`` for a wait: raises on a 503, which says nothing about
        the run, so that the wait goes on."""
        response = self._fetch_result(run_id)
        if response.status_code == 503:
            response.raise_for_status()
        return self._read_result(run_id, response)

    @staticmethod
    def _read_result(run_id: str, response: httpx.Response) -> RunResponse[Any]:
        if response.status_code == 503:
            return _unavailable_result(run_id, response)

        # Handle 404 - run not complete or not found
        if response.status_code == 404:
            try:
                error_data = response.json()
                error_msg = error_data.get("error", "Run not found or not complete")
                current_status = error_data.get("status", "unknown")
                return parse_run_response(
                    {
                        "run_id": run_id,
                        "status_code": 500,
                        "status": current_status,
                        "error": {"code": "NOT_READY", "message": error_msg},
                    }
                )
            except ValueError:
                return parse_run_response(
                    {
                        "run_id": run_id,
                        "status_code": 500,
                        "status": "unknown",
                        "error": {"code": "NOT_FOUND", "message": "Run not found"},
                    }
                )

        # Handle other errors
        if response.status_code >= 400:
            try:
                data = response.json()
                return parse_run_response(data)
            except ValueError:
                response.raise_for_status()

        return parse_run_response(response.json())

    def get_output(self, run_id: str) -> Any:
        """Fetch a completed run's output, including payloads stored out of band."""
        url = urljoin(self.gateway_url + "/", f"v1/runs/{quote(run_id, safe='')}/output")
        response = self._client.get(url, headers=self._build_headers())
        response.raise_for_status()
        return response.json().get("output")

    def resolve_output(self, result: RunResponse[Any]) -> Any:
        """Return a successful result's output, fetching its output_ref when present."""
        result.raise_for_status()
        if not result.is_success:
            return None
        if result.has_output_ref:
            if not result.run_id:
                raise RunError("Run output reference cannot be resolved without a run ID")
            return self.get_output(result.run_id)
        return result.output

    def wait_for_output(
        self, run_id: str, timeout: float = 300.0, poll_interval: float = 1.0
    ) -> Any:
        """Wait for completion and resolve the final output.

        Keeps trying when the server answers 503, as it does while it restarts.
        """
        import time

        start_time = time.time()
        result = self.wait_for_result(run_id, timeout, poll_interval)
        while True:
            try:
                return self.resolve_output(result)
            except httpx.HTTPStatusError as error:
                # Another try would start after the timeout.
                late = time.time() - start_time + poll_interval >= timeout
                if late or not _is_unavailable(error):
                    raise
            time.sleep(poll_interval)

    def wait_for_result(
        self,
        run_id: str,
        timeout: float = 300.0,
        poll_interval: float = 1.0,
    ) -> RunResponse[Any]:
        """Wait for a run to complete and return the result.

        This polls the status endpoint until the run completes or times out.
        It keeps polling when the server answers 503, as it does while it
        restarts.

        Args:
            run_id: The run ID returned from submit()
            timeout: Maximum time to wait in seconds (default: 300)
            poll_interval: How often to check status in seconds (default: 1.0)

        Returns:
            RunResponse containing the output

        Raises:
            httpx.HTTPError: If the HTTP request fails

        Example:
            ```python
            # Submit and wait for result
            response = client.submit("long_task", {"data": "..."})
            result = client.wait_for_result(response.run_id, timeout=600)

            if result.is_success:
                print(result.output)
            else:
                print(f"Failed: {result.error}")
                result.raise_for_status()
            ```
        """
        import time

        start_time = time.time()
        unavailable = False

        while True:
            # Check timeout
            elapsed = time.time() - start_time
            if elapsed >= timeout:
                return parse_run_response(
                    {
                        "run_id": run_id,
                        "status_code": 500,
                        "status": "timeout",
                        "error": {
                            "code": "TIMEOUT",
                            "message": f"Timeout waiting for run to complete after {timeout}s"
                            + ("; the server last answered 503" if unavailable else ""),
                        },
                    }
                )

            try:
                if self.get_status(run_id).is_complete:
                    return self._finished_result(run_id)
                unavailable = False
            except httpx.HTTPStatusError as error:
                if not _is_unavailable(error):
                    raise
                unavailable = True

            # Wait before next poll
            time.sleep(poll_interval)

    def get_events(self, run_id: str) -> EventsResponse:
        """Get all journal events for a run.

        Retrieves the full event stream for a run, including all streaming
        deltas, tool calls, state changes, and lifecycle events.

        Args:
            run_id: The run ID returned from submit() or run()

        Returns:
            EventsResponse containing the list of Event objects

        Raises:
            httpx.HTTPError: If the HTTP request fails

        Example:
            ```python
            # Get events for a completed run
            events = client.get_events(run_id)
            for event in events:
                print(f"{event.event_type}: {event.output_data}")

            # Filter for specific event types
            deltas = [e for e in events if "delta" in e.event_type]
            ```
        """
        url = urljoin(self.gateway_url + "/", f"v1/runs/{run_id}/events")

        response = self._client.get(url, headers=self._build_headers())
        response.raise_for_status()

        return parse_events_response(response.json())

    def eval(
        self,
        component: str,
        input_data: Optional[Dict[str, Any]] = None,
        expected: Optional[Any] = None,
        scorers: Optional[
            List[Union[str, "LLMJudge", "Correctness", "Faithfulness", Dict[str, Any]]]
        ] = None,
        component_type: str = "function",
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        timeout: Optional[float] = None,
        deployment_id: Optional[str] = None,
    ) -> EvalResponse[Any]:
        """Evaluate a component's output using specified scorers.

        This method executes a component and runs one or more scorers against
        its output. Scorers can be built-in (exact_match, contains, etc.),
        custom scorers registered with the @scorer decorator, or LLMJudge
        instances for LLM-based evaluation.

        Args:
            component: Name of the component to evaluate
            input_data: Input data for the component (will be sent as JSON body)
            expected: Expected output for comparison scorers (optional)
            scorers: List of scorer names or LLMJudge instances (default: ["exact_match"] if expected provided)
            component_type: Type of component - "function", "workflow", "agent", "tool" (default: "function")
            session_id: Session identifier for multi-turn conversations (optional)
            user_id: User identifier for user-scoped memory (optional)
            deployment_id: Explicit deployment ID for this call. Ambient
                AGNT5_DEPLOYMENT_ID is not used for component execution.
            timeout: Request timeout in seconds (optional, defaults to client timeout)

        Returns:
            EvalResponse containing output, scorer results, and overall pass/fail

        Raises:
            httpx.HTTPError: If the HTTP request fails

        Example:
            ```python
            from agnt5.eval import LLMJudge

            # Simple evaluation with expected output
            result = client.eval(
                component="greet",
                input_data={"name": "Alice"},
                expected="Hello, Alice!",
                scorers=["exact_match"]
            )
            print(f"Passed: {result.passed}")
            print(f"Score: {result.scores[0].score}")

            # Evaluate with LLM judge
            result = client.eval(
                component="summarize",
                component_type="agent",
                input_data={"text": "Long article..."},
                scorers=[
                    "json_valid",
                    LLMJudge(criteria="Is the summary concise and accurate?")
                ]
            )
            for score in result.scores:
                print(f"{score.scorer}: {score.score} - {score.explanation}")

            # Check overall result
            if result.passed:
                print("All scorers passed!")
            else:
                result.raise_for_status()  # Raises if component failed
            ```
        """
        if input_data is None:
            input_data = {}

        # Default to exact_match if expected is provided but no scorers specified
        if scorers is None:
            scorers = ["exact_match"] if expected is not None else []

        # Normalize scorers to spec format
        scorer_specs = []
        for s in scorers:
            if isinstance(s, str):
                scorer_specs.append({"name": s})
            elif hasattr(s, "to_scorer_spec"):
                # LLMJudge or other scorer objects with to_scorer_spec method
                scorer_specs.append(s.to_scorer_spec())
            else:
                # Assume it's already a dict spec
                scorer_specs.append(s)

        # Build request payload
        payload = {
            "component": component,
            "component_type": component_type,
            "input": input_data,
            "scorers": scorer_specs,
        }
        if expected is not None:
            payload["expected"] = expected

        # Build URL for eval endpoint
        url = urljoin(self.gateway_url + "/", "v1/eval")

        # Build headers and make request
        request_headers = self._build_headers(
            session_id=session_id,
            user_id=user_id,
            deployment_id=deployment_id,
            include_ambient_deployment_id=False,
        )

        response = self._client.post(
            url,
            json=payload,
            headers=request_headers,
            timeout=timeout,
        )

        # Handle HTTP errors
        if response.status_code == 404:
            try:
                error_data = response.json()
                return parse_eval_response(
                    {
                        "run_id": error_data.get("runId", ""),
                        "output": None,
                        "scores": [],
                        "passed": False,
                        "error": {
                            "code": "NOT_FOUND",
                            "message": error_data.get("error", "Component not found"),
                        },
                    }
                )
            except ValueError:
                return parse_eval_response(
                    {
                        "run_id": "",
                        "output": None,
                        "scores": [],
                        "passed": False,
                        "error": {
                            "code": "NOT_FOUND",
                            "message": f"Component '{component}' not found",
                        },
                    }
                )

        if response.status_code >= 400:
            try:
                data = response.json()
                return parse_eval_response(data)
            except ValueError:
                response.raise_for_status()

        # Parse successful response
        return parse_eval_response(response.json())

    def stream(
        self,
        component: str,
        input_data: Optional[Dict[str, Any]] = None,
        component_type: str = "function",
        tenant: Optional[str] = None,
        deployment_id: Optional[str] = None,
        *,
        idempotency_key: Optional[str] = None,
        wait_timeout: float = 300.0,
        timeout: Optional[float] = None,
    ):
        """Stream responses from a component using Server-Sent Events (SSE).

        This method yields chunks as they arrive from the component.
        Perfect for LLM token streaming and incremental responses.

        Args:
            component: Name of the component to execute
            input_data: Input data for the component (will be sent as JSON body)
            component_type: Type of component - "function", "workflow", "agent", "tool" (default: "function")
            tenant: Sub-tenant override for this call (optional)
            deployment_id: Explicit deployment ID for this call. Ambient
                AGNT5_DEPLOYMENT_ID is not used for component execution.
            idempotency_key: Stable caller key for safely retrying this invocation.

        Yields:
            String chunks as they arrive from the component

        Raises:
            RunError: If the component execution fails
            httpx.HTTPError: If the HTTP request fails

        Example:
            ```python
            # Stream LLM tokens
            for chunk in client.stream("generate_text", {"prompt": "Write a story"}):
                print(chunk, end="", flush=True)
            ```
        """
        wait_ms = _response_wait_ms(wait_timeout)
        timeout = max(self.timeout, wait_timeout + 10.0) if timeout is None else timeout
        if input_data is None:
            input_data = {}

        # Build URL with component type (plural form)
        url = urljoin(self.gateway_url + "/", f"v1/{component_type}s/{component}/stream")

        # Use streaming request with auth headers
        request_headers = _with_calling_run(
            _with_idempotency_key(
                self._build_headers(
                    tenant_override=tenant,
                    deployment_id=deployment_id,
                    include_ambient_deployment_id=False,
                ),
                idempotency_key,
            )
        )
        request_headers["X-AGNT5-Wait-Timeout-Ms"] = str(wait_ms)
        with self._client.stream(
            "POST",
            url,
            json=input_data,
            headers=request_headers,
            timeout=timeout,
        ) as response:
            # Check for errors
            if response.status_code == 202:
                data = json.loads(response.read())
                raise RunError("Response wait ended; run continues", run_id=data.get("run_id"))
            if response.status_code != 200:
                # For streaming responses, we can't read the full text
                # Just raise an HTTP error
                raise RunError(
                    f"HTTP {response.status_code}: Streaming request failed",
                    run_id=None,
                )

            # Parse SSE stream
            current_event = None
            for line in response.iter_lines():
                line = line.strip()

                # Skip empty lines and comments
                if not line or line.startswith(":"):
                    continue

                # Parse event type: "event: output.delta"
                if line.startswith("event: "):
                    current_event = line[7:]  # Remove "event: " prefix
                    continue

                # Parse SSE format: "data: {...}"
                if line.startswith("data: "):
                    data_str = line[6:]  # Remove "data: " prefix

                    try:
                        data = json.loads(data_str)

                        # Check for completion
                        if data.get("done") or current_event == "done":
                            return

                        if current_event == "stream.wait_expired":
                            raise RunError(
                                "Response wait ended; run continues", run_id=data.get("run_id")
                            )

                        payload = _sse_payload(data)

                        # Check for error
                        if current_event in {"error", "run.failed"} or "error" in data:
                            error_data = payload if payload else data
                            if "error" not in error_data and error_data.get("error_message"):
                                error_data = dict(error_data)
                                error_data["error"] = error_data["error_message"]
                            # Use helper to properly parse error structure
                            raise _parse_error_response(
                                error_data,
                                run_id=data.get("runId") or data.get("run_id"),
                            )

                        # Yield chunk from output.delta events
                        if current_event == "output.delta":
                            output = _stream_chunk(payload)
                            if isinstance(output, str):
                                yield output
                            elif output is not None:
                                yield json.dumps(output)
                        # Also support legacy "chunk" format
                        elif "chunk" in payload:
                            yield payload["chunk"]

                    except json.JSONDecodeError:
                        # Skip malformed JSON
                        continue

    def stream_events(
        self,
        component: str,
        input_data: Optional[Dict[str, Any]] = None,
        component_type: str = "function",
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        tenant: Optional[str] = None,
        timeout: Optional[float] = None,
        deployment_id: Optional[str] = None,
        *,
        idempotency_key: Optional[str] = None,
        wait_timeout: float = 300.0,
    ) -> Iterator[ReceivedEvent]:
        """Stream events from a component execution.

        This method yields ReceivedEvent objects as they arrive from the component,
        providing access to the event taxonomy including agent lifecycle,
        LM streaming, tool calls, and workflow events.

        Args:
            component: Name of the component to execute
            input_data: Input data for the component (will be sent as JSON body)
            component_type: Type of component - "function", "workflow", "agent", "tool"
            session_id: Session identifier for multi-turn conversations (optional)
            user_id: User identifier for user-scoped memory (optional)
            tenant: Sub-tenant override for this call (optional)
            deployment_id: Explicit deployment ID for this call. Ambient
                AGNT5_DEPLOYMENT_ID is not used for component execution.
            timeout: Optional HTTP timeout in seconds. Defaults to at least wait_timeout + 10.
            wait_timeout: Gateway response wait in seconds (default: 300). Zero returns immediately.
            idempotency_key: Stable caller key for safely retrying this invocation.

        Yields:
            ReceivedEvent objects as they arrive from the stream

        Raises:
            RunError: If the component execution fails
            httpx.HTTPError: If the HTTP request fails

        Example:
            ```python
            from agnt5 import Client

            client = Client()

            # Stream agent events
            for event in client.stream_events("my_agent", {"message": "Hi"}, "agent"):
                if event.event_type == "agent.started":
                    print(f"Agent started: {event.data['agent_name']}")
                elif event.event_type == "lm.content_block.delta":
                    print(event.data['content'], end='', flush=True)
                elif event.event_type == "agent.completed":
                    print(f"\\nDone: {event.data['output']}")
            ```
        """
        wait_ms = _response_wait_ms(wait_timeout)
        timeout = max(self.timeout, wait_timeout + 10.0) if timeout is None else timeout
        if timeout <= 0:
            raise ValueError("timeout must be a positive number")

        if input_data is None:
            input_data = {}

        # Build URL with component type (using streaming endpoint, plural form)
        url = urljoin(self.gateway_url + "/", f"v1/{component_type}s/{component}/stream")

        # Use streaming request with auth and session headers
        request_headers = _with_calling_run(
            _with_idempotency_key(
                self._build_headers(
                    session_id=session_id,
                    user_id=user_id,
                    tenant_override=tenant,
                    deployment_id=deployment_id,
                    include_ambient_deployment_id=False,
                ),
                idempotency_key,
            )
        )
        request_headers["X-AGNT5-Wait-Timeout-Ms"] = str(wait_ms)
        with self._client.stream(
            "POST",
            url,
            json=input_data,
            headers=request_headers,
            timeout=timeout,
        ) as response:
            # Check for errors
            if response.status_code == 202:
                data = json.loads(response.read())
                yield ReceivedEvent(
                    event_type="stream.detached", data=data, run_id=data.get("run_id")
                )
                return
            if response.status_code != 200:
                # Try to get error details from response body
                try:
                    error_body = response.read().decode("utf-8")
                    error_data = json.loads(error_body)
                    error_msg = error_data.get("error", f"HTTP {response.status_code}")
                    run_id = error_data.get("runId")
                except (json.JSONDecodeError, UnicodeDecodeError):
                    error_msg = f"HTTP {response.status_code}: Streaming request failed"
                    run_id = None
                raise RunError(error_msg, run_id=run_id)

            # Parse SSE stream
            current_event_type: Optional[str] = None
            sequence = 0
            for line in response.iter_lines():
                line = line.strip()

                # Skip empty lines and comments (keep-alive)
                if not line or line.startswith(":"):
                    continue

                # Parse event type: "event: agent.started"
                if line.startswith("event: "):
                    current_event_type = line[7:]  # Remove "event: " prefix
                    continue

                # Parse SSE data: "data: {...}"
                if line.startswith("data: "):
                    data_str = line[6:]  # Remove "data: " prefix

                    try:
                        data = json.loads(data_str)

                        # Check for completion signal
                        if data.get("done") or current_event_type == "done":
                            return

                        # Check for error event
                        if current_event_type == "error" or "error" in data:
                            # Use helper to properly parse error structure
                            raise _parse_error_response(
                                data, run_id=data.get("runId") or data.get("run_id")
                            )

                        # Yield typed Event object
                        if current_event_type:
                            sequence += 1
                            yield _parse_sse_to_event(current_event_type, data, sequence)

                    except json.JSONDecodeError:
                        # Skip malformed JSON
                        continue

    def entity(self, entity_type: str, key: str) -> "EntityProxy":
        """Get a proxy for calling methods on a durable entity.

        This provides a fluent API for entity method invocations with key-based routing.

        Args:
            entity_type: The entity class name (e.g., "Counter", "ShoppingCart")
            key: The entity instance key (e.g., "user-123", "cart-alice")

        Returns:
            EntityProxy that allows method calls on the entity

        Example:
            ```python
            # Call entity method
            result = client.entity("Counter", "user-123").increment(amount=5)
            print(result)  # 5

            # Shopping cart
            result = client.entity("ShoppingCart", "user-alice").add_item(
                item_id="item-123",
                quantity=2,
                price=29.99
            )
            ```
        """
        return EntityProxy(self, entity_type, key)

    def workflow(self, workflow_name: str) -> "WorkflowProxy":
        """Get a proxy for invoking a workflow with fluent API.

        This provides a convenient API for workflow invocations, including
        a chat() method for multi-turn conversation workflows.

        Args:
            workflow_name: Name of the workflow to invoke

        Returns:
            WorkflowProxy that provides workflow-specific methods

        Example:
            ```python
            # Standard workflow execution
            result = client.workflow("order_process").run(order_id="123")

            # Chat workflow with session
            response = client.workflow("support_bot").chat(
                message="My order hasn't arrived",
                session_id="user-123",
            )

            # Continue conversation
            response = client.workflow("support_bot").chat(
                message="Can you track it?",
                session_id="user-123",
            )
            ```
        """
        return WorkflowProxy(self, workflow_name)

    def agent(self, name: str) -> AgentProxy:
        """A keyed agent, to reach its instances (preview). Sends nothing.

        ``.instance(key)`` names one of its instances, such as the instance
        for the repository ``"acme/api"``, and ``.user(user_id)`` a ``user``
        agent's instance for one user. ``send(content)`` on either adds an
        event to that instance and returns an ``AcceptedEvent`` once the
        gateway accepts it.
        """
        return AgentProxy(self, name)

    def principal(self, user_id: str) -> PrincipalProxy:
        """One of your users, by your own id for them (preview). Sends nothing.

        ``connect_link(provider)`` makes a link where that person connects
        their account at a provider, and ``accounts.list()`` lists the ones
        they connected. Both need an API key with the ``accounts`` scope.

        Raises:
            ValueError: The user id is empty after trimming.
        """
        return PrincipalProxy(self, user_id)

    def session(self, session_type: str, key: str) -> "SessionProxy":
        """Get a proxy for a session entity (OpenAI/ADK-style API).

        This is a convenience wrapper around entity() specifically for SessionEntity subclasses,
        providing a familiar API for developers coming from OpenAI Agents SDK or Google ADK.

        Args:
            session_type: The session entity class name (e.g., "Conversation", "ChatSession")
            key: The session instance key (typically user ID or session ID)

        Returns:
            SessionProxy that provides session-specific methods

        Example:
            ```python
            # Create a conversation session
            session = client.session("Conversation", "user-alice")

            # Chat with the session
            response = session.chat("Hello! How are you?")
            print(response)

            # Get conversation history
            history = session.get_history()
            for msg in history:
                print(f"{msg['role']}: {msg['content']}")
            ```
        """
        return SessionProxy(self, session_type, key)

    def batch(
        self,
        component: str,
        items: List[Union[Dict[str, Any], "BatchItemInput"]],
        component_type: str = "function",
        max_concurrency: int = 10,
        continue_on_failure: bool = True,
        batch_timeout_ms: Optional[int] = None,
        item_timeout_ms: Optional[int] = None,
        metadata: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
        deployment_id: Optional[str] = None,
        *,
        idempotency_key: Optional[str] = None,
    ) -> "BatchResult":
        """Execute a component in batch with multiple inputs.

        Sends all items to the platform for parallel execution with controlled
        concurrency. Results are returned in the same order as the input items.

        In managed edition, batch items are written to a durable job queue backed
        by PostgreSQL. Workers pull jobs at their own pace with automatic retry
        on failure.

        Args:
            component: Name of the component to execute
            items: List of inputs for the batch. Each item can be either:
                - A plain dict (used as the input payload), or
                - A ``BatchItemInput`` with per-item metadata and timeout overrides.
            component_type: Type of component - "function" or "workflow" (default: "function")
            max_concurrency: Maximum items to execute in parallel (default: 10)
            continue_on_failure: Continue processing if an item fails (default: True)
            batch_timeout_ms: Overall batch timeout in milliseconds (default: 1 hour)
            item_timeout_ms: Default timeout per item in milliseconds (default: 30 seconds)
            metadata: Optional batch-level metadata key-value pairs. Merged with
                per-item metadata (item metadata takes precedence on key conflicts).
                In managed edition this is stored on each job queue entry.
            deployment_id: Explicit deployment ID for this call. Ambient
                AGNT5_DEPLOYMENT_ID is not used for component execution.
            timeout: HTTP request timeout in seconds (optional)
            idempotency_key: Stable caller key for safely retrying this batch.

        Returns:
            BatchResult containing all item results and statistics

        Raises:
            httpx.HTTPError: If the HTTP request fails
            ValueError: If component_type is not "function" or "workflow"

        Example:
            ```python
            # Simple batch with plain dicts
            result = client.batch(
                "process_item",
                items=[{"id": 1}, {"id": 2}, {"id": 3}],
                max_concurrency=5,
            )

            # Batch with per-item metadata and timeouts
            from agnt5 import BatchItemInput
            result = client.batch(
                "process_item",
                items=[
                    BatchItemInput(input={"id": 1}, metadata={"source": "api"}),
                    BatchItemInput(input={"id": 2}, timeout_ms=60000),
                ],
                metadata={"batch_group": "nightly"},
            )

            # Check overall status
            if result.is_success:
                print(f"All {result.stats.total_items} items completed")

            # Get only successful outputs
            successful = result.successful_outputs()
            ```
        """
        from .batch import BatchConfig, BatchItemInput, BatchResult

        if component_type not in ("function", "workflow"):
            raise ValueError(f"Batch only supports 'function' or 'workflow', got: {component_type}")

        # Build URL
        url = urljoin(self.gateway_url + "/", f"v1/{component_type}s/{component}/batch")

        # Build request body
        config = BatchConfig(
            max_concurrency=max_concurrency,
            continue_on_failure=continue_on_failure,
            batch_timeout_ms=batch_timeout_ms or 3600000,
            default_item_timeout_ms=item_timeout_ms or 30000,
        )

        # Normalize items: accept plain dicts or BatchItemInput objects
        batch_items = []
        for i, item in enumerate(items):
            if isinstance(item, BatchItemInput):
                if item.index is None:
                    item.index = i
                batch_items.append(item.to_dict())
            else:
                batch_items.append(BatchItemInput(input=item, index=i).to_dict())

        request_body: Dict[str, Any] = {
            "items": batch_items,
            "config": config.to_dict(),
        }
        if metadata:
            request_body["metadata"] = metadata

        headers = _with_idempotency_key(
            self._build_headers(
                deployment_id=deployment_id,
                include_ambient_deployment_id=False,
            ),
            idempotency_key,
        )
        _with_batch_calling_run(headers, metadata, batch_items)
        response = self._client.post(url, json=request_body, headers=headers, timeout=timeout)
        response.raise_for_status()

        return BatchResult.from_dict(response.json())

    def batch_eval(
        self,
        component: str,
        items: List[Union[Dict[str, Any], "BatchEvalItem"]],
        scorers: Optional[
            List[Union[str, "LLMJudge", "Correctness", "Faithfulness", Dict[str, Any]]]
        ] = None,
        expected: Optional[List[Any]] = None,
        component_type: str = "function",
        max_concurrency: int = 10,
        timeout: Optional[float] = None,
        deployment_id: Optional[str] = None,
    ) -> "BatchEvalResult":
        """Evaluate a component in batch with multiple inputs and scoring.

        This method runs client.eval() in parallel for each input item with
        controlled concurrency. Results are returned in the same order as inputs.

        Args:
            component: Name of the component to evaluate
            items: List of input dicts or BatchEvalItem objects
            scorers: List of scorer names or LLMJudge instances
            expected: Optional list of expected outputs (parallel to items)
            component_type: Type of component - "function", "workflow", "agent" (default: "function")
            max_concurrency: Maximum evaluations to run in parallel (default: 10)
            deployment_id: Explicit deployment ID for this call. Ambient
                AGNT5_DEPLOYMENT_ID is not used for component execution.
            timeout: Per-item timeout in seconds (optional)

        Returns:
            BatchEvalResult with all item results and statistics

        Raises:
            httpx.HTTPError: If HTTP requests fail

        Example:
            ```python
            from agnt5 import Client, BatchEvalItem

            client = Client("http://localhost:34181")

            # Simple batch eval with expected values
            result = client.batch_eval(
                component="greet",
                items=[{"name": "Alice"}, {"name": "Bob"}],
                expected=["Hello, Alice!", "Hello, Bob!"],
                scorers=["exact_match"],
            )
            print(f"Pass rate: {result.pass_rate:.0%}")

            # Using BatchEvalItem for more control
            result = client.batch_eval(
                component="summarize",
                component_type="agent",
                items=[
                    BatchEvalItem(input={"text": "Long text..."}, item_id="doc-1"),
                    BatchEvalItem(input={"text": "Another..."}, item_id="doc-2"),
                ],
                scorers=["json_valid", LLMJudge(criteria="Is the summary concise?")],
            )
            for item in result.results:
                print(f"{item.item_id}: passed={item.passed}")
            ```
        """
        import asyncio
        import time
        import uuid

        from .batch_eval import (
            BatchEvalItem,
            BatchEvalItemResult,
            BatchEvalResult,
            BatchEvalStats,
            normalize_batch_eval_items,
        )

        # Normalize items to BatchEvalItem list
        normalized_items = normalize_batch_eval_items(items, expected)

        if not normalized_items:
            # Return empty result for empty input
            return BatchEvalResult(
                batch_id=str(uuid.uuid4()),
                status="completed",
                results=[],
                stats=BatchEvalStats(),
            )

        start_time = time.time()

        # Run async internally using asyncio.to_thread for each eval
        async def _run_batch():
            semaphore = asyncio.Semaphore(max_concurrency)

            async def eval_one(item: BatchEvalItem, idx: int):
                async with semaphore:
                    return await asyncio.to_thread(
                        self.eval,
                        component=component,
                        input_data=item.input,
                        expected=item.expected,
                        scorers=scorers,
                        component_type=component_type,
                        deployment_id=deployment_id,
                        timeout=timeout,
                    )

            tasks = [eval_one(item, i) for i, item in enumerate(normalized_items)]
            return await asyncio.gather(*tasks, return_exceptions=True)

        # Run in event loop
        try:
            # Try to get existing event loop
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # If we're already in an async context, use nest_asyncio pattern
                # or run in a new thread
                import concurrent.futures

                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(asyncio.run, _run_batch())
                    raw_results = future.result()
            else:
                raw_results = loop.run_until_complete(_run_batch())
        except RuntimeError:
            # No event loop exists, create one
            raw_results = asyncio.run(_run_batch())

        total_duration_ms = int((time.time() - start_time) * 1000)

        # Convert results to BatchEvalItemResult
        results: List[BatchEvalItemResult] = []
        for i, (item, raw) in enumerate(zip(normalized_items, raw_results)):
            if isinstance(raw, Exception):
                results.append(
                    BatchEvalItemResult.from_exception(
                        raw,
                        index=item.index if item.index is not None else i,
                        item_id=item.item_id,
                    )
                )
            else:
                results.append(
                    BatchEvalItemResult.from_eval_response(
                        raw,
                        index=item.index if item.index is not None else i,
                        item_id=item.item_id,
                    )
                )

        # Sort results by index
        results.sort(key=lambda r: r.index)

        # Calculate stats
        stats = BatchEvalStats.from_results(results, total_duration_ms)

        # Determine overall status
        if stats.failed_items == 0:
            status = "completed"
        elif stats.completed_items > 0:
            status = "partial_failure"
        else:
            status = "failed"

        return BatchEvalResult(
            batch_id=str(uuid.uuid4()),
            status=status,
            results=results,
            stats=stats,
        )

    def get_batch_status(
        self,
        batch_id: str,
        include_results: bool = True,
        timeout: Optional[float] = None,
    ) -> "BatchStatusResult":
        """Get the status of a batch execution.

        Args:
            batch_id: The batch ID to query
            include_results: Include individual item results (default: True)
            timeout: HTTP request timeout in seconds (optional)

        Returns:
            BatchStatusResult with current status and results

        Example:
            ```python
            status = client.get_batch_status("550e8400-e29b-41d4-a716-446655440000")
            if status.is_completed:
                print(f"Batch completed with {status.stats.completed_items} items")
            ```
        """
        from .batch import BatchStatusResult

        url = urljoin(self.gateway_url + "/", f"v1/batches/{batch_id}")
        params = {"include_results": str(include_results).lower()}

        headers = self._build_headers()
        response = self._client.get(url, headers=headers, params=params, timeout=timeout)
        response.raise_for_status()

        return BatchStatusResult.from_dict(response.json())

    def cancel_batch(
        self,
        batch_id: str,
        reason: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> "CancelBatchResult":
        """Cancel a running batch execution.

        Args:
            batch_id: The batch ID to cancel
            reason: Optional reason for cancellation
            timeout: HTTP request timeout in seconds (optional)

        Returns:
            CancelBatchResult with cancellation details

        Example:
            ```python
            result = client.cancel_batch("550e8400-e29b-41d4-a716-446655440000", reason="User requested")
            print(f"Cancelled {result.cancelled_items} items")
            ```
        """
        from .batch import CancelBatchResult

        url = urljoin(self.gateway_url + "/", f"v1/batches/{batch_id}")
        params = {}
        if reason:
            params["reason"] = reason

        headers = self._build_headers()
        response = self._client.delete(url, headers=headers, params=params, timeout=timeout)
        response.raise_for_status()

        return CancelBatchResult.from_dict(response.json())

    @property
    def mappings(self) -> Mappings:
        """Verified mappings from outside identities, such as GitHub logins,
        to your user ids, in the client's environment."""
        return Mappings(self)

    def close(self):
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


class EntityProxy:
    """Proxy for calling methods on a durable entity instance.

    This class enables fluent method calls on entities using Python's
    attribute access. Any method call is translated to an HTTP request
    to /entity/:type/:key/:method.

    Example:
        ```python
        counter = client.entity("Counter", "user-123")
        result = counter.increment(amount=5)  # Calls /entity/Counter/user-123/increment
        ```
    """

    def __init__(self, client: "Client", entity_type: str, key: str):
        """Initialize entity proxy.

        Args:
            client: The AGNT5 client instance
            entity_type: The entity class name
            key: The entity instance key
        """
        self._client = client
        self._entity_type = entity_type
        self._key = key

    def __getattr__(self, method_name: str):
        """Dynamic method lookup that creates entity method callers.

        Args:
            method_name: The entity method to call

        Returns:
            Callable that executes the entity method and returns RunResponse
        """

        def method_caller(*args, **kwargs) -> RunResponse[Any]:
            """Call an entity method with the given parameters.

            Args:
                *args: Positional arguments (not recommended, use kwargs)
                **kwargs: Method parameters as keyword arguments

            Returns:
                RunResponse containing the method's return value and metadata

            Raises:
                ValueError: If both positional and keyword arguments are provided
            """
            # Convert positional args to kwargs if provided
            if args and kwargs:
                raise ValueError(
                    f"Cannot mix positional and keyword arguments when calling entity method '{method_name}'. "
                    "Please use keyword arguments only."
                )

            # If positional args provided, we can't convert them without knowing parameter names
            # Raise helpful error
            if args:
                raise ValueError(
                    f"Entity method '{method_name}' requires keyword arguments, but got {len(args)} positional arguments. "
                    f"Example: .{method_name}(param1=value1, param2=value2)"
                )

            # Build URL: /v1/entity/:entityType/:key/:method
            url = urljoin(
                self._client.gateway_url + "/",
                f"v1/entity/{self._entity_type}/{self._key}/{method_name}",
            )

            # Make request with method parameters as JSON body and auth headers
            response = self._client._client.post(
                url,
                json=kwargs,
                headers=self._client._build_headers(),
            )

            # Handle errors
            if response.status_code == 504:
                try:
                    error_data = response.json()
                    return parse_run_response(
                        {
                            "run_id": error_data.get("run_id", ""),
                            "status_code": 500,
                            "status": "timeout",
                            "error": {"code": "TIMEOUT", "message": "Execution timeout"},
                        }
                    )
                except ValueError:
                    return parse_run_response(
                        {
                            "run_id": "",
                            "status_code": 500,
                            "status": "timeout",
                            "error": {"code": "TIMEOUT", "message": "Execution timeout"},
                        }
                    )

            if response.status_code >= 400:
                try:
                    data = response.json()
                    return parse_run_response(data)
                except ValueError:
                    response.raise_for_status()

            # Parse successful response
            return parse_run_response(response.json())

        return method_caller


class SessionProxy(EntityProxy):
    """Proxy for session entities with conversation-specific helper methods.

    This extends EntityProxy to provide familiar APIs for session-based
    conversations, similar to OpenAI Agents SDK and Google ADK.

    Example:
        ```python
        # Create a session
        session = client.session("Conversation", "user-alice")

        # Chat
        response = session.chat("Tell me about AI")

        # Get history
        history = session.get_history()
        ```
    """

    def chat(self, message: str, **kwargs) -> str:
        """Send a message to the conversation session.

        This is a convenience method that calls the `chat` method on the
        underlying SessionEntity and returns just the response text.

        Args:
            message: The user's message
            **kwargs: Additional parameters to pass to the chat method

        Returns:
            The assistant's response as a string

        Example:
            ```python
            response = session.chat("What is the weather today?")
            print(response)
            ```
        """
        # Call the chat method via the entity proxy (returns RunResponse)
        response = self.__getattr__("chat")(message=message, **kwargs)
        output = response.output

        # SessionEntity.chat() returns a dict with 'response' key
        if isinstance(output, dict) and "response" in output:
            return output["response"]

        # If it's already a string, return as-is
        return str(output) if output is not None else ""

    def get_history(self) -> list:
        """Get the conversation history for this session.

        Returns:
            List of message dictionaries with 'role' and 'content' keys

        Example:
            ```python
            history = session.get_history()
            for msg in history:
                print(f"{msg['role']}: {msg['content']}")
            ```
        """
        response = self.__getattr__("get_history")()
        return response.output if isinstance(response.output, list) else []

    def add_message(self, role: str, content: str) -> RunResponse[Any]:
        """Add a message to the conversation history.

        Args:
            role: Message role ('user', 'assistant', or 'system')
            content: Message content

        Returns:
            RunResponse containing the result

        Example:
            ```python
            session.add_message("system", "You are a helpful assistant")
            session.add_message("user", "Hello!")
            ```
        """
        return self.__getattr__("add_message")(role=role, content=content)

    def clear_history(self) -> RunResponse[Any]:
        """Clear the conversation history for this session.

        Returns:
            RunResponse containing the result

        Example:
            ```python
            session.clear_history()
            ```
        """
        return self.__getattr__("clear_history")()


class WorkflowProxy:
    """Proxy for invoking workflows with a fluent API.

    Provides convenient methods for workflow execution, including
    a chat() method for multi-turn conversation workflows.

    Example:
        ```python
        # Standard workflow
        result = client.workflow("order_process").run(order_id="123")

        # Chat workflow
        response = client.workflow("support_bot").chat(
            message="Help me",
            session_id="user-123",
        )
        ```
    """

    def __init__(self, client: "Client", workflow_name: str):
        """Initialize workflow proxy.

        Args:
            client: The AGNT5 client instance
            workflow_name: Name of the workflow
        """
        self._client = client
        self._workflow_name = workflow_name

    def run(
        self,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        wait_timeout: float = 300.0,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> RunResponse[Any]:
        """Execute the workflow synchronously.

        Args:
            session_id: Session identifier for multi-turn workflows (optional)
            user_id: User identifier for user-scoped memory (optional)
            **kwargs: Input parameters for the workflow

        Returns:
            RunResponse containing the workflow's output

        Example:
            ```python
            response = client.workflow("order_process").run(
                order_id="123",
                customer_id="cust-456",
            )
            print(response.output)
            print(response.elapsed)
            ```
        """
        return self._client.run(
            component=self._workflow_name,
            input_data=kwargs,
            component_type="workflow",
            session_id=session_id,
            user_id=user_id,
            wait_timeout=wait_timeout,
            timeout=timeout,
        )

    def chat(
        self,
        message: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        **kwargs,
    ) -> RunResponse[Any]:
        """Send a message to a chat-enabled workflow.

        This is a convenience method for multi-turn conversation workflows.
        The message is passed as the 'message' input parameter.

        Args:
            message: The user's message
            session_id: Session identifier for conversation continuity (recommended)
            user_id: User identifier for user-scoped memory (optional)
            **kwargs: Additional input parameters for the workflow

        Returns:
            RunResponse containing the workflow's response

        Example:
            ```python
            # First message
            response = client.workflow("support_bot").chat(
                message="My order hasn't arrived",
                session_id="session-123",
            )
            print(response.output.get("response"))

            # Continue conversation
            response = client.workflow("support_bot").chat(
                message="Can you track it?",
                session_id="session-123",
            )
            ```
        """
        # Merge message into kwargs
        input_data = {"message": message, **kwargs}

        return self._client.run(
            component=self._workflow_name,
            input_data=input_data,
            component_type="workflow",
            session_id=session_id,
            user_id=user_id,
        )

    def stream_events(
        self,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        timeout: Optional[float] = None,
        wait_timeout: float = 300.0,
        **kwargs,
    ) -> Iterator[ReceivedEvent]:
        """Stream events from workflow execution.

        This method yields ReceivedEvent objects as they arrive from the workflow,
        including nested events from agents and functions called within the workflow.

        Args:
            session_id: Session identifier for multi-turn workflows (optional)
            user_id: User identifier for user-scoped memory (optional)
            timeout: Stream timeout in seconds (default: 300.0 / 5 minutes)
            **kwargs: Input parameters for the workflow

        Yields:
            ReceivedEvent objects as they arrive from the stream

        Example:
            ```python
            from agnt5 import Client

            # Stream workflow events
            for event in client.workflow("research_workflow").stream_events(query="AI"):
                if event.event_type == "workflow.step.started":
                    print(f"Step started: {event.data.get('step_name')}")
                elif event.event_type == "lm.content_block.delta":
                    print(event.data['content'], end='', flush=True)
                elif event.event_type == "workflow.step.completed":
                    print(f"\\nStep done: {event.data.get('step_name')}")
            ```
        """
        return self._client.stream_events(
            component=self._workflow_name,
            input_data=kwargs,
            component_type="workflow",
            session_id=session_id,
            user_id=user_id,
            wait_timeout=wait_timeout,
            timeout=timeout,
        )

    def submit(self, **kwargs) -> SubmitResponse:
        """Submit the workflow for async execution.

        Args:
            **kwargs: Input parameters for the workflow

        Returns:
            SubmitResponse containing run_id and metadata

        Example:
            ```python
            response = client.workflow("long_process").submit(data="...")
            print(f"Run ID: {response.run_id}")
            # Check status later
            status = client.get_status(response.run_id)
            ```
        """
        return self._client.submit(
            component=self._workflow_name,
            input_data=kwargs,
            component_type="workflow",
        )


class AsyncClient:
    """Async client for invoking AGNT5 components.

    This client provides an async interface for calling functions, workflows,
    and other components deployed on AGNT5. Use this when you need to stream
    events in an async context or integrate with async frameworks.

    Example:
        ```python
        import asyncio
        from agnt5 import AsyncClient

        async def main():
            async with AsyncClient() as client:
                # Stream agent events asynchronously
                async for event in client.stream_events("my_agent", {"msg": "Hi"}, "agent"):
                    if event.event_type == "lm.content_block.delta":
                        print(event.data['content'], end='', flush=True)

        asyncio.run(main())
        ```
    """

    def __init__(
        self,
        gateway_url: Optional[str] = None,
        timeout: float = 45.0,
        api_key: Optional[str] = None,
        tenant_id: Optional[str] = None,
        deployment_id: Optional[str] = None,
    ):
        """Initialize the async AGNT5 client.

        Args:
            gateway_url: Base URL of the AGNT5 gateway. Falls back to
                         AGNT5_GATEWAY_URL env var, then https://gw.agnt5.com.
            timeout: Request timeout in seconds (default: 45.0)
            api_key: Service key for authentication. Falls back to
                     AGNT5_API_KEY env var. Keys start with "agnt5_sk_".
            tenant_id: Default sub-tenant for all invocations (sent as
                       X-TENANT-ID). Use this to segment traffic for your
                       own customers / end-users — drives per-tenant
                       metrics and ingress fairness at the gateway.
                       Opaque string; must match [A-Za-z0-9_-]{1,64}.
                       Falls back to AGNT5_TENANT_ID env var. Per-call
                       override available via `tenant=` on run/submit.
            deployment_id: Deployment ID for routing. Falls back to
                           AGNT5_DEPLOYMENT_ID env var.
        """
        self.gateway_url = (
            gateway_url or os.environ.get(AGNT5_GATEWAY_URL_ENV) or "https://gw.agnt5.com"
        ).rstrip("/")
        self.timeout = timeout
        # Use provided values or fallback to environment variables
        self.api_key = api_key or os.environ.get(AGNT5_API_KEY_ENV)
        self.tenant_id = tenant_id or os.environ.get(AGNT5_TENANT_ID_ENV)
        ambient_deployment_id = os.environ.get(AGNT5_DEPLOYMENT_ID_ENV)
        self.deployment_id = deployment_id or ambient_deployment_id
        self._deployment_id_is_ambient = deployment_id is None and bool(ambient_deployment_id)
        self._client: Optional[httpx.AsyncClient] = None

    def _build_headers(
        self,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        tenant_override: Optional[str] = None,
        deployment_id: Optional[str] = None,
        include_ambient_deployment_id: bool = True,
    ) -> Dict[str, str]:
        """Build request headers with authentication and optional session/user context.

        Args:
            session_id: Session identifier for multi-turn conversations
            user_id: User identifier for user-scoped memory
            tenant_override: Per-call sub-tenant override. Wins over the
                             client-level `tenant_id` when set.
            deployment_id: Per-call deployment ID override.
            include_ambient_deployment_id: Include AGNT5_DEPLOYMENT_ID-derived
                deployment context when no explicit deployment is provided.

        Returns:
            Dictionary of HTTP headers
        """
        effective_tenant = tenant_override if tenant_override is not None else self.tenant_id
        effective_deployment_id = deployment_id
        if effective_deployment_id is None:
            if include_ambient_deployment_id or not self._deployment_id_is_ambient:
                effective_deployment_id = self.deployment_id

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-KEY"] = self.api_key
        if effective_tenant:
            headers["X-TENANT-ID"] = effective_tenant
        if effective_deployment_id:
            headers["X-DEPLOYMENT-ID"] = effective_deployment_id
        if session_id:
            headers["X-Session-ID"] = session_id
        if user_id:
            headers["X-User-ID"] = user_id
        return headers

    async def __aenter__(self) -> "AsyncClient":
        """Async context manager entry."""
        self._client = httpx.AsyncClient(timeout=self.timeout)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        if self._client:
            await self._client.aclose()
            self._client = None

    async def _ensure_client(self) -> httpx.AsyncClient:
        """Ensure async client is available."""
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    @property
    def mappings(self) -> AsyncMappings:
        """Verified mappings from outside identities, such as GitHub logins,
        to your user ids, in the client's environment."""
        return AsyncMappings(self)

    async def close(self) -> None:
        """Close the underlying async HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None

    async def run(
        self,
        component: str,
        input_data: Optional[Dict[str, Any]] = None,
        component_type: str = "function",
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        tenant: Optional[str] = None,
        deployment_id: Optional[str] = None,
        *,
        idempotency_key: Optional[str] = None,
        wait_timeout: float = 300.0,
        timeout: Optional[float] = None,
    ) -> RunResponse[Any]:
        """Execute a component asynchronously and wait for the result.

        Args:
            component: Name of the component to execute
            input_data: Input data for the component
            component_type: Type of component - "function", "workflow", "agent", "tool"
            session_id: Session identifier for multi-turn conversations
            user_id: User identifier for user-scoped memory
            tenant: Sub-tenant override for this call (X-TENANT-ID).
            deployment_id: Explicit deployment ID for this call. Ambient
                AGNT5_DEPLOYMENT_ID is not used for component execution.
            idempotency_key: Stable caller key for safely retrying this invocation.

        Returns:
            RunResponse containing the output and metadata

        Raises:
            httpx.HTTPError: If the HTTP request fails
        """
        wait_ms = _response_wait_ms(wait_timeout)
        timeout = max(self.timeout, wait_timeout + 10.0) if timeout is None else timeout
        if input_data is None:
            input_data = {}

        client = await self._ensure_client()
        url = urljoin(self.gateway_url + "/", f"v1/{component_type}s/{component}/run")

        request_headers = _with_calling_run(
            _with_idempotency_key(
                self._build_headers(
                    session_id=session_id,
                    user_id=user_id,
                    tenant_override=tenant,
                    deployment_id=deployment_id,
                    include_ambient_deployment_id=False,
                ),
                idempotency_key,
            )
        )
        request_headers["X-AGNT5-Wait-Timeout-Ms"] = str(wait_ms)
        response = await client.post(
            url,
            json=input_data,
            headers=request_headers,
            timeout=timeout,
        )

        # Handle HTTP errors
        if response.status_code == 404:
            try:
                error_data = response.json()
                return parse_run_response(
                    {
                        "run_id": error_data.get("runId", ""),
                        "status_code": 500,
                        "status": "failed",
                        "error": {
                            "code": "NOT_FOUND",
                            "message": error_data.get("error", "Component not found"),
                        },
                    }
                )
            except ValueError:
                return parse_run_response(
                    {
                        "run_id": "",
                        "status_code": 500,
                        "status": "failed",
                        "error": {
                            "code": "NOT_FOUND",
                            "message": f"Component '{component}' not found",
                        },
                    }
                )

        if response.status_code >= 400:
            try:
                data = response.json()
                return parse_run_response(data)
            except ValueError:
                response.raise_for_status()

        return parse_run_response(response.json())

    async def stream_events(
        self,
        component: str,
        input_data: Optional[Dict[str, Any]] = None,
        component_type: str = "function",
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        tenant: Optional[str] = None,
        timeout: Optional[float] = None,
        deployment_id: Optional[str] = None,
        *,
        idempotency_key: Optional[str] = None,
        wait_timeout: float = 300.0,
    ) -> AsyncIterator[ReceivedEvent]:
        """Async stream events from a component execution.

        This method yields ReceivedEvent objects as they arrive from the component,
        providing access to the event taxonomy including agent lifecycle,
        LM streaming, tool calls, and workflow events.

        Args:
            component: Name of the component to execute
            input_data: Input data for the component
            component_type: Type of component - "function", "workflow", "agent", "tool"
            session_id: Session identifier for multi-turn conversations
            user_id: User identifier for user-scoped memory
            tenant: Sub-tenant override for this call (optional)
            deployment_id: Explicit deployment ID for this call. Ambient
                AGNT5_DEPLOYMENT_ID is not used for component execution.
            timeout: Optional HTTP timeout in seconds. Defaults to at least wait_timeout + 10.
            wait_timeout: Gateway response wait in seconds (default: 300). Zero returns immediately.
            idempotency_key: Stable caller key for safely retrying this invocation.

        Yields:
            ReceivedEvent objects as they arrive from the stream

        Raises:
            RunError: If the component execution fails
            httpx.HTTPError: If the HTTP request fails

        Example:
            ```python
            async with AsyncClient() as client:
                async for event in client.stream_events("my_agent", {"msg": "Hi"}, "agent"):
                    if event.event_type == "agent.started":
                        print(f"Agent started: {event.data['agent_name']}")
                    elif event.event_type == "lm.content_block.delta":
                        print(event.data['content'], end='', flush=True)
            ```
        """
        wait_ms = _response_wait_ms(wait_timeout)
        timeout = max(self.timeout, wait_timeout + 10.0) if timeout is None else timeout
        if timeout <= 0:
            raise ValueError("timeout must be a positive number")

        if input_data is None:
            input_data = {}

        client = await self._ensure_client()
        url = urljoin(self.gateway_url + "/", f"v1/{component_type}s/{component}/stream")

        request_headers = _with_calling_run(
            _with_idempotency_key(
                self._build_headers(
                    session_id=session_id,
                    user_id=user_id,
                    tenant_override=tenant,
                    deployment_id=deployment_id,
                    include_ambient_deployment_id=False,
                ),
                idempotency_key,
            )
        )
        request_headers["X-AGNT5-Wait-Timeout-Ms"] = str(wait_ms)
        async with client.stream(
            "POST",
            url,
            json=input_data,
            headers=request_headers,
            timeout=timeout,
        ) as response:
            if response.status_code == 202:
                data = json.loads(await response.aread())
                yield ReceivedEvent(
                    event_type="stream.detached", data=data, run_id=data.get("run_id")
                )
                return
            if response.status_code != 200:
                # Try to get error details from response body
                try:
                    error_body = (await response.aread()).decode("utf-8")
                    error_data = json.loads(error_body)
                    error_msg = error_data.get("error", f"HTTP {response.status_code}")
                    run_id = error_data.get("runId")
                except (json.JSONDecodeError, UnicodeDecodeError):
                    error_msg = f"HTTP {response.status_code}: Streaming request failed"
                    run_id = None
                raise RunError(error_msg, run_id=run_id)

            current_event_type: Optional[str] = None
            sequence = 0
            async for line in response.aiter_lines():
                line = line.strip()

                # Skip empty lines and comments (keep-alive)
                if not line or line.startswith(":"):
                    continue

                # Parse event type: "event: agent.started"
                if line.startswith("event: "):
                    current_event_type = line[7:]
                    continue

                # Parse SSE data: "data: {...}"
                if line.startswith("data: "):
                    data_str = line[6:]

                    try:
                        data = json.loads(data_str)

                        # Check for completion signal
                        if data.get("done") or current_event_type == "done":
                            return

                        # Check for error event
                        if current_event_type == "error" or "error" in data:
                            # Use helper to properly parse error structure
                            raise _parse_error_response(
                                data, run_id=data.get("runId") or data.get("run_id")
                            )

                        # Yield typed Event object
                        if current_event_type:
                            sequence += 1
                            yield _parse_sse_to_event(current_event_type, data, sequence)

                    except json.JSONDecodeError:
                        continue

    async def submit(
        self,
        component: str,
        input_data: Optional[Dict[str, Any]] = None,
        component_type: str = "function",
        metadata: Optional[Dict[str, str]] = None,
        tenant: Optional[str] = None,
        deployment_id: Optional[str] = None,
        *,
        idempotency_key: Optional[str] = None,
    ) -> SubmitResponse:
        """Submit a component for async execution and return immediately.

        In managed edition, submitted jobs are written to a durable queue and
        survive worker disconnects and platform restarts.

        Args:
            component: Name of the component to execute
            input_data: Input data for the component
            component_type: Type of component
            metadata: Optional metadata key-value pairs passed through to the execution.
                In managed edition, metadata is stored on the job queue entry and
                forwarded to the worker handling the job.
            tenant: Sub-tenant override for this call (X-TENANT-ID).
            deployment_id: Explicit deployment ID for this call. Ambient
                AGNT5_DEPLOYMENT_ID is not used for component execution.
            idempotency_key: Stable caller key for safely retrying this invocation.

        Returns:
            SubmitResponse containing run_id and metadata
        """
        if input_data is None:
            input_data = {}

        client = await self._ensure_client()
        url = urljoin(self.gateway_url + "/", f"v1/{component_type}s/{component}/submit")

        # Build request body - wrap input_data with metadata if provided
        if metadata:
            request_body: Any = {"input": input_data, "metadata": metadata}
        else:
            request_body = input_data

        request_headers = _with_calling_run(
            _with_idempotency_key(
                self._build_headers(
                    tenant_override=tenant,
                    deployment_id=deployment_id,
                    include_ambient_deployment_id=False,
                ),
                idempotency_key,
            )
        )
        response = await client.post(
            url,
            json=request_body,
            headers=request_headers,
        )
        response.raise_for_status()

        return parse_submit_response(response.json())

    async def get_status(self, run_id: str) -> StatusResponse:
        """Get the current status of a run.

        Args:
            run_id: The run ID returned from submit()

        Returns:
            StatusResponse containing status information
        """
        client = await self._ensure_client()
        url = urljoin(self.gateway_url + "/", f"v1/status/{run_id}")

        response = await client.get(url, headers=self._build_headers())
        response.raise_for_status()

        return parse_status_response(response.json())

    async def get_result(self, run_id: str) -> RunResponse[Any]:
        """Get the result of a completed run.

        Every HTTP 503, as in a brief server outage, returns the status
        ``RunStatus.UNKNOWN``, whatever its body holds. ``is_error`` is true for
        it too, but it doesn't mean the run failed: call again, or use
        ``wait_for_result``, which keeps trying until its timeout.

        Args:
            run_id: The run ID returned from submit()

        Returns:
            RunResponse containing the output (check is_error for failures,
            and status for ``RunStatus.UNKNOWN`` first)

        Raises:
            httpx.HTTPError: If the HTTP request fails, or the server answers
                with an error other than 404 or 503 that isn't JSON
        """
        return self._read_result(run_id, await self._fetch_result(run_id))

    async def _fetch_result(self, run_id: str) -> httpx.Response:
        client = await self._ensure_client()
        url = urljoin(self.gateway_url + "/", f"v1/result/{run_id}")
        return await client.get(url, headers=self._build_headers())

    async def _finished_result(self, run_id: str) -> RunResponse[Any]:
        """``get_result`` for a wait: raises on a 503, which says nothing about
        the run, so that the wait goes on."""
        response = await self._fetch_result(run_id)
        if response.status_code == 503:
            response.raise_for_status()
        return self._read_result(run_id, response)

    @staticmethod
    def _read_result(run_id: str, response: httpx.Response) -> RunResponse[Any]:
        if response.status_code == 503:
            return _unavailable_result(run_id, response)

        if response.status_code == 404:
            try:
                error_data = response.json()
                error_msg = error_data.get("error", "Run not found or not complete")
                current_status = error_data.get("status", "unknown")
                return parse_run_response(
                    {
                        "run_id": run_id,
                        "status_code": 500,
                        "status": current_status,
                        "error": {"code": "NOT_READY", "message": error_msg},
                    }
                )
            except ValueError:
                return parse_run_response(
                    {
                        "run_id": run_id,
                        "status_code": 500,
                        "status": "unknown",
                        "error": {"code": "NOT_FOUND", "message": "Run not found"},
                    }
                )

        if response.status_code >= 400:
            try:
                data = response.json()
                return parse_run_response(data)
            except ValueError:
                response.raise_for_status()

        return parse_run_response(response.json())

    async def get_output(self, run_id: str) -> Any:
        """Fetch a completed run's output, including payloads stored out of band."""
        client = await self._ensure_client()
        url = urljoin(self.gateway_url + "/", f"v1/runs/{quote(run_id, safe='')}/output")
        response = await client.get(url, headers=self._build_headers())
        response.raise_for_status()
        return response.json().get("output")

    async def resolve_output(self, result: RunResponse[Any]) -> Any:
        """Return a successful result's output, fetching its output_ref when present."""
        result.raise_for_status()
        if not result.is_success:
            return None
        if result.has_output_ref:
            if not result.run_id:
                raise RunError("Run output reference cannot be resolved without a run ID")
            return await self.get_output(result.run_id)
        return result.output

    async def wait_for_output(
        self, run_id: str, timeout: float = 300.0, poll_interval: float = 1.0
    ) -> Any:
        """Wait for completion and resolve the final output.

        Keeps trying when the server answers 503, as it does while it restarts.
        """
        import time

        started = time.monotonic()
        result = await self.wait_for_result(run_id, timeout, poll_interval)
        while True:
            try:
                return await self.resolve_output(result)
            except httpx.HTTPStatusError as error:
                # Another try would start after the timeout.
                late = time.monotonic() - started + poll_interval >= timeout
                if late or not _is_unavailable(error):
                    raise
            await asyncio.sleep(poll_interval)

    async def wait_for_result(
        self, run_id: str, timeout: float = 300.0, poll_interval: float = 1.0
    ) -> RunResponse[Any]:
        """Poll asynchronously until a run completes or the timeout expires.

        Keeps polling when the server answers 503, as it does while it restarts.
        """
        import time

        started = time.monotonic()
        unavailable = False
        while True:
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                return parse_run_response(
                    {
                        "run_id": run_id,
                        "status_code": 500,
                        "status": "timeout",
                        "error": {
                            "code": "TIMEOUT",
                            "message": f"Timeout waiting for run to complete after {timeout}s"
                            + ("; the server last answered 503" if unavailable else ""),
                        },
                    }
                )
            try:
                if (await self.get_status(run_id)).is_complete:
                    return await self._finished_result(run_id)
                unavailable = False
            except httpx.HTTPStatusError as error:
                if not _is_unavailable(error):
                    raise
                unavailable = True
            await asyncio.sleep(min(poll_interval, remaining))

    def entity(self, entity_type: str, key: str) -> "AsyncEntityProxy":
        """Get an asynchronous proxy for entity methods."""
        return AsyncEntityProxy(self, entity_type, key)

    def session(self, session_type: str, key: str) -> "AsyncSessionProxy":
        """Get an asynchronous conversation session proxy."""
        return AsyncSessionProxy(self, session_type, key)

    def workflow(self, workflow_name: str) -> "AsyncWorkflowProxy":
        """Get an asynchronous workflow proxy."""
        return AsyncWorkflowProxy(self, workflow_name)

    def agent(self, name: str) -> AsyncAgentProxy:
        """A keyed agent, to reach its instances (preview). Sends nothing;
        ``send`` on its handles is awaited."""
        return AsyncAgentProxy(self, name)

    def principal(self, user_id: str) -> AsyncPrincipalProxy:
        """One of your users (preview), as ``Client.principal``. Sends
        nothing; the calls on its handles are awaited."""
        return AsyncPrincipalProxy(self, user_id)

    async def stream(
        self,
        component: str,
        input_data: Optional[Dict[str, Any]] = None,
        component_type: str = "function",
        tenant: Optional[str] = None,
        deployment_id: Optional[str] = None,
        *,
        idempotency_key: Optional[str] = None,
        wait_timeout: float = 300.0,
        timeout: Optional[float] = None,
    ) -> AsyncIterator[str]:
        """Yield output chunks from the component's SSE stream asynchronously."""
        wait_ms = _response_wait_ms(wait_timeout)
        timeout = max(self.timeout, wait_timeout + 10.0) if timeout is None else timeout
        client = await self._ensure_client()
        url = urljoin(self.gateway_url + "/", f"v1/{component_type}s/{component}/stream")
        headers = _with_calling_run(
            _with_idempotency_key(
                self._build_headers(
                    tenant_override=tenant,
                    deployment_id=deployment_id,
                    include_ambient_deployment_id=False,
                ),
                idempotency_key,
            )
        )
        headers["X-AGNT5-Wait-Timeout-Ms"] = str(wait_ms)
        async with client.stream(
            "POST", url, json=input_data or {}, headers=headers, timeout=timeout
        ) as response:
            if response.status_code == 202:
                data = json.loads(await response.aread())
                raise RunError("Response wait ended; run continues", run_id=data.get("run_id"))
            if response.status_code != 200:
                raise RunError(f"HTTP {response.status_code}: Streaming request failed")
            current_event = None
            async for line in response.aiter_lines():
                line = line.strip()
                if line.startswith("event: "):
                    current_event = line[7:]
                elif line.startswith("data: "):
                    try:
                        data = json.loads(line[6:])
                    except json.JSONDecodeError:
                        continue
                    if data.get("done") or current_event == "done":
                        return
                    if current_event == "stream.wait_expired":
                        raise RunError(
                            "Response wait ended; run continues", run_id=data.get("run_id")
                        )
                    payload = _sse_payload(data)
                    if current_event in {"error", "run.failed"} or "error" in data:
                        error_data = payload if payload else data
                        if "error" not in error_data and error_data.get("error_message"):
                            error_data = {**error_data, "error": error_data["error_message"]}
                        raise _parse_error_response(
                            error_data, run_id=data.get("runId") or data.get("run_id")
                        )
                    if current_event == "output.delta":
                        output = _stream_chunk(payload)
                        if isinstance(output, str):
                            yield output
                        elif output is not None:
                            yield json.dumps(output)
                    elif "chunk" in payload:
                        yield payload["chunk"]

    async def get_events(self, run_id: str) -> EventsResponse:
        """Get all journal events for a run.

        Retrieves the full event stream for a run, including all streaming
        deltas, tool calls, state changes, and lifecycle events.

        Args:
            run_id: The run ID returned from submit() or run()

        Returns:
            EventsResponse containing the list of Event objects

        Raises:
            httpx.HTTPError: If the HTTP request fails

        Example:
            ```python
            # Get events for a completed run
            events = await client.get_events(run_id)
            for event in events:
                print(f"{event.event_type}: {event.output_data}")

            # Filter for specific event types
            deltas = [e for e in events if "delta" in e.event_type]
            ```
        """
        client = await self._ensure_client()
        url = urljoin(self.gateway_url + "/", f"v1/runs/{run_id}/events")

        response = await client.get(url, headers=self._build_headers())
        response.raise_for_status()

        return parse_events_response(response.json())

    async def eval(
        self,
        component: str,
        input_data: Optional[Dict[str, Any]] = None,
        expected: Optional[Any] = None,
        scorers: Optional[
            List[Union[str, "LLMJudge", "Correctness", "Faithfulness", Dict[str, Any]]]
        ] = None,
        component_type: str = "function",
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        timeout: Optional[float] = None,
        deployment_id: Optional[str] = None,
    ) -> EvalResponse[Any]:
        """Evaluate a component's output using specified scorers.

        This method executes a component and runs one or more scorers against
        its output. Scorers can be built-in (exact_match, contains, etc.),
        custom scorers registered with the @scorer decorator, or LLMJudge
        instances for LLM-based evaluation.

        Args:
            component: Name of the component to evaluate
            input_data: Input data for the component (will be sent as JSON body)
            expected: Expected output for comparison scorers (optional)
            scorers: List of scorer names or LLMJudge instances (default: ["exact_match"] if expected provided)
            component_type: Type of component - "function", "workflow", "agent", "tool" (default: "function")
            session_id: Session identifier for multi-turn conversations (optional)
            user_id: User identifier for user-scoped memory (optional)
            deployment_id: Explicit deployment ID for this call. Ambient
                AGNT5_DEPLOYMENT_ID is not used for component execution.
            timeout: Request timeout in seconds (optional, defaults to client timeout)

        Returns:
            EvalResponse containing output, scorer results, and overall pass/fail

        Raises:
            httpx.HTTPError: If the HTTP request fails

        Example:
            ```python
            from agnt5.eval import LLMJudge

            async with AsyncClient() as client:
                # Simple evaluation
                result = await client.eval(
                    component="greet",
                    input_data={"name": "Alice"},
                    expected="Hello, Alice!",
                    scorers=["exact_match"]
                )
                print(f"Passed: {result.passed}")

                # Evaluate with LLM judge
                result = await client.eval(
                    component="summarize",
                    component_type="agent",
                    input_data={"text": "Long article..."},
                    scorers=[
                        "json_valid",
                        LLMJudge(criteria="Is the summary concise and accurate?")
                    ]
                )
                for score in result.scores:
                    print(f"{score.scorer}: {score.score}")
            ```
        """
        if input_data is None:
            input_data = {}

        # Default to exact_match if expected is provided but no scorers specified
        if scorers is None:
            scorers = ["exact_match"] if expected is not None else []

        # Normalize scorers to spec format
        scorer_specs = []
        for s in scorers:
            if isinstance(s, str):
                scorer_specs.append({"name": s})
            elif hasattr(s, "to_scorer_spec"):
                # LLMJudge or other scorer objects with to_scorer_spec method
                scorer_specs.append(s.to_scorer_spec())
            else:
                # Assume it's already a dict spec
                scorer_specs.append(s)

        # Build request payload
        payload = {
            "component": component,
            "component_type": component_type,
            "input": input_data,
            "scorers": scorer_specs,
        }
        if expected is not None:
            payload["expected"] = expected

        client = await self._ensure_client()
        url = urljoin(self.gateway_url + "/", "v1/eval")

        # Build headers and make request
        request_headers = self._build_headers(
            session_id=session_id,
            user_id=user_id,
            deployment_id=deployment_id,
            include_ambient_deployment_id=False,
        )

        response = await client.post(
            url,
            json=payload,
            headers=request_headers,
            timeout=timeout,
        )

        # Handle HTTP errors
        if response.status_code == 404:
            try:
                error_data = response.json()
                return parse_eval_response(
                    {
                        "run_id": error_data.get("runId", ""),
                        "output": None,
                        "scores": [],
                        "passed": False,
                        "error": {
                            "code": "NOT_FOUND",
                            "message": error_data.get("error", "Component not found"),
                        },
                    }
                )
            except ValueError:
                return parse_eval_response(
                    {
                        "run_id": "",
                        "output": None,
                        "scores": [],
                        "passed": False,
                        "error": {
                            "code": "NOT_FOUND",
                            "message": f"Component '{component}' not found",
                        },
                    }
                )

        if response.status_code >= 400:
            try:
                data = response.json()
                return parse_eval_response(data)
            except ValueError:
                response.raise_for_status()

        # Parse successful response
        return parse_eval_response(response.json())

    async def batch(
        self,
        component: str,
        items: List[Union[Dict[str, Any], "BatchItemInput"]],
        component_type: str = "function",
        max_concurrency: int = 10,
        continue_on_failure: bool = True,
        batch_timeout_ms: Optional[int] = None,
        item_timeout_ms: Optional[int] = None,
        metadata: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
        deployment_id: Optional[str] = None,
        *,
        idempotency_key: Optional[str] = None,
    ) -> "BatchResult":
        """Execute a component in batch with multiple inputs asynchronously.

        Sends all items to the platform for parallel execution with controlled
        concurrency. Results are returned in the same order as the input items.

        In managed edition, batch items are written to a durable job queue backed
        by PostgreSQL. Workers pull jobs at their own pace with automatic retry
        on failure.

        Args:
            component: Name of the component to execute
            items: List of inputs for the batch. Each item can be either:
                - A plain dict (used as the input payload), or
                - A ``BatchItemInput`` with per-item metadata and timeout overrides.
            component_type: Type of component - "function" or "workflow" (default: "function")
            max_concurrency: Maximum items to execute in parallel (default: 10)
            continue_on_failure: Continue processing if an item fails (default: True)
            batch_timeout_ms: Overall batch timeout in milliseconds (default: 1 hour)
            item_timeout_ms: Default timeout per item in milliseconds (default: 30 seconds)
            metadata: Optional batch-level metadata key-value pairs. Merged with
                per-item metadata (item metadata takes precedence on key conflicts).
                In managed edition this is stored on each job queue entry.
            deployment_id: Explicit deployment ID for this call. Ambient
                AGNT5_DEPLOYMENT_ID is not used for component execution.
            timeout: HTTP request timeout in seconds (optional)
            idempotency_key: Stable caller key for safely retrying this batch.

        Returns:
            BatchResult containing all item results and statistics

        Raises:
            httpx.HTTPError: If the HTTP request fails
            ValueError: If component_type is not "function" or "workflow"

        Example:
            ```python
            # Simple batch with plain dicts
            result = await client.batch(
                "process_item",
                items=[{"id": 1}, {"id": 2}, {"id": 3}],
                max_concurrency=5,
            )

            # Batch with per-item metadata and timeouts
            from agnt5 import BatchItemInput
            result = await client.batch(
                "process_item",
                items=[
                    BatchItemInput(input={"id": 1}, metadata={"source": "api"}),
                    BatchItemInput(input={"id": 2}, timeout_ms=60000),
                ],
                metadata={"batch_group": "nightly"},
            )

            # Check overall status
            if result.is_success:
                print(f"All {result.stats.total_items} items completed")

            # Get only successful outputs
            successful = result.successful_outputs()
            ```
        """
        from .batch import BatchConfig, BatchItemInput, BatchResult

        if component_type not in ("function", "workflow"):
            raise ValueError(f"Batch only supports 'function' or 'workflow', got: {component_type}")

        # Build URL
        url = urljoin(self.gateway_url + "/", f"v1/{component_type}s/{component}/batch")

        # Build request body
        config = BatchConfig(
            max_concurrency=max_concurrency,
            continue_on_failure=continue_on_failure,
            batch_timeout_ms=batch_timeout_ms or 3600000,
            default_item_timeout_ms=item_timeout_ms or 30000,
        )

        # Normalize items: accept plain dicts or BatchItemInput objects
        batch_items = []
        for i, item in enumerate(items):
            if isinstance(item, BatchItemInput):
                if item.index is None:
                    item.index = i
                batch_items.append(item.to_dict())
            else:
                batch_items.append(BatchItemInput(input=item, index=i).to_dict())

        request_body: Dict[str, Any] = {
            "items": batch_items,
            "config": config.to_dict(),
        }
        if metadata:
            request_body["metadata"] = metadata

        client = await self._ensure_client()
        headers = _with_idempotency_key(
            self._build_headers(
                deployment_id=deployment_id,
                include_ambient_deployment_id=False,
            ),
            idempotency_key,
        )
        _with_batch_calling_run(headers, metadata, batch_items)
        response = await client.post(url, json=request_body, headers=headers, timeout=timeout)
        response.raise_for_status()

        return BatchResult.from_dict(response.json())

    async def batch_eval(
        self,
        component: str,
        items: List[Union[Dict[str, Any], "BatchEvalItem"]],
        scorers: Optional[
            List[Union[str, "LLMJudge", "Correctness", "Faithfulness", Dict[str, Any]]]
        ] = None,
        expected: Optional[List[Any]] = None,
        component_type: str = "function",
        max_concurrency: int = 10,
        timeout: Optional[float] = None,
        deployment_id: Optional[str] = None,
    ) -> "BatchEvalResult":
        """Evaluate a component in batch with multiple inputs and scoring.

        This method runs eval() in parallel for each input item with
        controlled concurrency using asyncio.Semaphore.

        Args:
            component: Name of the component to evaluate
            items: List of input dicts or BatchEvalItem objects
            scorers: List of scorer names or LLMJudge instances
            expected: Optional list of expected outputs (parallel to items)
            component_type: Type of component - "function", "workflow", "agent" (default: "function")
            max_concurrency: Maximum evaluations to run in parallel (default: 10)
            deployment_id: Explicit deployment ID for this call. Ambient
                AGNT5_DEPLOYMENT_ID is not used for component execution.
            timeout: Per-item timeout in seconds (optional)

        Returns:
            BatchEvalResult with all item results and statistics

        Raises:
            httpx.HTTPError: If HTTP requests fail

        Example:
            ```python
            from agnt5 import AsyncClient, BatchEvalItem

            async with AsyncClient() as client:
                result = await client.batch_eval(
                    component="greet",
                    items=[{"name": "Alice"}, {"name": "Bob"}],
                    expected=["Hello, Alice!", "Hello, Bob!"],
                    scorers=["exact_match"],
                )
                print(f"Pass rate: {result.pass_rate:.0%}")
            ```
        """
        import asyncio
        import time
        import uuid

        from .batch_eval import (
            BatchEvalItem,
            BatchEvalItemResult,
            BatchEvalResult,
            BatchEvalStats,
            normalize_batch_eval_items,
        )

        # Normalize items to BatchEvalItem list
        normalized_items = normalize_batch_eval_items(items, expected)

        if not normalized_items:
            # Return empty result for empty input
            return BatchEvalResult(
                batch_id=str(uuid.uuid4()),
                status="completed",
                results=[],
                stats=BatchEvalStats(),
            )

        start_time = time.time()

        semaphore = asyncio.Semaphore(max_concurrency)

        async def eval_one(item: BatchEvalItem, idx: int):
            async with semaphore:
                return await self.eval(
                    component=component,
                    input_data=item.input,
                    expected=item.expected,
                    scorers=scorers,
                    component_type=component_type,
                    deployment_id=deployment_id,
                    timeout=timeout,
                )

        tasks = [eval_one(item, i) for i, item in enumerate(normalized_items)]
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)

        total_duration_ms = int((time.time() - start_time) * 1000)

        # Convert results to BatchEvalItemResult
        results: List[BatchEvalItemResult] = []
        for i, (item, raw) in enumerate(zip(normalized_items, raw_results)):
            if isinstance(raw, Exception):
                results.append(
                    BatchEvalItemResult.from_exception(
                        raw,
                        index=item.index if item.index is not None else i,
                        item_id=item.item_id,
                    )
                )
            else:
                results.append(
                    BatchEvalItemResult.from_eval_response(
                        raw,
                        index=item.index if item.index is not None else i,
                        item_id=item.item_id,
                    )
                )

        # Sort results by index
        results.sort(key=lambda r: r.index)

        # Calculate stats
        stats = BatchEvalStats.from_results(results, total_duration_ms)

        # Determine overall status
        if stats.failed_items == 0:
            status = "completed"
        elif stats.completed_items > 0:
            status = "partial_failure"
        else:
            status = "failed"

        return BatchEvalResult(
            batch_id=str(uuid.uuid4()),
            status=status,
            results=results,
            stats=stats,
        )

    async def get_batch_status(
        self,
        batch_id: str,
        include_results: bool = True,
        timeout: Optional[float] = None,
    ) -> "BatchStatusResult":
        """Get the status of a batch execution asynchronously.

        Args:
            batch_id: The batch ID to query
            include_results: Include individual item results (default: True)
            timeout: HTTP request timeout in seconds (optional)

        Returns:
            BatchStatusResult with current status and results

        Example:
            ```python
            status = await client.get_batch_status("550e8400-e29b-41d4-a716-446655440000")
            if status.is_completed:
                print(f"Batch completed with {status.stats.completed_items} items")
            ```
        """
        from .batch import BatchStatusResult

        url = urljoin(self.gateway_url + "/", f"v1/batches/{batch_id}")
        params = {"include_results": str(include_results).lower()}

        client = await self._ensure_client()
        headers = self._build_headers()
        response = await client.get(url, headers=headers, params=params, timeout=timeout)
        response.raise_for_status()

        return BatchStatusResult.from_dict(response.json())

    async def cancel_batch(
        self,
        batch_id: str,
        reason: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> "CancelBatchResult":
        """Cancel a running batch execution asynchronously.

        Args:
            batch_id: The batch ID to cancel
            reason: Optional reason for cancellation
            timeout: HTTP request timeout in seconds (optional)

        Returns:
            CancelBatchResult with cancellation details

        Example:
            ```python
            result = await client.cancel_batch("550e8400-e29b-41d4-a716-446655440000")
            print(f"Cancelled {result.cancelled_items} items")
            ```
        """
        from .batch import CancelBatchResult

        url = urljoin(self.gateway_url + "/", f"v1/batches/{batch_id}")
        params = {}
        if reason:
            params["reason"] = reason

        client = await self._ensure_client()
        headers = self._build_headers()
        response = await client.delete(url, headers=headers, params=params, timeout=timeout)
        response.raise_for_status()

        return CancelBatchResult.from_dict(response.json())


class AsyncEntityProxy:
    """Entity proxy whose method calls return awaitable run responses."""

    def __init__(self, client: AsyncClient, entity_type: str, key: str):
        self._client = client
        self._entity_type = entity_type
        self._key = key

    def __getattr__(self, method_name: str):
        async def call(*args, **kwargs) -> RunResponse[Any]:
            if args:
                raise ValueError(f"Entity method '{method_name}' requires keyword arguments")
            client = await self._client._ensure_client()
            url = urljoin(
                self._client.gateway_url + "/",
                f"v1/entity/{self._entity_type}/{self._key}/{method_name}",
            )
            response = await client.post(url, json=kwargs, headers=self._client._build_headers())
            if response.status_code == 504:
                try:
                    run_id = response.json().get("run_id", "")
                except ValueError:
                    run_id = ""
                return parse_run_response(
                    {
                        "run_id": run_id,
                        "status_code": 500,
                        "status": "timeout",
                        "error": {"code": "TIMEOUT", "message": "Execution timeout"},
                    }
                )
            if response.status_code >= 400:
                try:
                    return parse_run_response(response.json())
                except ValueError:
                    response.raise_for_status()
            return parse_run_response(response.json())

        return call


class AsyncSessionProxy(AsyncEntityProxy):
    """Asynchronous session helpers matching SessionProxy."""

    async def chat(self, message: str, **kwargs) -> str:
        response = await self.__getattr__("chat")(message=message, **kwargs)
        output = response.output
        if isinstance(output, dict) and "response" in output:
            return output["response"]
        return str(output) if output is not None else ""

    async def get_history(self) -> list:
        response = await self.__getattr__("get_history")()
        return response.output if isinstance(response.output, list) else []

    async def add_message(self, role: str, content: str) -> RunResponse[Any]:
        return await self.__getattr__("add_message")(role=role, content=content)

    async def clear_history(self) -> RunResponse[Any]:
        return await self.__getattr__("clear_history")()


class AsyncWorkflowProxy:
    """Workflow proxy with asynchronous runs and event streaming."""

    def __init__(self, client: AsyncClient, workflow_name: str):
        self._client = client
        self._workflow_name = workflow_name

    async def run(
        self,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        wait_timeout: float = 300.0,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> RunResponse[Any]:
        return await self._client.run(
            component=self._workflow_name,
            input_data=kwargs,
            component_type="workflow",
            session_id=session_id,
            user_id=user_id,
            wait_timeout=wait_timeout,
            timeout=timeout,
        )

    async def chat(
        self,
        message: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        **kwargs,
    ) -> RunResponse[Any]:
        return await self._client.run(
            component=self._workflow_name,
            input_data={"message": message, **kwargs},
            component_type="workflow",
            session_id=session_id,
            user_id=user_id,
        )

    def stream_events(
        self,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        timeout: Optional[float] = None,
        wait_timeout: float = 300.0,
        **kwargs,
    ) -> AsyncIterator[ReceivedEvent]:
        return self._client.stream_events(
            component=self._workflow_name,
            input_data=kwargs,
            component_type="workflow",
            session_id=session_id,
            user_id=user_id,
            wait_timeout=wait_timeout,
            timeout=timeout,
        )

    async def submit(self, **kwargs) -> SubmitResponse:
        return await self._client.submit(
            component=self._workflow_name,
            input_data=kwargs,
            component_type="workflow",
        )


class RunError(Exception):
    """Raised when a component run fails on AGNT5.

    Attributes:
        message: Error message describing what went wrong
        run_id: The unique run ID associated with this execution (if available)
        error_code: Structured error code (e.g., "EXECUTION_FAILED", "GRPC_ERROR")
        attempts: Number of execution attempts made (1-indexed)
        max_attempts: Maximum attempts configured for this component
        metadata: Full metadata dict from platform response
    """

    def __init__(
        self,
        message: str,
        run_id: Optional[str] = None,
        error_code: Optional[str] = None,
        attempts: Optional[int] = None,
        max_attempts: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message)
        self.message = message
        self.run_id = run_id
        self.error_code = error_code
        self.attempts = attempts
        self.max_attempts = max_attempts
        self.metadata = metadata or {}

    @property
    def was_retried(self) -> bool:
        """Returns True if execution was retried at least once."""
        return self.attempts is not None and self.attempts > 1

    @property
    def exhausted_retries(self) -> bool:
        """Returns True if all retry attempts were exhausted."""
        if self.attempts is None or self.max_attempts is None:
            return False
        return self.attempts >= self.max_attempts

    def __str__(self):
        parts = [self.message]
        if self.run_id:
            parts.append(f"run_id: {self.run_id}")
        if self.attempts is not None and self.max_attempts is not None:
            parts.append(f"attempts: {self.attempts}/{self.max_attempts}")
        if self.error_code:
            parts.append(f"error_code: {self.error_code}")
        if len(parts) > 1:
            return f"{parts[0]} ({', '.join(parts[1:])})"
        return self.message
