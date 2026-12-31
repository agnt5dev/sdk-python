"""A 503 says nothing about the run, so a wait for the run goes on through it."""

import inspect

import httpx
import pytest

from agnt5.client import AsyncClient, Client, RunError
from agnt5.responses import RunStatus

pytestmark = pytest.mark.parametrize("client_class", [Client, AsyncClient])

BUSY = httpx.Response(503, json={"error": "restarting", "error_code": "UNAVAILABLE"})
OUTPUT_REF = {"ref": "s3://outputs/run-1.json", "size_bytes": 1, "sha256": "abc"}


class Gateway:
    """Answers each path from its list, then repeats the list's last answer."""

    def __init__(self, status=None, result=None, output=None):
        self.answers = {
            "/v1/status/run-1": status or [{"run_id": "run-1", "status": "completed"}],
            "/v1/result/run-1": result
            or [{"run_id": "run-1", "status": "completed", "output": "done"}],
            "/v1/runs/run-1/output": output or [{"output": "large"}],
        }
        self.calls = []

    def __call__(self, request):
        self.calls.append(request.url.path)
        answers = self.answers[request.url.path]
        answer = answers.pop(0) if len(answers) > 1 else answers[0]
        if isinstance(answer, httpx.Response):
            return httpx.Response(answer.status_code, content=answer.content)
        return httpx.Response(200, json=answer)


async def call(client_class, gateway, method, *args, **kwargs):
    client = client_class("http://gateway.test")
    transport = httpx.MockTransport(gateway)
    client._client = (
        httpx.Client(transport=transport)
        if client_class is Client
        else httpx.AsyncClient(transport=transport)
    )
    answer = getattr(client, method)(*args, **kwargs)
    return await answer if inspect.isawaitable(answer) else answer


@pytest.mark.parametrize(
    "busy_result", [BUSY, httpx.Response(503, content=b"<html>"), httpx.Response(503)]
)
async def test_wait_for_result_waits_through_503(client_class, busy_result):
    running = {"run_id": "run-1", "status": "running"}
    completed = {"run_id": "run-1", "status": "completed"}
    gateway = Gateway(
        status=[BUSY, running, BUSY, completed],
        result=[busy_result, {"run_id": "run-1", "status": "completed", "output": "done"}],
    )
    result = await call(
        client_class, gateway, "wait_for_result", "run-1", timeout=5, poll_interval=0.001
    )
    assert result.is_success and result.output == "done"


async def test_wait_for_result_times_out_when_503_never_ends(client_class):
    result = await call(
        client_class,
        Gateway(status=[BUSY]),
        "wait_for_result",
        "run-1",
        timeout=0.03,
        poll_interval=0.005,
    )
    assert result.status.value == "timeout" and result.error.code == "TIMEOUT"
    assert "last answered 503" in result.error.message


async def test_wait_for_result_raises_other_errors_at_once(client_class):
    gateway = Gateway(status=[httpx.Response(401, json={"error": "bad key"})])
    with pytest.raises(httpx.HTTPStatusError, match="401"):
        await call(client_class, gateway, "wait_for_result", "run-1", poll_interval=0.001)
    assert len(gateway.calls) == 1


async def test_wait_for_output_waits_through_503(client_class):
    stored = {"run_id": "run-1", "status": "completed", "output_ref": OUTPUT_REF}
    gateway = Gateway(result=[stored], output=[BUSY, BUSY, {"output": "large"}])
    output = await call(
        client_class, gateway, "wait_for_output", "run-1", timeout=5, poll_interval=0.001
    )
    assert output == "large"


async def test_wait_for_output_raises_the_503_when_its_time_is_up(client_class):
    stored = {"run_id": "run-1", "status": "completed", "output_ref": OUTPUT_REF}
    gateway = Gateway(result=[stored], output=[BUSY])
    with pytest.raises(httpx.HTTPStatusError, match="503"):
        await call(
            client_class, gateway, "wait_for_output", "run-1", timeout=0.03, poll_interval=0.005
        )
    assert gateway.calls.count("/v1/runs/run-1/output") > 1


async def test_wait_for_output_does_not_try_again_past_its_timeout(client_class):
    stored = {"run_id": "run-1", "status": "completed", "output_ref": OUTPUT_REF}
    gateway = Gateway(result=[stored], output=[BUSY, {"output": "late"}])
    with pytest.raises(httpx.HTTPStatusError, match="503"):
        await call(
            client_class, gateway, "wait_for_output", "run-1", timeout=0.1, poll_interval=0.3
        )


async def test_wait_for_output_still_raises_a_failed_run(client_class):
    failed = {"run_id": "run-1", "status": "failed", "error": "card declined"}
    with pytest.raises(RunError, match="card declined"):
        await call(client_class, Gateway(result=[failed]), "wait_for_output", "run-1")


@pytest.mark.parametrize(
    "body, code, message",
    [
        (b'{"status": "completed", "output": "not from the run"}', None, None),
        (b'{"status": "failed", "error": "restarting"}', None, "restarting"),
        (b'{"status_code": 200, "status": "completed", "result": {"output": 1}}', None, None),
        (b'{"error": "restarting", "error_code": "UNAVAILABLE"}', "UNAVAILABLE", "restarting"),
        (b'{"error": {"code": "BUSY", "message": "try later"}}', "BUSY", "try later"),
        (b'{"message": "restarting"}', None, None),
        (b"{}", None, None),
        (b'["restarting"]', None, None),
        (b"null", None, None),
        (b"upstream unavailable", None, None),
        (b"<html>\xff", None, None),
        (b"", None, None),
    ],
)
async def test_get_result_is_unknown_on_503(client_class, body, code, message):
    gateway = Gateway(result=[httpx.Response(503, content=body)])
    result = await call(client_class, gateway, "get_result", "run-1")
    assert result.status is RunStatus.UNKNOWN and result.run_id == "run-1"
    assert result.is_error and not result.is_success and not result.is_pending
    assert result.output is None
    assert result.error.code == (code or "SERVICE_UNAVAILABLE")
    assert result.error.message == (message or "Service unavailable")
    assert len(gateway.calls) == 1


async def test_get_result_still_returns_a_failed_run_from_another_error(client_class):
    failed = {"run_id": "run-1", "status": "failed", "error": "declined", "error_code": "CARD"}
    gateway = Gateway(result=[httpx.Response(500, json=failed)])
    result = await call(client_class, gateway, "get_result", "run-1")
    assert result.status is RunStatus.FAILED and result.is_error
    assert (result.error.code, result.error.message) == ("CARD", "declined")


@pytest.mark.parametrize("status_code", [500, 502, 504])
async def test_get_result_still_raises_another_error_that_is_not_json(client_class, status_code):
    gateway = Gateway(result=[httpx.Response(status_code, content=b"<html>")])
    with pytest.raises(httpx.HTTPStatusError, match=str(status_code)):
        await call(client_class, gateway, "get_result", "run-1")
