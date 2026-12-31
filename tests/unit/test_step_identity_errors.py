"""A resumed run gets a step's failure again as the error it first was, so a
retry loop that catches only some errors goes on as it did."""

import asyncio
import errno
import json
import logging
import socket
import ssl
import sys
import urllib.error

import pytest

from agnt5._step_identity import error_record, redact_text, restored_error
from agnt5.exceptions import (
    ActivationError,
    ActivationErrorCode,
    AgentInstanceError,
    CredentialBrokerError,
    InvalidDataContentError,
)

from .test_step_identity import NAME_KEYED, Clock, clock  # noqa: F401


class BusyError(Exception):
    def __init__(self, status, reason):
        super().__init__(f"{status}: {reason}")
        self.status = status
        self.reason = reason
        self.connection = object()
        self._token = "secret"


class VeryBusyError(BusyError):
    def __str__(self):
        return f"very busy, {self.status}"


class ClientError(Exception):
    """Its text comes from a response, which isn't saved."""

    def __init__(self, response):
        super().__init__("request failed")
        self.status = response["status"]
        self.response = response

    def __str__(self):
        return f"{self.response['status']} {self.response['reason']}"


async def times_out():
    async with asyncio.timeout(0):
        await asyncio.sleep(1)


def raises(error):
    async def fail():
        raise error

    return fail


@pytest.mark.parametrize("surface", NAME_KEYED)
@pytest.mark.parametrize(
    "fail, goes_on",
    [
        (raises(ValueError("declined")), lambda e: isinstance(e, ValueError)),
        (raises(KeyError("order")), lambda e: isinstance(e, KeyError) and e.args == ("order",)),
        (times_out, lambda e: isinstance(e, TimeoutError)),
        (
            raises(ConnectionResetError(errno.ECONNRESET, "reset by peer")),
            lambda e: isinstance(e, ConnectionError) and e.errno == errno.ECONNRESET,
        ),
        (raises(BusyError(429, "slow")), lambda e: isinstance(e, BusyError) and e.status == 429),
        (
            raises(VeryBusyError(503, "slow")),
            lambda e: isinstance(e, BusyError) and e.reason == "slow",
        ),
        (
            raises(ClientError({"status": 429, "reason": "slow"})),
            lambda e: isinstance(e, ClientError) and e.status == 429 and str(e) == "429 slow",
        ),
        (
            raises(AgentInstanceError("busy", code="busy", retryable=True)),
            lambda e: isinstance(e, AgentInstanceError) and e.retryable and e.code == "busy",
        ),
        (
            raises(ActivationError(ActivationErrorCode.PAYLOAD_CONFLICT, "busy", attempt=3)),
            lambda e: isinstance(e, ActivationError)
            and e.attempt == 3
            and e.code is ActivationErrorCode.PAYLOAD_CONFLICT,
        ),
        (
            raises(OSError(errno.ENOENT, "gone", "from", None, "to")),
            lambda e: isinstance(e, FileNotFoundError)
            and (e.filename, e.filename2) == ("from", "to"),
        ),
        (
            raises(OSError(errno.ENOENT, "gone", b"from")),
            lambda e: isinstance(e, FileNotFoundError) and e.errno == errno.ENOENT,
        ),
        (
            raises(CredentialBrokerError("busy", code="provider_busy", retryable=True)),
            lambda e: isinstance(e, CredentialBrokerError) and e.retryable,
        ),
    ],
    ids=[
        "builtin",
        "key",
        "timeout",
        "os",
        "own",
        "own message",
        "own text",
        "instance",
        "activation",
        "two files",
        "bytes",
        "sdk",
    ],
)
async def test_a_retry_loop_still_knows_its_error(clock, surface, fail, goes_on):  # noqa: F811
    attempts = []

    async def charge():
        attempts.append(1)
        if len(attempts) == 1:
            await fail()
        return "charged"

    async def body(run, ctx):
        while True:
            try:
                charged = await ctx.step("charge", charge)
            except Exception as error:
                if not goes_on(error):
                    raise
            else:
                run.point()
                return charged

    assert await surface(clock, body, crash_after=1).finish() == "charged"
    assert len(attempts) == 2


@pytest.mark.parametrize("surface", NAME_KEYED)
async def test_collected_errors_stay_with_their_items(clock, surface):  # noqa: F811
    ran = []

    async def body(run, ctx):
        results = []
        for item in "abc":

            async def charge(item=item):
                ran.append(item)
                if item == "a":
                    raise BusyError(429, "slow")
                return f"charged {item}"

            try:
                results.append(await ctx.step("charge", charge))
            except BusyError as error:
                results.append(str(error))
        run.point()
        return results

    output = await surface(clock, body, crash_after=1).finish()
    assert output == ["429: slow", "charged b", "charged c"]
    assert ran == ["a", "b", "c"]


@pytest.mark.parametrize("surface", NAME_KEYED)
async def test_an_item_after_a_given_up_one_keeps_its_result(clock, surface):  # noqa: F811
    ran = []

    async def body(run, ctx):
        results = []
        for item in "ab":

            async def charge(item=item):
                ran.append(item)
                if item == "a":
                    raise BusyError(429, "slow")
                return f"charged {item}"

            for _ in range(3):
                try:
                    results.append(await ctx.step("charge", charge))
                    break
                except BusyError as error:
                    if error.status != 429:
                        raise
            else:
                results.append(f"{item} given up")
        run.point()
        return results

    output = await surface(clock, body, crash_after=1).finish()
    assert output == ["a given up", "charged b"]
    assert ran == ["a", "a", "a", "b"]


def test_an_error_with_no_text_can_be_saved():
    error = ClientError({"status": 429})
    restored = restored_error(json.loads(json.dumps(error_record(error))))
    assert isinstance(restored, ClientError) and restored.status == 429
    assert str(restored) == ""
    # A step can end with an error it got from another step.
    again = restored_error(error_record(restored))
    assert isinstance(again, ClientError) and again.status == 429


@pytest.mark.parametrize("surface", NAME_KEYED)
async def test_an_error_whose_class_is_gone_is_logged(clock, surface, caplog):  # noqa: F811
    class LocalError(Exception):
        """Defined inside a function, so nothing can look it up."""

    attempts = []

    async def charge():
        attempts.append(1)
        if len(attempts) == 1:
            raise LocalError("secret detail")
        return "charged"

    async def body(run, ctx):
        while True:
            try:
                charged = await ctx.step("charge", charge)
            except Exception as error:
                assert str(error) == "secret detail"
            else:
                run.point()
                return charged

    with caplog.at_level(logging.WARNING, "agnt5._step_identity"):
        assert await surface(clock, body, crash_after=1).finish() == "charged"
    warned = [r.getMessage() for r in caplog.records if r.name == "agnt5._step_identity"]
    assert len(warned) == 1 and "'charge'" in warned[0] and "LocalError" in warned[0]
    assert "secret detail" not in caplog.text


LEAK = "sk-leaked"


class RequestError(Exception):
    def __init__(self):
        super().__init__("status 429")
        self.status = 429
        self.retryable = True
        self.detail = "é" * 1000
        self.keyboard = "en"
        self.monkey = "no"
        self.headers = {"Authorization": f"Bearer {LEAK}"}
        self.tags = [LEAK]
        self.response = object()
        self._note = LEAK
        for name in ("api_key", "apiKey", "APIKey", "key", "access_token", "clientSecret"):
            setattr(self, name, LEAK)
        for name in ("PASSWORD", "authorization", "set_cookie", "credentials"):
            setattr(self, name, LEAK)


@pytest.mark.parametrize("surface", NAME_KEYED)
async def test_a_checkpoint_holds_no_credentials_of_an_error(clock, surface):  # noqa: F811
    """It is part of the run's record, so it holds no more than a retry loop needs."""
    attempts = []

    async def charge():
        attempts.append(1)
        if len(attempts) == 1:
            raise RequestError
        return "charged"

    restored = []

    async def body(run, ctx):
        while True:
            try:
                charged = await ctx.step("charge", charge)
            except RequestError as error:
                restored.append(error)
                assert error.status == 429 and error.retryable is True
            else:
                run.point()
                return charged

    run = surface(clock, body, crash_after=1)
    crashed = run.crashed

    def check(ctx):
        crashed(ctx)
        saved = json.dumps(run.saved)
        assert "RequestError" in saved and LEAK not in saved

    run.crashed = check
    assert await run.finish() == "charged"
    assert vars(restored[-1]) == {
        "status": 429,
        "retryable": True,
        "detail": "é" * 512,
        "keyboard": "en",
        "monkey": "no",
    }


# These cases are the same in every AGNT5 SDK.
REDACTED = {
    'Get "https://api.example.com/v1?api_key=s3cret&model=x": EOF': 'Get "https://api.example.com/v1?api_key=REDACTED&model=x": EOF',
    "https://x.example/?model=x&Access-Token=a&APIKey=c": "https://x.example/?model=x&Access-Token=REDACTED&APIKey=REDACTED",
    "https://x.example/?api%5Fkey=s3cret": "https://x.example/?api%5Fkey=REDACTED",
    "https://x.example/cb#access_token=s3cret&state=1": "https://x.example/cb#access_token=REDACTED&state=1",
    "https://x.example/?monkey=1&keyboard=en&token=": "https://x.example/?monkey=1&keyboard=en&token=",
    "https://x.example/f?se=1&sig=s3cret&design=x": "https://x.example/f?se=1&sig=REDACTED&design=x",
    "https://x.example/f?X-Amz-Signature=s3cret": "https://x.example/f?X-Amz-Signature=REDACTED",
    "dial host=x;Password=s3cret;db=y": "dial host=x;Password=REDACTED;db=y",
    "postgres://user:p@ss@db.example.com/x failed": "postgres://REDACTED@db.example.com/x failed",
    "https://x.example/@name?x=1": "https://x.example/@name?x=1",
    "401 for Authorization: Bearer abc.def-123": "401 for Authorization: REDACTED",
    "bearer a1 and BASIC dXNlcjpwYXNz rejected": "bearer REDACTED and BASIC REDACTED rejected",
    "https://x.example/?authorization=Bearer s3cret": "https://x.example/?authorization=REDACTED REDACTED",
    "missing bearer token": "missing bearer token",
    "X-Api-Key: s3cret one\nstatus 401": "X-Api-Key: REDACTED\nstatus 401",
    "sent Authorization: ApiKey s3cret, got 401": "sent Authorization: REDACTED",
    "request failed: X-Api-Key: s3cret": "request failed: X-Api-Key: REDACTED",
    "https://x.example/?next=https://y.example/?token=s3cret": "https://x.example/?next=https://y.example/?token=REDACTED",
    "proxy-authorization:s3cret": "proxy-authorization:REDACTED",
    "Set-Cookie: sid=s3cret; Path=/": "Set-Cookie: REDACTED",
    '{"x-auth-token": "s3\\"cret", "id": 7}': '{"x-auth-token": "REDACTED", "id": 7}',
    "{'Cookie': 'sid=s3cret', 'id': 7}": "{'Cookie': 'REDACTED', 'id': 7}",
    "map[Cookie:[a=s3cret; b=c] Id:[7] X-Api-Key:[s3cret]]": "map[Cookie:[REDACTED] Id:[7] X-Api-Key:[REDACTED]]",
    '"Set-Cookie": [\n"a=s3cret",\n"b=c"\n], 7': '"Set-Cookie": [REDACTED], 7',
    'X-Api-Key: "s3cret': 'X-Api-Key: "REDACTED',
    "map[Cookie:[] X-Request-Id:[7]]": "map[Cookie:[] X-Request-Id:[7]]",
    "missing cookie: ": "missing cookie: ",
    "unexpected token: x": "unexpected token: x",
    "invalid api key: check the settings": "invalid api key: check the settings",
    "Basic authentication failed: é": "Basic authentication failed: é",
    "": "",
}


@pytest.mark.parametrize(("text", "redacted"), REDACTED.items())
def test_secrets_in_a_text_are_redacted(text, redacted):
    assert redact_text(text) == redacted
    assert redact_text(redacted) == redacted


class LinkError(Exception):
    """Its text comes from a field."""

    def __init__(self, url):
        super().__init__(url)
        self.url = url

    def __str__(self):
        return f"no answer from {self.url}"


@pytest.mark.parametrize(
    "error",
    [
        LinkError(f"https://x.example/?api_key={LEAK}"),
        LinkError(f"https://x.example/{'é' * 5000}?token={LEAK}"),
        KeyError(f"https://x.example/?api_key={LEAK}"),
        ValueError(f"Basic {LEAK}1", "two"),
        OSError(errno.ENOENT, "gone", f"ftp://user:{LEAK}@x.example/file"),
        CredentialBrokerError(f"refused Bearer {LEAK}1", code="refused"),
        InvalidDataContentError(f"https://x.example/?token={LEAK}"),
    ],
    ids=lambda error: type(error).__name__,
)
def test_a_redacted_error_keeps_its_class(error):
    record = error_record(error)
    assert LEAK not in json.dumps(record) and len(record["message"].encode()) <= 4096
    restored = restored_error(json.loads(json.dumps(record)))
    assert isinstance(restored, type(error))
    assert str(restored) == record["message"]


def saved_and_restored(error):
    return restored_error(json.loads(json.dumps(error_record(error))))


def alike(one, other):
    return (
        type(one) is type(other)
        and str(one) == str(other)
        and all(
            getattr(one, name) == getattr(other, name)
            for name in ("args", "errno", "strerror", "filename")
        )
    )


def cert_error():
    error = ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] expired")
    error.library, error.reason, error.verify_code = "SSL", "CERTIFICATE_VERIFY_FAILED", 10
    return error


@pytest.mark.parametrize(
    "error",
    [
        socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution"),
        socket.herror(2, "Host name lookup failure"),
        cert_error(),
        ssl.SSLError("the read operation timed out"),
        TimeoutError("timed out"),
        urllib.error.URLError("no host given"),
    ],
    ids=lambda error: type(error).__name__,
)
def test_a_standard_library_error_comes_back_as_it_was(error):
    restored = saved_and_restored(error)
    assert alike(restored, error) and vars(restored) == vars(error)


class DiskError(OSError):
    """An OSError with a constructor and a text of its own."""

    def __init__(self, disk, code):
        super().__init__(code, "disk failed")
        self.disk = disk
        self._handle = object()

    def __str__(self):
        return f"{self.disk}: {self.strerror}"


def test_a_class_built_on_oserror_keeps_its_errno():
    restored = saved_and_restored(DiskError("sda", errno.EIO))
    assert type(restored) is DiskError and str(restored) == "sda: disk failed"
    assert (restored.errno, restored.disk) == (errno.EIO, "sda")


@pytest.mark.parametrize(
    "reason",
    [
        socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution"),
        ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused"),
        TimeoutError("timed out"),
    ],
    ids=lambda error: type(error).__name__,
)
def test_a_url_error_keeps_the_error_it_wraps(reason):
    restored = saved_and_restored(urllib.error.URLError(reason))
    assert type(restored) is urllib.error.URLError
    assert str(restored) == str(urllib.error.URLError(reason))
    assert alike(restored.reason, reason) and restored.args == (restored.reason,)


@pytest.mark.parametrize(
    "reason",
    [
        ValueError("bad port"),
        BusyError(429, "slow"),
        DiskError("sda", errno.EIO),
        FileNotFoundError(errno.ENOENT, "gone", "/home/me/file"),
        cert_error(),
        ConnectionRefusedError(errno.ECONNREFUSED, f"refused Bearer {LEAK}1"),
        ConnectionRefusedError(errno.ECONNREFUSED, "é" * 5000),
        urllib.error.URLError(ConnectionRefusedError(errno.ECONNREFUSED, "refused")),
        None,
    ],
    ids=lambda error: type(error).__name__,
)
def test_a_url_error_that_wraps_anything_else_is_lost(reason):
    record = error_record(urllib.error.URLError(reason))
    assert LEAK not in json.dumps(record) and "reason" not in record
    assert restored_error(record) is None


def test_an_http_error_is_not_a_url_error_and_saves_no_headers():
    headers = {"Authorization": f"Bearer {LEAK}1", "X-Trace": "in-a-header"}
    error = urllib.error.HTTPError("https://x.example/", 429, "slow down", headers, None)
    record = error_record(error)
    assert LEAK not in json.dumps(record) and "in-a-header" not in json.dumps(record)
    restored = restored_error(json.loads(json.dumps(record)))
    assert type(restored) is urllib.error.HTTPError
    assert (restored.code, restored.reason) == (429, "slow down")


@pytest.mark.parametrize("surface", NAME_KEYED)
async def test_text_that_is_not_unicode_leaves_the_steps_own_error(clock, surface):  # noqa: F811
    broken = BusyError(429, "bad \ud800 text")

    async def fail():
        raise broken

    async def body(run, ctx):
        try:
            await ctx.step("charge", fail)
        except BusyError as error:
            assert error is broken or run.points
        run.point()
        return "handled"

    assert await surface(clock, body, crash_after=1).finish() == "handled"


def test_a_record_never_loads_a_module():
    module = "wave"
    sys.modules.pop(module, None)
    error = restored_error({"message": "bad", "type": "Error", "class": f"{module}:Error"})
    assert module not in sys.modules
    assert error is None


@pytest.mark.parametrize(
    "record",
    [
        {"message": "m", "type": "Popen", "class": "subprocess:Popen"},
        {"message": "m", "type": "SystemExit"},
        {"message": "m", "type": "ExceptionGroup"},
        {"message": "m", "class": "no.such:Thing"},
    ],
)
def test_an_error_that_cannot_be_made_again_is_none(record):
    assert restored_error(record) is None
