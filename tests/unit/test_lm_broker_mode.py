"""Model keys held by AGNT5's credential broker instead of the worker.

The native language model builds its provider from the environment. With
AGNT5_MODEL_KEYS=broker, a broker URL and no provider key, it builds a
provider that sends the worker's credentials token to the broker; a key in the
environment always gives the direct provider.
"""

import asyncio
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

core = pytest.importorskip("agnt5._core")


def _generate(provider="anthropic", model="claude-sonnet-4-5"):
    async def call():
        # The native call needs a running event loop to hand its future to.
        lm = core.LanguageModel(core.LanguageModelConfig(default_model=model, default_provider=provider))
        return await lm.generate("hi", model=model, provider=provider)

    return asyncio.run(call())


class _Recorder(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get("content-length", 0)))
        _Recorder.seen.append((self.path, self.headers.get("x-api-key")))
        body = b'{"type":"error","error":{"type":"invalid_request_error","message":"refused by the test"}}'
        self.send_response(400)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def stub():
    _Recorder.seen = []
    server = HTTPServer(("127.0.0.1", 0), _Recorder)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "AGNT5_MODEL_KEYS", "AGNT5_CREDENTIAL_BROKER_URL"):
        monkeypatch.delenv(name, raising=False)


def test_without_a_key_or_broker_the_provider_asks_for_the_key():
    with pytest.raises(Exception, match="ANTHROPIC_API_KEY"):
        _generate()


def test_broker_mode_builds_a_provider_without_a_key(monkeypatch, stub):
    monkeypatch.setenv("AGNT5_MODEL_KEYS", "broker")
    monkeypatch.setenv("AGNT5_CREDENTIAL_BROKER_URL", stub)
    # No workload identity here, so the call stops at the token. Getting that
    # far, instead of asking for ANTHROPIC_API_KEY, shows the broker provider
    # was built; nothing reaches the broker without a token.
    with pytest.raises(Exception) as raised:
        _generate()
    assert "ANTHROPIC_API_KEY" not in str(raised.value)
    assert "workload identity" in str(raised.value)
    assert _Recorder.seen == []


def test_a_key_in_the_environment_keeps_the_direct_provider(monkeypatch, stub):
    monkeypatch.setenv("AGNT5_MODEL_KEYS", "broker")
    monkeypatch.setenv("AGNT5_CREDENTIAL_BROKER_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-direct")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", stub)
    with pytest.raises(Exception):
        _generate()
    assert _Recorder.seen == [("/v1/messages", "sk-ant-direct")]
