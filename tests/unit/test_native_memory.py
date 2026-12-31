"""AGNT5-native memory says so, once, when it can't be used."""

import logging
from types import SimpleNamespace

import pytest

from agnt5 import _core
from agnt5.memory import NativeMemoryService, native


async def _search(service):
    return await service.search(
        tenant_id="t", deployment_id="d", query="q", scope_filters=[("app", "a")]
    )


@pytest.fixture(autouse=True)
def fresh_warning(monkeypatch):
    monkeypatch.setattr(native, "_warned_unavailable", False)
    for name in ("OPENAI_API_KEY", "AGNT5_MODEL_KEYS", "AGNT5_MEMORY_FAILURE_POLICY"):
        monkeypatch.delenv(name, raising=False)


async def test_memory_without_an_embedder_warns_once(monkeypatch, caplog):
    monkeypatch.setenv("AGNT5_MEMORY_ENABLED", "true")
    caplog.set_level(logging.WARNING, logger="agnt5.memory.native")

    # Each run makes a service of its own.
    for _ in range(3):
        assert await _search(NativeMemoryService()) == []

    [warned] = [record for record in caplog.records if record.name == "agnt5.memory.native"]
    assert "OPENAI_API_KEY" in warned.getMessage()


async def test_memory_that_is_off_by_configuration_is_not_a_warning(monkeypatch, caplog):
    monkeypatch.delenv("AGNT5_MEMORY_ENABLED", raising=False)
    caplog.set_level(logging.WARNING, logger="agnt5.memory.native")
    assert await _search(NativeMemoryService()) == []
    assert caplog.records == []


async def test_memory_that_fails_to_start_warns(monkeypatch, caplog):
    async def from_env():
        raise ValueError("bad memory settings")

    monkeypatch.setattr(_core, "Agnt5MemoryRuntime", SimpleNamespace(from_env=from_env))
    caplog.set_level(logging.WARNING, logger="agnt5.memory.native")
    assert await _search(NativeMemoryService()) == []
    assert "bad memory settings" in caplog.text
