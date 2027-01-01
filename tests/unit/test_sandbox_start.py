"""A provider sandbox starts on first use, which several calls can make at once."""

import asyncio
from types import SimpleNamespace

import pytest

from agnt5 import sandbox_providers
from agnt5.sandbox import Sandbox


class Provider:
    def __init__(self) -> None:
        self.created = 0
        self.destroyed = []
        self.failures = 0
        self.go_on = asyncio.Event()

    async def create(self, _options):
        self.created += 1
        number = self.created
        await self.go_on.wait()
        if self.failures:
            self.failures -= 1
            raise RuntimeError("no capacity")
        return SimpleNamespace(sandbox_id=f"box-{number}")

    async def destroy(self, sandbox_id):
        self.destroyed.append(sandbox_id)


@pytest.fixture
def provider(monkeypatch):
    made = Provider()
    monkeypatch.setattr(sandbox_providers, "load_providers_from_env", lambda: {"fake": made})
    return made


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


async def test_calls_made_together_start_one_sandbox(provider):
    sandbox = Sandbox(provider="fake")
    starts = [asyncio.create_task(sandbox.start()) for _ in range(3)]
    await _settle()
    provider.go_on.set()
    await asyncio.gather(*starts)
    await sandbox.close()

    assert provider.created == 1
    assert provider.destroyed == ["box-1"]


async def test_a_failed_start_is_tried_again_by_the_next_call(provider):
    provider.failures = 1
    provider.go_on.set()
    sandbox = Sandbox(provider="fake")

    first, second = await asyncio.gather(
        sandbox.start(), sandbox.start(), return_exceptions=True
    )

    assert isinstance(first, RuntimeError)
    assert second is sandbox
    assert sandbox.sandbox_id == "box-2"


async def test_closing_during_a_start_destroys_what_it_made(provider):
    sandbox = Sandbox(provider="fake")
    start = asyncio.create_task(sandbox.start())
    await _settle()
    close = asyncio.create_task(sandbox.close())
    await _settle()
    provider.go_on.set()
    await asyncio.gather(start, close)

    assert provider.destroyed == ["box-1"]
