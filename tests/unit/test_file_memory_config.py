"""FileMemory's checks: a mistake raises when the agent is declared, naming
the field, and nothing registers."""

import pytest

from agnt5 import Agent
from agnt5.agent import AgentRegistry
from agnt5.agent.file_memory import DEFAULT_STARTER_FILES, FileMemory
from agnt5.agent.file_memory.config import Offload
from agnt5.lm import GenerateResponse, LanguageModel, TokenUsage


class _Model(LanguageModel):
    async def generate(self, request):  # pragma: no cover - never called
        return GenerateResponse(text="", usage=TokenUsage(0, 0, 0))

    async def stream(self, request):  # pragma: no cover - never called
        raise NotImplementedError
        yield


@pytest.fixture(autouse=True)
def _clear_registry():
    AgentRegistry.clear()
    yield
    AgentRegistry.clear()


def declare(memory: FileMemory) -> Agent:
    return Agent(name="support", model=_Model(), instructions="Help.", per="user", memory=memory)


@pytest.mark.parametrize(
    "memory, field",
    [
        (FileMemory(roots=("notes",)), "roots"),
        (FileMemory(roots=("memory/", "")), "roots"),
        (FileMemory(starter_files={"memory/bad path.md": "# x\n"}), "starter_files"),
        (FileMemory(starter_files={"memory//index.md": "# x\n"}), "starter_files"),
        (FileMemory(starter_files={"memory/index.md": 3}), "starter_files"),
        (FileMemory(starter_files={"elsewhere/index.md": "# x\n"}), "starter_files"),
        (FileMemory(core_files=("memory/../secrets.md",)), "core_files"),
        (FileMemory(core_files=("m" * 201,)), "core_files"),
        (FileMemory(budget_tokens=0), "budget_tokens"),
        (FileMemory(budget_tokens=True), "budget_tokens"),
        (FileMemory(offload=Offload(threshold_bytes=1023)), "threshold_bytes"),
        (FileMemory(offload=Offload(threshold_bytes=2048.0)), "threshold_bytes"),
        (FileMemory(offload=Offload(durable="yes")), "durable"),
        (FileMemory(offload=16384), "offload"),
    ],
)
def test_a_field_out_of_range_raises_naming_it(memory, field):
    with pytest.raises(ValueError, match=field):
        declare(memory)
    assert AgentRegistry.get("support") is None


def test_the_defaults_and_a_custom_layout_pass():
    declare(FileMemory())
    AgentRegistry.clear()
    declare(
        FileMemory(
            roots=("notes/",),
            starter_files={"notes/main.md": "# Main notes\n"},
            core_files=("notes/main.md",),
            budget_tokens=1,
        )
    )


def test_outside_is_always_a_root():
    assert FileMemory(roots=("notes/",), offload=None).memory_roots == ("notes/", "outside/")
    # While offloading is on, the model can read what a pointer names.
    assert FileMemory(roots=("notes/",)).memory_roots == ("notes/", "outside/", "offload/")
    assert FileMemory().memory_roots == ("memory/", "threads/", "outside/", "offload/")


def test_every_default_is_one_python_311_takes():
    # Python 3.11's dataclasses refuse a default they can't hash, so a
    # mapping default must come from a factory.
    import dataclasses

    from agnt5.agent.file_memory.config import Consolidation, Offload

    for cls in (FileMemory, Consolidation, Offload):
        for field in dataclasses.fields(cls):
            if field.default is not dataclasses.MISSING:
                hash(field.default)
    assert FileMemory().starter_files == DEFAULT_STARTER_FILES
