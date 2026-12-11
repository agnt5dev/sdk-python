"""The file memory conformance fixtures: the exact text the model gets.

Each fixture in ``tests/fixtures/file_memory/`` holds the memory settings,
the run, the instance's state, and the calls, each with the state's answer
when it refuses and the exact text the model gets back. Some also hold the
expected memory instructions and loaded block, byte for byte.

The fixtures run the harness against an in-memory state that answers as the
fixture says, so they test memory's layer only. TypeScript and Go run the
same set once they have memory, so a wording change is a fixture change.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from agnt5.agent.file_memory.config import FileMemory, Offload
from agnt5.agent.file_memory.offload import Offloader
from agnt5.agent.file_memory.run import MemoryRun
from agnt5.agent.file_memory.text import memory_instructions, who_for
from agnt5.agent.file_memory.tools import build_tools
from agnt5.exceptions import StateConflictError, StateRefusedError
from agnt5.state import StateEntry, StateKeyInfo, StateWrite

FIXTURES = Path(__file__).parent.parent / "fixtures" / "file_memory"


def _size(value: Any) -> int:
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


class FixtureState:
    """``ctx.state`` as a fixture describes it: its values, and the answer
    the state gives a call the fixture says it refuses."""

    def __init__(self, entries: List[Dict[str, Any]]) -> None:
        self.values: Dict[str, Dict[str, Any]] = {}
        self.version = 0
        for entry in entries:
            self.version += 1
            self.values[entry["key"]] = {
                "value": entry["value"],
                "version": entry.get("version", self.version),
                "label": entry.get("label", "unknown"),
                "ephemeral": entry.get("ephemeral", False),
            }
        self.refusal: Optional[Dict[str, Any]] = None
        self.calls: List[tuple] = []

    def _refuse(self, key: str) -> None:
        refusal, self.refusal = self.refusal, None
        if refusal is not None:
            raise StateRefusedError(
                refusal.get("message", ""),
                reason=refusal["reason"],
                key=key,
                limit=refusal.get("limit"),
            )

    def _write(self, key: str, value: Any, ephemeral: Optional[bool] = None) -> StateWrite:
        current = self.values.get(key, {})
        if ephemeral is None:
            ephemeral = current.get("ephemeral", False)
        if not ephemeral:
            self.version += 1
        self.values[key] = {
            "value": value,
            "version": None if ephemeral else self.version,
            "label": "unknown",
            "ephemeral": ephemeral,
        }
        return StateWrite(key=key, version=None if ephemeral else self.version)

    async def get_entry(self, key: str) -> Optional[StateEntry]:
        self.calls.append(("get_entry", key))
        entry = self.values.get(key)
        if entry is None:
            return None
        return StateEntry(
            key=key,
            value=entry["value"],
            version=None if entry["ephemeral"] else entry["version"],
            label=entry["label"],
            ephemeral=entry["ephemeral"],
            named_key=None,
        )

    async def entries(self, prefix: str = "") -> List[StateKeyInfo]:
        self.calls.append(("entries", prefix))
        return [
            StateKeyInfo(
                key=key,
                size=_size(entry["value"]),
                version=None if entry["ephemeral"] else entry["version"],
                label=entry["label"],
                ephemeral=entry["ephemeral"],
            )
            for key, entry in sorted(self.values.items())
            if key.startswith(prefix)
        ]

    async def set(
        self, key: str, value: Any, *, ephemeral: bool = False, expect_version: Any = None
    ):
        self.calls.append(("set", key, expect_version))
        self._refuse(key)
        if expect_version == "new" and key in self.values:
            raise StateConflictError("exists", reason="exists", key=key)
        return self._write(key, value, ephemeral)

    async def edit(self, key: str, old_text: str, new_text: str, **options: Any):
        self.calls.append(("edit", key, options.get("expect_version")))
        self._refuse(key)
        current = self.values[key]["value"]
        return self._write(key, current.replace(old_text, new_text, 1))

    async def append(self, key: str, text: str):
        self.calls.append(("append", key, None))
        self._refuse(key)
        current = self.values.get(key, {}).get("value", "")
        return self._write(key, current + text)

    async def delete(self, key: str, *, expect_version: Any = None):
        self.calls.append(("delete", key, expect_version))
        self._refuse(key)
        self.values.pop(key, None)


class FixtureContext:
    def __init__(self, state: FixtureState) -> None:
        self.state = state


def _memory(fixture: Dict[str, Any]) -> FileMemory:
    settings = dict(fixture.get("memory") or {})
    for name in ("core_files", "roots"):
        if name in settings:
            settings[name] = tuple(settings[name])
    if isinstance(settings.get("offload"), dict):
        settings["offload"] = Offload(**settings["offload"])
    return FileMemory(**settings)


def _text(spec: Any) -> str:
    # A long text is written as a piece and how many times it repeats.
    return spec if isinstance(spec, str) else spec["repeat"] * spec["times"]


def _who(fixture: Dict[str, Any]) -> str:
    agent = fixture.get("agent") or {}
    return who_for(agent.get("per", "user"), agent.get("key_name"))


def _fixture_names() -> List[str]:
    return sorted(path.stem for path in FIXTURES.glob("*.json") if path.stem != "golden_requests")


@pytest.mark.parametrize("name", _fixture_names())
async def test_fixture(name: str):
    fixture = json.loads((FIXTURES / f"{name}.json").read_text())
    memory = _memory(fixture)
    expect = fixture.get("expect") or {}
    run = fixture.get("run") or {}

    if "instructions" in expect:
        assert memory_instructions(memory, who=_who(fixture)) == expect["instructions"]
    if "consolidation_instructions" in expect:
        from agnt5.agent.file_memory.consolidation import consolidation_instructions

        assert consolidation_instructions(memory) == expect["consolidation_instructions"]

    state = FixtureState(fixture.get("state") or [])
    ctx = FixtureContext(state)
    if "block" in expect:
        memory_run = MemoryRun(
            memory,
            ctx,
            who=_who(fixture),
            thread_id=run["thread_id"],
            consolidation=run.get("consolidation", False),
        )
        block = await memory_run._read_block()
        assert block.text == expect["block"]
        if "left_out_core" in expect:
            assert block.left_out_core == expect["left_out_core"]

    tools = {tool.name: tool for tool in build_tools(memory.memory_roots)}
    for call in fixture.get("calls") or []:
        state.refusal = call.get("answer")
        result = await tools[call["tool"]].handler(ctx, **call["arguments"])
        assert result == call["result"], call
        assert state.refusal is None or call.get("answer") is None or call.get("unused_answer")

    if "offloads" in fixture:
        offloader = Offloader(memory.offload, ctx, run_id=run["run_id"])
        for offload in fixture["offloads"]:
            state.refusal = offload.get("answer")
            text = _text(offload["text"])
            if "item_id" in offload:
                pointer = await offloader.event(offload["item_id"], text)
            else:
                pointer = await offloader.tool_result(
                    offload["tool"], offload["tool_call_id"], text
                )
            assert pointer == offload["pointer"]
        saved = {
            key: {"text": entry["value"], "ephemeral": entry["ephemeral"]}
            for key, entry in state.values.items()
            if key.startswith("offload/")
        }
        assert saved == {
            key: {"text": _text(entry["text"]), "ephemeral": entry["ephemeral"]}
            for key, entry in fixture["saved"].items()
        }

    if "state_after" in fixture:
        after = {key: entry["value"] for key, entry in state.values.items()}
        assert after == fixture["state_after"]


def test_every_fixture_is_valid_json_with_a_description():
    for name in _fixture_names():
        fixture = json.loads((FIXTURES / f"{name}.json").read_text())
        assert fixture.get("description"), name
