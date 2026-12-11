"""The six file tools against ``ctx.state`` in an instance run.

The runtime behind the native worker is ``FakeStateEngine`` (conftest), so
each tool's ``ctx.state`` call is decided as the runtime's fold decides it.
The exact result texts are in the conformance fixtures.
"""

import pytest

from agnt5.agent.file_memory.config import FileMemory
from agnt5.agent.file_memory.tools import TOOL_NAMES, build_tools


@pytest.fixture
def tools():
    return {tool.name: tool for tool in build_tools(FileMemory().memory_roots)}


async def test_the_six_tools_are_in_order():
    assert [tool.name for tool in build_tools(FileMemory().memory_roots)] == list(TOOL_NAMES)
    assert TOOL_NAMES == (
        "memory_read",
        "memory_edit",
        "memory_append",
        "memory_write",
        "memory_list",
        "memory_delete",
    )


async def test_a_file_written_is_the_keys_value_and_back(tools, instance_context, state_engine):
    ctx = instance_context()

    await tools["memory_write"].handler(ctx, path="memory/notes.md", content="- EUR\n")
    assert await ctx.state.get("memory/notes.md") == "- EUR\n"
    assert state_engine.value("memory/notes.md") == "- EUR\n"

    # A value code or a person sets at the path is what memory_read returns.
    state_engine.api_set("memory/profile.md", "- Dana is the account manager\n")
    assert (
        await tools["memory_read"].handler(ctx, path="memory/profile.md")
        == "- Dana is the account manager\n"
    )


async def test_a_path_outside_the_roots_calls_nothing(tools, instance_context, state_engine):
    ctx = instance_context()
    state_engine.api_set("orders/4412", "kept")
    reads_before = len(state_engine.reads)

    for name, arguments in [
        ("memory_read", {"path": "orders/4412"}),
        ("memory_edit", {"path": "orders/4412", "old_text": "kept", "new_text": "x"}),
        ("memory_append", {"path": "orders/4412", "text": "x"}),
        ("memory_write", {"path": "orders/4412", "content": "x"}),
        ("memory_list", {"prefix": "orders/"}),
        ("memory_delete", {"path": "orders/4412"}),
    ]:
        result = await tools[name].handler(ctx, **arguments)
        assert result.startswith("orders/"), name
        assert "memory/, threads/, outside/, offload/" in result, name

    assert state_engine.changes == []
    assert len(state_engine.reads) == reads_before
    assert state_engine.value("orders/4412") == "kept"


async def test_edit_and_append_land_on_the_key(tools, instance_context, state_engine):
    ctx = instance_context()
    state_engine.api_set("memory/notes.md", "- Ships from Berlin\n")

    await tools["memory_edit"].handler(
        ctx, path="memory/notes.md", old_text="Berlin", new_text="Hamburg"
    )
    await tools["memory_append"].handler(ctx, path="memory/notes.md", text="- Net 30\n")
    await tools["memory_append"].handler(ctx, path="memory/topics/apollo.md", text="# Apollo\n")

    assert state_engine.value("memory/notes.md") == "- Ships from Hamburg\n- Net 30\n"
    assert state_engine.value("memory/topics/apollo.md") == "# Apollo\n"


async def test_list_and_delete(tools, instance_context, state_engine):
    ctx = instance_context()
    state_engine.api_set("memory/notes.md", "n")
    state_engine.api_set("memory/topics/old.md", "o")
    state_engine.api_set("orders/4412", "x")

    listing = await tools["memory_list"].handler(ctx)
    assert listing == "memory/notes.md\t3 bytes\nmemory/topics/old.md\t3 bytes"

    assert await tools["memory_delete"].handler(ctx, path="memory/topics/old.md") == (
        "Deleted memory/topics/old.md."
    )
    assert "memory/topics/old.md" not in state_engine.values
    assert await tools["memory_delete"].handler(ctx, path="memory/topics/old.md") == (
        "memory/topics/old.md doesn't exist, so nothing was deleted."
    )


async def test_listing_never_reads_a_value(tools, instance_context, state_engine):
    ctx = instance_context()
    state_engine.api_set("memory/notes.md", "n")

    await tools["memory_list"].handler(ctx, prefix="memory/")
    await tools["memory_delete"].handler(ctx, path="memory/missing.md")

    assert all(read["with_values"] is False for read in state_engine.reads)


async def test_no_tool_passes_expect_version(tools, instance_context, state_engine):
    ctx = instance_context()
    state_engine.api_set("memory/notes.md", "a\n")

    await tools["memory_edit"].handler(ctx, path="memory/notes.md", old_text="a", new_text="b")
    await tools["memory_append"].handler(ctx, path="memory/notes.md", text="c\n")
    await tools["memory_write"].handler(ctx, path="memory/other.md", content="d")
    await tools["memory_delete"].handler(ctx, path="memory/other.md")

    assert [change["op"] for change in state_engine.changes] == ["edit", "append", "set", "delete"]
    for change in state_engine.changes:
        assert change["expect_version"] is None
        assert change["expect_new"] is False


async def test_an_edit_made_since_the_run_read_the_file_is_kept(
    tools, instance_context, state_engine
):
    ctx = instance_context()
    state_engine.api_set("memory/notes.md", "- one\n")
    await tools["memory_read"].handler(ctx, path="memory/notes.md")

    # A person adds a line after the run read the file.
    state_engine.api_set("memory/notes.md", "- one\n- from Studio\n")
    await tools["memory_edit"].handler(ctx, path="memory/notes.md", old_text="one", new_text="1")
    await tools["memory_append"].handler(ctx, path="memory/notes.md", text="- two\n")

    assert state_engine.value("memory/notes.md") == "- 1\n- from Studio\n- two\n"


async def test_a_refusal_reaches_the_model_as_a_result_and_changes_nothing(
    tools, instance_context, state_engine
):
    ctx = instance_context()
    state_engine.api_set("memory/notes.md", "- Berlin\n- Berlin\n")

    result = await tools["memory_edit"].handler(
        ctx, path="memory/notes.md", old_text="Berlin", new_text="Hamburg"
    )
    assert result == (
        "The text to replace appears 2 times in memory/notes.md. Include more of the "
        "surrounding text so it appears once. Nothing changed."
    )
    result = await tools["memory_edit"].handler(
        ctx, path="memory/notes.md", old_text="- Berlin\n- Berlin", new_text="- Hamburg"
    )
    assert result == "Edited memory/notes.md."
    assert state_engine.value("memory/notes.md") == "- Hamburg\n"


class _Unreachable:
    """``ctx.state`` when the state can't be reached: every call fails with
    an error that isn't a refusal."""

    def __getattr__(self, name):
        from agnt5.exceptions import AgentStateError

        async def fail(*args, **kwargs):
            raise AgentStateError("the state can't be reached", reason="unavailable")

        return fail


async def test_a_state_error_that_isnt_a_refusal_fails_the_tool_call(tools):
    from types import SimpleNamespace

    from agnt5.exceptions import AgentStateError

    ctx = SimpleNamespace(state=_Unreachable())
    for name, arguments in [
        ("memory_read", {"path": "memory/notes.md"}),
        ("memory_edit", {"path": "memory/notes.md", "old_text": "a", "new_text": "b"}),
        ("memory_append", {"path": "memory/notes.md", "text": "x"}),
        ("memory_write", {"path": "memory/notes.md", "content": "x"}),
        ("memory_list", {"prefix": "memory/"}),
        ("memory_delete", {"path": "memory/notes.md"}),
    ]:
        with pytest.raises(AgentStateError):
            await tools[name].handler(ctx, **arguments)


async def test_memory_changes_no_key_outside_its_roots(instance_turn, state_engine):
    from agnt5.agent.file_memory.run import MemoryRun

    state_engine.api_set("orders/4412", "kept")
    state_engine.api_set("agnt5-memory/consolidation", {"rearm_bytes": 10})
    memory = FileMemory()
    tools = {tool.name: tool for tool in build_tools(memory.memory_roots)}
    paths = [
        "orders/4412",
        "agnt5-memory/consolidation",
        "memory/../orders/4412",
        "memoryx/notes.md",
        "/memory/notes.md",
        "memory/notes.md",
        "threads/t1/summary.md",
        "offload/lookup-1",
    ]

    with instance_turn() as ctx:
        await MemoryRun(memory, ctx, who="the user", thread_id="thread-1").start()
        # The start step reads the bookkeeping value; the tools never do.
        reads_before = len(state_engine.reads)
        for path in paths:
            await tools["memory_write"].handler(ctx, path=path, content="x")
            await tools["memory_append"].handler(ctx, path=path, text="y")
            await tools["memory_edit"].handler(ctx, path=path, old_text="x", new_text="z")
            await tools["memory_read"].handler(ctx, path=path)
            await tools["memory_delete"].handler(ctx, path=path)
        for prefix in ["", "orders/", "agnt5-memory/", "mem"]:
            listing = await tools["memory_list"].handler(ctx, prefix=prefix)
            assert "orders/4412" not in listing
            assert "agnt5-memory/consolidation" not in listing

    assert state_engine.changes, "the tools made changes under the roots"
    for change in state_engine.changes:
        assert any(change["key"].startswith(root) for root in memory.memory_roots), change
    assert state_engine.value("orders/4412") == "kept"
    assert state_engine.value("agnt5-memory/consolidation") == {"rearm_bytes": 10}
    assert not any(
        read["key"] in ("orders/4412", "agnt5-memory/consolidation")
        for read in state_engine.reads[reads_before:]
        if read.get("key")
    )


async def test_a_change_past_the_budget_is_accepted(instance_context, state_engine):
    memory = FileMemory(budget_tokens=1)
    tools = {tool.name: tool for tool in build_tools(memory.memory_roots)}
    ctx = instance_context()
    big = "x" * 10_000

    assert await tools["memory_write"].handler(ctx, path="memory/notes.md", content=big) == (
        "Wrote memory/notes.md."
    )
    assert state_engine.value("memory/notes.md") == big
