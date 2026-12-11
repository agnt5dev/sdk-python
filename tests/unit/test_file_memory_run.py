"""Memory's start step: the starter files, then the loaded block."""

from agnt5.agent.file_memory.config import DEFAULT_STARTER_FILES, FileMemory
from agnt5.agent.file_memory.run import MemoryRun


def memory_run(ctx, memory=None, thread_id="thread-1") -> MemoryRun:
    return MemoryRun(memory or FileMemory(), ctx, who="the user", thread_id=thread_id)


async def test_missing_starter_files_are_created_with_their_first_line(instance_turn, state_engine):
    with instance_turn() as ctx:
        await memory_run(ctx).start()

    assert {key: state_engine.value(key) for key in state_engine.values} == dict(
        DEFAULT_STARTER_FILES
    )
    assert DEFAULT_STARTER_FILES["memory/index.md"] == (
        "# One line per file, with its path and what it holds.\n"
    )
    assert DEFAULT_STARTER_FILES["memory/profile.md"] == (
        "# Stable facts about the people you work for, and what they prefer.\n"
    )
    assert DEFAULT_STARTER_FILES["memory/notes.md"] == (
        "# What you learned: corrections, facts and decisions.\n"
    )
    # Each is created only when it has no value.
    creates = [change for change in state_engine.changes if change["op"] == "set"]
    assert all(change["expect_new"] for change in creates)


async def test_a_starter_file_with_a_value_is_never_overwritten(instance_turn, state_engine):
    state_engine.api_set("memory/profile.md", "set by a person\n")
    state_engine.api_set("memory/notes.md", "")

    with instance_turn() as ctx:
        await memory_run(ctx).start()

    assert state_engine.value("memory/profile.md") == "set by a person\n"
    assert state_engine.value("memory/notes.md") == ""
    assert [change["key"] for change in state_engine.changes] == ["memory/index.md"]


async def test_a_starter_file_that_appears_meanwhile_is_left(instance_turn, state_engine):
    original = state_engine._decide

    def racing(run_id, run, request):
        # A person sets the profile between the start step's read and its set.
        if request["key"] == "memory/profile.md" and "memory/profile.md" not in state_engine.values:
            state_engine.api_set("memory/profile.md", "raced in\n")
        return original(run_id, run, request)

    state_engine._decide = racing
    with instance_turn() as ctx:
        await memory_run(ctx).start()

    assert state_engine.value("memory/profile.md") == "raced in\n"


async def test_the_block_shows_the_starter_files_this_run_created(instance_turn):
    with instance_turn(thread_id="t-9") as ctx:
        run = memory_run(ctx, thread_id="t-9")
        await run.start()

    assert run.block.startswith("# Loaded memory\n\nConversation id: t-9\n\n")
    assert '<file path="memory/index.md" bytes="57">\n# One line per file' in run.block
    assert run.block.endswith('<file path="threads/t-9/summary.md" status="not written yet"/>')


async def test_a_thread_id_that_isnt_a_key_part_loads_no_summary(instance_turn):
    with instance_turn(thread_id="cron:x:2026") as ctx:
        run = memory_run(ctx, thread_id="cron:x:2026")
        await run.start()

    assert "summary.md" not in run.block


async def test_an_api_edit_after_start_reaches_memory_read_and_the_next_block(
    instance_turn, state_engine
):
    from agnt5.agent.file_memory.tools import build_tools

    tools = {tool.name: tool for tool in build_tools(FileMemory().memory_roots)}
    with instance_turn(run_id="61676e35-0100-8000-8000-0000000000b1") as ctx:
        run = memory_run(ctx)
        await run.start()
        state_engine.api_set("memory/profile.md", "- Dana prefers email\n")
        assert await tools["memory_read"].handler(ctx, path="memory/profile.md") == (
            "- Dana prefers email\n"
        )
        # This run's block was read at its start, and doesn't change.
        assert "Dana" not in run.block

    with instance_turn(run_id="61676e35-0100-8000-8000-0000000000b2") as ctx:
        run = memory_run(ctx)
        await run.start()
    assert "- Dana prefers email\n</file>" in run.block


async def test_the_index_is_read_for_the_file_list_even_when_it_isnt_a_core_file(
    instance_turn, state_engine
):
    state_engine.api_set("memory/index.md", "- memory/a.md: A\n")
    state_engine.api_set("memory/a.md", "a")
    state_engine.api_set("memory/b.md", "b")
    with instance_turn() as ctx:
        run = memory_run(ctx, memory=FileMemory(core_files=()))
        await run.start()

    assert "- memory/b.md," in run.block
    assert "- memory/a.md," not in run.block
