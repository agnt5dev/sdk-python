"""The loaded block: what it lists, and that it is a function of the state
and the thread only. Its exact text is in the block fixtures."""

import random

from agnt5.agent.file_memory.block import ListedFile, render_block
from agnt5.agent.file_memory.config import FileMemory
from agnt5.agent.file_memory.run import MemoryRun

CORE = ("memory/index.md", "memory/profile.md", "memory/notes.md", "threads/t1/summary.md")


def listing(values, ephemeral=()):
    return [
        ListedFile(key, len(repr(value)), ephemeral=key in ephemeral)
        for key, value in sorted(values.items())
    ]


def render(values, *, budget_bytes=32_000, ephemeral=(), core=CORE, **options):
    return render_block(
        thread_id="t1",
        core_paths=core,
        listing=listing(values, ephemeral),
        values={key: value for key, value in values.items() if key not in ephemeral},
        budget_bytes=budget_bytes,
        **options,
    )


def test_files_the_index_names_arent_listed():
    block = render(
        {
            "memory/index.md": "- memory/projects/apollo.md: the Apollo rollout\n",
            "memory/projects/apollo.md": "# Apollo\n",
            "memory/projects/zeus.md": "# Zeus\n",
        }
    )
    assert "- memory/projects/zeus.md," in block.text
    assert "- memory/projects/apollo.md," not in block.text


def test_ephemeral_files_arent_listed():
    block = render(
        {"memory/index.md": "# Index\n", "offload/lookup-0123456789ab": "big"},
        ephemeral=("offload/lookup-0123456789ab",),
    )
    assert "offload/" not in block.text
    assert "Other files" not in block.text


def test_core_files_arent_listed_but_other_threads_summaries_are():
    block = render(
        {
            "memory/index.md": "# Index\n",
            "threads/t1/summary.md": "# This thread\n",
            "threads/t2/summary.md": "# Another thread\n",
        }
    )
    assert "- threads/t2/summary.md," in block.text
    assert "- threads/t1/summary.md," not in block.text


def test_same_state_same_thread_same_block_bytes():
    values = {f"memory/topics/{n}.md": f"# {n}\n" * n for n in range(70)}
    values["memory/index.md"] = "# Index\n"
    first = render(values, budget_bytes=4_000)
    shuffled = list(values.items())
    random.Random(3).shuffle(shuffled)
    second = render_block(
        thread_id="t1",
        core_paths=CORE,
        listing=[ListedFile(key, len(repr(value))) for key, value in shuffled],
        values=dict(shuffled),
        budget_bytes=4_000,
    )
    assert first.text.encode() == second.text.encode()


def test_the_block_never_passes_its_budget():
    rng = random.Random(7)
    for _ in range(300):
        values = {"memory/index.md": "# Index\n"}
        for n in range(rng.randrange(0, 80)):
            values[f"memory/f{n}.md"] = "x" * rng.randrange(0, 3_000)
        for path in CORE[1:]:
            if rng.random() < 0.7:
                values[path] = "y" * rng.randrange(0, 6_000)
        budget = rng.randrange(1_000, 20_000)
        block = render(values, budget_bytes=budget)
        assert len(block.text.encode()) <= budget


async def test_a_consolidation_runs_block_has_no_thread_summary(instance_turn, state_engine):
    state_engine.api_set("threads/t1/summary.md", "# The thread\n")
    with instance_turn(thread_id="t1") as ctx:
        run = MemoryRun(FileMemory(), ctx, who="the user", thread_id="t1", consolidation=True)
        block = await run._read_block()

    assert block.text.startswith("# Loaded memory\n\nConversation id: t1 (consolidation)\n\n")
    assert '<file path="threads/t1/summary.md"' not in block.text
    # It is still a file under the roots, so it is listed like any other.
    assert "- threads/t1/summary.md," in block.text
