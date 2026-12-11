"""What a developer declares: ``FileMemory`` and its layout."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Optional, Sequence

#: The files memory creates in a new instance, each with a first line that
#: says what it holds. The memory instructions describe each file by it.
DEFAULT_STARTER_FILES: Mapping[str, str] = MappingProxyType(
    {
        "memory/index.md": "# One line per file, with its path and what it holds.\n",
        "memory/profile.md": (
            "# Stable facts about the people you work for, and what they prefer.\n"
        ),
        "memory/notes.md": "# What you learned: corrections, facts and decisions.\n",
    }
)

#: The thread's own summary, as a core file names it.
THREAD_SUMMARY = "threads/{thread_id}/summary.md"

DEFAULT_CORE_FILES: Sequence[str] = (
    "memory/index.md",
    "memory/profile.md",
    "memory/notes.md",
    THREAD_SUMMARY,
)

#: Always a root: the runtime stores content from outside there, and the
#: model must be able to read it.
OUTSIDE_ROOT = "outside/"

DEFAULT_ROOTS: Sequence[str] = ("memory/", "threads/", OUTSIDE_ROOT, "offload/")


@dataclass(frozen=True)
class FileMemory:
    """Memory a keyed agent's model keeps as files in its instance's durable
    state. Pass it as ``Agent(per=..., memory=FileMemory())``.

    Preview: it changes without notice. Until it keeps content from outside
    apart from what the model trusts, use it for agents whose input comes
    from the people they work for, not for agents that read untrusted
    outside content.

    Args:
        starter_files: Path to starting text. Each is created, when it has
            no value, at the start of an instance run, and never
            overwritten. Its first line is how the memory instructions
            describe it.
        core_files: The files the loaded block holds, in order.
            ``{thread_id}`` is the run's thread id. ``()`` loads no file.
        roots: The key prefixes the file tools reach. ``outside/`` is
            always added.
        instructions: Text added after the generated memory instructions.
            It never replaces them.
    """

    starter_files: Mapping[str, str] = DEFAULT_STARTER_FILES
    core_files: Sequence[str] = DEFAULT_CORE_FILES
    roots: Sequence[str] = DEFAULT_ROOTS
    instructions: Optional[str] = None

    @property
    def memory_roots(self) -> tuple:
        """The roots the tools reach, ``outside/`` included, in order."""
        roots = tuple(self.roots)
        return roots if OUTSIDE_ROOT in roots else roots + (OUTSIDE_ROOT,)
