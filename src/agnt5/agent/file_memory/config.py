"""What a developer declares: ``FileMemory`` and its layout."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Optional, Sequence

from .paths import expand, key_problem, under_roots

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
class Offload:
    """How a tool result or event too large for the prompt reaches the model.

    Args:
        threshold_bytes: A tool result's or an event's text larger than
            this, in bytes of UTF-8, is saved under ``offload/`` and the model
            gets a pointer to it. At least 1024.
        durable: ``False`` saves it as an ephemeral value, gone when the run
            ends; ``True`` keeps it as a durable value.
    """

    threshold_bytes: int = 16384
    durable: bool = False

    def check(self) -> None:
        threshold = self.threshold_bytes
        if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 1024:
            raise ValueError(
                "FileMemory offload threshold_bytes must be a whole number of 1024 or more: "
                f"{threshold!r}"
            )
        if not isinstance(self.durable, bool):
            raise ValueError(f"FileMemory offload durable must be True or False: {self.durable!r}")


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
        budget_tokens: The loaded block's budget, counted as one token per
            4 bytes of UTF-8.
        offload: How large tool results and events reach the model.
            ``None`` gives the model every result whole.
        instructions: Text added after the generated memory instructions.
            It never replaces them.
    """

    starter_files: Mapping[str, str] = DEFAULT_STARTER_FILES
    core_files: Sequence[str] = DEFAULT_CORE_FILES
    roots: Sequence[str] = DEFAULT_ROOTS
    budget_tokens: int = 8000
    offload: Optional[Offload] = Offload()
    instructions: Optional[str] = None

    @property
    def budget_bytes(self) -> int:
        return self.budget_tokens * 4

    def check(self) -> None:
        """Raise ``ValueError`` naming the first field out of range. Called
        when the agent is declared, so a mistake stops the worker before
        anything registers."""
        roots = self.roots
        if isinstance(roots, str) or not all(
            isinstance(root, str) and len(root) > 1 and root.endswith("/") for root in roots
        ):
            raise ValueError(
                f"FileMemory roots must each be a folder that ends in '/', such as 'memory/': "
                f"{roots!r}"
            )
        for path, content in self.starter_files.items():
            problem = key_problem(path) if isinstance(path, str) else "not a string"
            if problem:
                raise ValueError(
                    f"FileMemory starter_files path {path!r} isn't a valid key: {problem}"
                )
            if not isinstance(content, str):
                raise ValueError(f"FileMemory starter_files text for {path!r} must be a string")
            if not under_roots(path, self.memory_roots):
                raise ValueError(
                    f"FileMemory starter_files path {path!r} isn't under the roots "
                    f"{', '.join(self.memory_roots)}"
                )
        if isinstance(self.core_files, str):
            raise ValueError("FileMemory core_files must be a sequence of paths, not one string")
        for path in self.core_files:
            # A thread id stands in for {thread_id}, so the rest of the path
            # is checked as the key it becomes.
            problem = key_problem(expand(path, "t")) if isinstance(path, str) else "not a string"
            if problem:
                raise ValueError(
                    f"FileMemory core_files path {path!r} isn't a valid key: {problem}"
                )
        budget = self.budget_tokens
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
            raise ValueError(
                f"FileMemory budget_tokens must be a whole number of 1 or more: {budget!r}"
            )
        if self.offload is not None:
            if not isinstance(self.offload, Offload):
                raise ValueError(
                    "FileMemory offload must be an Offload or None, not "
                    f"{type(self.offload).__name__}"
                )
            self.offload.check()

    @property
    def memory_roots(self) -> tuple:
        """The roots the tools reach, ``outside/`` included, in order."""
        roots = tuple(self.roots)
        return roots if OUTSIDE_ROOT in roots else roots + (OUTSIDE_ROOT,)
