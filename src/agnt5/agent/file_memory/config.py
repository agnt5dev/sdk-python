"""What a developer declares: ``FileMemory`` and its layout."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence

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

OFFLOAD_ROOT = "offload/"

DEFAULT_ROOTS: Sequence[str] = ("memory/", "threads/", OUTSIDE_ROOT, OFFLOAD_ROOT)


# The cron grammar agent instance crons take: five fields of numbers, "*",
# ranges, steps and comma lists, with no names or macros. Checked here so a
# schedule the runtime would refuse stops the worker when it starts.
_CRON_FIELDS = (
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day of month", 1, 31),
    ("month", 1, 12),
    ("day of week", 0, 7),
)


def _field_number(text: str, low: int, high: int) -> int:
    if not text.isdigit():
        raise ValueError(f"invalid cron value {text!r}")
    number = int(text)
    if not low <= number <= high:
        raise ValueError(f"cron value {number} outside range {low}-{high}")
    return number


def cron_problem(expression: Any) -> Optional[str]:
    """Why the runtime would refuse ``expression``, or ``None``."""
    if not isinstance(expression, str):
        return "it isn't a string"
    fields = expression.split()
    if len(fields) != 5:
        return "expected five fields: minute hour day-of-month month day-of-week"
    try:
        for cron_field, (_name, low, high) in zip(fields, _CRON_FIELDS):
            for item in cron_field.split(","):
                if not item:
                    raise ValueError("empty cron field item")
                base, _, step = item.partition("/")
                if "/" in item and (not step.isdigit() or int(step) == 0):
                    raise ValueError(f"invalid step in field {cron_field!r}")
                if base == "*":
                    continue
                start, dash, end = base.partition("-")
                first = _field_number(start, low, high)
                last = _field_number(end, low, high) if dash else first
                if first > last:
                    raise ValueError(f"invalid descending range {base!r}")
    except ValueError as error:
        return str(error)
    return None


def timezone_problem(zone: Any) -> Optional[str]:
    """Why the runtime would refuse the IANA zone ``zone``, or ``None``."""
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    if not isinstance(zone, str) or not zone or zone != zone.strip():
        return "name an IANA zone, such as Europe/Berlin"
    try:
        ZoneInfo(zone)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        return f"unknown time zone {zone!r}: name an IANA zone"
    return None


@dataclass(frozen=True)
class Consolidation:
    """When memory is consolidated, and by which model.

    Args:
        cron: The schedule of each instance's consolidation cron, five
            fields read in ``timezone``. Weekly, on Sunday at 03:00, by
            default.
        timezone: The IANA time zone the schedule is read in.
        model: The model consolidation runs use, as ``Agent(model=...)``
            takes it. ``None`` uses the agent's model.
    """

    cron: str = "0 3 * * 0"
    timezone: str = "UTC"
    model: Optional[Any] = None

    def check(self) -> None:
        problem = cron_problem(self.cron)
        if problem:
            raise ValueError(f"FileMemory consolidation cron {self.cron!r} is refused: {problem}")
        problem = timezone_problem(self.timezone)
        if problem:
            raise ValueError(f"FileMemory consolidation timezone {self.timezone!r}: {problem}")
        from ...lm import LanguageModel

        if self.model is not None and not isinstance(self.model, (str, LanguageModel)):
            raise ValueError(
                "FileMemory consolidation model must be a model name or a LanguageModel, not "
                f"{type(self.model).__name__}"
            )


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
            always added, and ``offload/`` while offloading is on.
        budget_tokens: The loaded block's budget, counted as one token per
            4 bytes of UTF-8.
        consolidation: The consolidation schedule and model. ``None`` sets
            no cron, and cancels the one memory set.
        offload: How large tool results and events reach the model.
            ``None`` gives the model every result whole.
        instructions: Text added after the generated memory instructions.
            It never replaces them.
    """

    # A factory, since Python 3.11's dataclasses refuse a default mapping.
    starter_files: Mapping[str, str] = field(default_factory=lambda: DEFAULT_STARTER_FILES)
    core_files: Sequence[str] = DEFAULT_CORE_FILES
    roots: Sequence[str] = DEFAULT_ROOTS
    budget_tokens: int = 8000
    consolidation: Optional[Consolidation] = Consolidation()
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
        if self.consolidation is not None:
            if not isinstance(self.consolidation, Consolidation):
                raise ValueError(
                    "FileMemory consolidation must be a Consolidation or None, not "
                    f"{type(self.consolidation).__name__}"
                )
            self.consolidation.check()
        if self.offload is not None:
            if not isinstance(self.offload, Offload):
                raise ValueError(
                    "FileMemory offload must be an Offload or None, not "
                    f"{type(self.offload).__name__}"
                )
            self.offload.check()

    @property
    def memory_roots(self) -> tuple:
        """The roots the tools reach, in order: the given ones, then
        ``outside/``, then ``offload/`` while offloading is on, since the
        model must be able to read what a pointer names."""
        roots = tuple(self.roots)
        if OUTSIDE_ROOT not in roots:
            roots += (OUTSIDE_ROOT,)
        if self.offload is not None and OFFLOAD_ROOT not in roots:
            roots += (OFFLOAD_ROOT,)
        return roots
