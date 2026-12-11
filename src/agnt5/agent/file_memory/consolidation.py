"""Consolidation: a run that merges and prunes memory with the file tools
only, started weekly by a cron on the instance and, near the total limit,
by a timer.

Both are ordinary crons and timers that a run sets on its own instance, and
the bookkeeping memory keeps between runs is one ``ctx.state`` value, so
nothing here needs the runtime to know about memory.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any, Mapping, Optional, Sequence

from ...exceptions import (
    AgentEventError,
    AgentInstancesUnavailableError,
    CronLimitError,
    CronNotFoundError,
    InvalidCronError,
    StateRefusedError,
)
from .config import FileMemory
from .limits import skip_at_limit

logger = logging.getLogger(__name__)

CRON_KEY = "agnt5-memory-consolidate"
TIMER_KEY = "agnt5-memory-consolidate-now"
#: The one key memory keeps outside its roots: where a consolidation run
#: that ended past the near-limit mark leaves the total it ended at.
BOOKKEEPING_KEY = "agnt5-memory/consolidation"

_TOTAL_LIMIT_BYTES = 1024 * 1024
#: Durable values past 80% of the total limit ask for consolidation.
NEAR_LIMIT_BYTES = _TOTAL_LIMIT_BYTES * 8 // 10
#: After a consolidation run that ended past the mark, the values must grow
#: by 10% of the total limit before memory asks again.
REARM_GROWTH_BYTES = _TOTAL_LIMIT_BYTES // 10

_MESSAGE = "Consolidate memory."


def event_content(key: str) -> dict:
    """The content of memory's cron and timer events. The key is in it
    because a fired event doesn't yet carry the key of what fired it, and
    the run must tell memory's events from any other."""
    return {"message": _MESSAGE, "key": key}


def is_memory_event(item: Any) -> bool:
    """Whether an inbox item is an event of memory's cron or timer.

    A fired cron or timer event doesn't carry the key that set it yet, so
    memory tells its own by what it can see. A cron's event arrives on the
    "cron" channel, on a thread the runtime names for the cron and the
    occurrence (``cron:agnt5-memory-consolidate:...``). A timer's arrives as
    a "followup" on the thread that set it, so only the key in its content
    marks it. Once fired events carry their key, that key alone decides.
    """
    if not isinstance(item, Mapping):
        return False
    content = item.get("content")
    if not isinstance(content, Mapping) or content.get("message") != _MESSAGE:
        return False
    if item.get("channel") == "cron":
        return content.get("key") == CRON_KEY and str(item.get("conversation_id", "")).startswith(
            f"cron:{CRON_KEY}:"
        )
    return item.get("channel") == "followup" and content.get("key") == TIMER_KEY


def is_consolidation_run(items: Sequence[Any]) -> bool:
    """A run is a consolidation run when every item it takes is one of
    memory's events. A run that also takes anything else is an ordinary one."""
    return bool(items) and all(is_memory_event(item) for item in items)


# -- the instructions --------------------------------------------------------------

_HEAD = (
    "# Consolidation\n\n"
    "This is a consolidation run. No one is waiting for a reply, and you have only the "
    "memory tools. Make memory smaller, correct and easy to use:\n\n"
)
_TAIL = (
    "\n\nLeave untrusted files alone: they are deleted on their own. Don't add facts that "
    "aren't already in memory. When you're done, reply with one line saying what you changed."
)


def consolidation_instructions(memory: FileMemory) -> str:
    """The consolidation instructions for ``memory``'s layout. A step that
    names a file or folder the layout doesn't have is left out."""
    files = set(memory.starter_files) | set(memory.core_files)
    has_index = "memory/index.md" in files
    has_profile = "memory/profile.md" in files
    has_threads = "threads/" in memory.memory_roots
    steps = [
        (has_index, "Read memory/index.md and the files it lists."),
        (True, "Merge notes that say the same thing into one."),
        (
            True,
            "Remove facts that are stale, or that newer notes contradict. When two notes "
            "disagree, keep the newer one.",
        ),
        (
            has_threads,
            "For each conversation summary under threads/ that no longer matters, move "
            "anything worth keeping into memory/notes.md or memory/profile.md, then delete the "
            "summary.",
        ),
        (
            has_profile,
            "Keep memory/profile.md to stable facts about the people you work for and what "
            "they prefer.",
        ),
        (
            has_index,
            "Rewrite memory/index.md with one line for each file: its path and what it holds.",
        ),
    ]
    kept = [text for present, text in steps if present]
    return _HEAD + "\n".join(f"{n}. {text}" for n, text in enumerate(kept, 1)) + _TAIL


# -- scheduling ----------------------------------------------------------------------

# What a cron or timer request can meet that leaves the run to go on: the
# instance at a limit, a runtime without crons or timers, or one that can't
# take the request now.
_SCHEDULING_ERRORS = (
    AgentEventError,
    AgentInstancesUnavailableError,
    CronLimitError,
    InvalidCronError,
)


def _couldnt_schedule(error: BaseException) -> None:
    if isinstance(error, CronLimitError):
        why = "the instance has the cron limit"
    elif isinstance(error, AgentInstancesUnavailableError):
        why = "the runtime doesn't offer crons or timers to this run"
    else:
        why = str(error) or type(error).__name__
    logger.warning("Memory consolidation couldn't be scheduled: %s", why)


async def keep_cron(ctx: Any, memory: FileMemory) -> None:
    """Set the consolidation cron when it is missing or its schedule
    changed, and cancel it when consolidation is off."""
    wanted = memory.consolidation
    try:
        current = next((cron for cron in await ctx.crons.list() if cron.key == CRON_KEY), None)
        if wanted is None:
            if current is not None:
                try:
                    await ctx.crons.cancel(CRON_KEY)
                except CronNotFoundError:
                    pass
            return
        if current is not None and (current.cron, current.timezone) == (
            wanted.cron,
            wanted.timezone,
        ):
            return
        await ctx.crons.set(
            CRON_KEY,
            cron=wanted.cron,
            timezone=wanted.timezone,
            content=event_content(CRON_KEY),
            thread_id=None,
            missed="fire_once",
        )
    except _SCHEDULING_ERRORS as error:
        _couldnt_schedule(error)


async def durable_total(ctx: Any) -> int:
    """The bytes of every durable value of the instance, as the total limit
    counts them."""
    return sum(info.size for info in await ctx.state.entries("") if not info.ephemeral)


async def ask_for_consolidation(ctx: Any) -> None:
    """Set the near-limit timer. Its key replaces a pending one, so at most
    one is pending."""
    try:
        # The runtime has no shortest delay yet, so the timer is due at once.
        await ctx.timers.set(timedelta(0), event_content(TIMER_KEY), key=TIMER_KEY)
    except _SCHEDULING_ERRORS as error:
        _couldnt_schedule(error)


def past_the_mark(total: int, rearm_bytes: Optional[int]) -> bool:
    """Whether ``total`` asks for consolidation, given where the last
    consolidation run that ended past the mark left it."""
    if total <= NEAR_LIMIT_BYTES:
        return False
    return rearm_bytes is None or total >= rearm_bytes + REARM_GROWTH_BYTES


async def end_consolidation_run(ctx: Any, rearm_bytes: Optional[int]) -> None:
    """Leave the total for the re-arm check when the run ended past the mark,
    and clear it when the run brought memory under it."""
    total = await durable_total(ctx)
    try:
        if total > NEAR_LIMIT_BYTES:
            await ctx.state.set(BOOKKEEPING_KEY, {"rearm_bytes": total})
        elif rearm_bytes is not None:
            await ctx.state.delete(BOOKKEEPING_KEY)
    except StateRefusedError as error:
        # Without the total, the next run past the mark asks again.
        skip_at_limit(ctx, BOOKKEEPING_KEY, error)
