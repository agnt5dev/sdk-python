"""How a worker numbers the steps it records, and how it treats runs that an
earlier version numbered.

Earlier versions counted a step inside another step together with the
workflow's own steps. A replayed outer step doesn't run its body, so after a
pause the steps behind it got other numbers and finished ones ran again. Steps
inside a step are now counted within it.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections import defaultdict
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, NoReturn

from .exceptions import ActivationError, ActivationErrorCode

if TYPE_CHECKING:
    from .activation import ActivationClient, Enclosing

# In the resume data a pause saves, naming that pause. Without it, the pause
# was saved by a version with the old numbers. Those versions ignore the field.
STEP_NUMBERING = "step_numbering"

INNER_STEPS = "workflow.inner_step"

# How far a finished step can have moved, or how many tries later it can have
# finished, and still be found.
_LOOKUPS = 32

# The steps that failed before this point of the running code, so that a step
# that finishes after them shows which failures the code went on from. Code
# that runs side by side has its own.
failed_before: ContextVar[tuple[str, ...]] = ContextVar("agnt5_failed_before", default=())


@dataclass(frozen=True)
class StepPlace:
    """Where a step stands: its key and the step it is inside."""

    name: str
    key: str
    ordinal: int
    # The step, tool or agent it is inside, if any, and that one's identity.
    outer: Enclosing | None = None
    parent_activation_id: str = ""
    # The number an earlier version would have given this inner step now.
    old_ordinal: int | None = None
    # Its number may have moved, so look for it before running it.
    may_have_moved: bool = False
    # Only its name and number say which call it is.
    unkeyed: bool = True


def _short(identity: str) -> str:
    return hashlib.sha256(identity.encode()).hexdigest()[:12]


def inner_step_key(name: str, identity: str, ordinal: int) -> str:
    """The key of a step inside another one.

    It names the outer step, because the runtime looks up a finished step by
    its key alone, whatever its parent.
    """
    return f"step:{name}:inner-{ordinal}-{_short(identity)}"


def again_key(key: str, times: int) -> str:
    """The key an inner step has when its outer step's next try runs it again.
    The failure under the earlier key is final."""
    return f"{key}-again-{times}" if times else key


def inner_sleep_name(identity: str, ordinal: int) -> str:
    """The name of an unnamed pause inside a step. Pauses have no parent, so
    the name says which step it is in."""
    return f"sleep_{_short(identity)}_{ordinal}"


def _saved_pause(metadata: dict[str, str]) -> str:
    """The pause a resume continues from, or "" when the SDK saved none."""
    if "workflow_correlation_id" not in metadata:
        return ""
    if "user_response" in metadata:
        return f"pause:{metadata.get('step_correlation_id', '')}"
    if metadata.get("timer_key"):
        return f"timer:{metadata['timer_key']}"
    return ""


class StepNumbers:
    """What one attempt knows about the numbers its run's steps were saved under."""

    def __init__(self, metadata: dict[str, str] | None) -> None:
        metadata = metadata or {}
        pause = _saved_pause(metadata)
        # The pause was saved by a version with the old numbers.
        self.old_run = bool(pause) and metadata.get(STEP_NUMBERING) != pause
        # The attempt reached the pause it resumes from.
        self.past_pause = False
        # How often each inner step ran again, by its first key.
        self.again: defaultdict[str, int] = defaultdict(int)
        # Old keys of inner steps whose results this attempt used.
        self.reused: set[str] = set()
        self._checked = False
        self._stopped = ""
        self._checking = asyncio.Lock()

    def marker(self, pause: str) -> str | None:
        """What a pause saves to say its run has the new numbers, or None
        while steps with old ones may still turn up."""
        return None if self.old_run and not self._checked else pause

    @property
    def moved_before_the_pause(self) -> bool:
        """Whether a step reached inside another one now may have finished
        before the pause while its outer step had another number."""
        return self.old_run and not self.past_pause

    def raise_if_stopped(self) -> None:
        """Keep a workflow that caught the error from going on."""
        if self._stopped:
            raise ActivationError(ActivationErrorCode.NON_DETERMINISTIC_REPLAY, self._stopped)

    def stop_because(self, reason: str) -> NoReturn:
        """Stop the run for a reason the worker can't get past."""
        self._stopped = reason
        raise ActivationError(ActivationErrorCode.NON_DETERMINISTIC_REPLAY, reason)

    def stop(self, name: str) -> NoReturn:
        self.stop_because(
            f"step {name!r} already finished in this run under another number. The run began on "
            "an earlier SDK version, which numbered steps differently when a step ran inside "
            f"another, so going on could run {name!r} again or give it another step's result. "
            "Start the run again. A run that is still paused can also finish on the earlier "
            f"version, but that runs {name!r} a second time."
        )

    async def finished(
        self, client: ActivationClient, project_id: str, run_id: str, keys: list[str]
    ) -> list[int]:
        """Which of the keys have a finished step, by position. The lookups go
        out together, and one that fails ends the attempt."""
        found = await asyncio.gather(
            *(client.find_step(project_id, run_id, key) for key in keys), return_exceptions=True
        )
        for result in found:
            if isinstance(result, BaseException):
                raise result
        return [position for position, result in enumerate(found) if result]

    async def later_try(
        self, client: ActivationClient, project_id: str, run_id: str, key: str
    ) -> int | None:
        """The later try a failed inner step finished in, before a crash."""
        keys = [again_key(key, times) for times in range(1, _LOOKUPS + 1)]
        finished = await self.finished(client, project_id, run_id, keys)
        return finished[0] + 1 if finished else None

    async def check_moved(
        self, client: ActivationClient, project_id: str, run_id: str, name: str, first: int
    ) -> None:
        """Stop the run if a finished step of this name has the number
        ``first`` or a higher one.

        Called for a step the runtime has no result for. Once one behind the
        resumed pause passes, the finished steps were all replayed, so the
        later ones aren't checked. A lookup that fails ends the attempt.
        """
        from .activation import stable_step_key

        async with self._checking:
            self.raise_if_stopped()
            if self._checked:
                return
            keys = [stable_step_key(name, number) for number in range(first, first + _LOOKUPS)]
            if await self.finished(client, project_id, run_id, keys):
                self.stop(name)
            self._checked = self.past_pause
