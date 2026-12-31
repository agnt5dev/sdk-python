"""Bringing back what finished steps changed in ``ctx.state``.

A finished step isn't run again when its run goes on, so its changes to
``ctx.state`` have to come back with its result. Each step records its changes
with its outcome, and a run that skips the step makes them again.

Only the last change to each key is recorded, with ``at``: a clock that never
goes back within a run. Of two recorded changes to one key the later ``at``
wins, so steps that ran side by side leave the same value whichever of them
the run reaches first.

It is on when the runtime hands the recorded changes back, which sdk-core says
in a dispatch's metadata. Without that nothing is recorded or brought back.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
import threading
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .exceptions import StateLoadError, _LostStateValueError

if TYPE_CHECKING:
    from .activation import ActivationEvidence
    from .workflow import WorkflowEntity

logger = logging.getLogger(__name__)

#: The dispatch metadata key that says the runtime hands evidence back.
CAPABILITY = "activation_replay_evidence_v1"
#: The evidence type a step's changes are recorded as.
STEP_CHANGES = "workflow_state_changes_v1"
#: Saved beside ``workflow_state`` at each pause: what that state includes.
THROUGH = "workflow_state_through"

# The runtime refuses a step whose evidence is larger.
_EVIDENCE_LIMIT = 64 * 1024


class _Marker:
    def __init__(self, name: str) -> None:
        self._name = name

    def __repr__(self) -> str:
        return self._name


_MISSING = _Marker("<missing>")
_DELETED = _Marker("<deleted>")
# A change whose value wasn't recorded because it was too large, or not JSON.
_UNKNOWN = _Marker("<unknown>")

_IMMUTABLE = (str, int, float, bool, bytes, type(None), _Marker)


@dataclass(slots=True, eq=False, repr=False)
class _Change:
    at: int
    value: Any
    #: Orders the changes on this worker, made here or read from a record.
    seq: int
    #: The step that made it. None until a record's change is applied.
    step: StepChanges | None
    #: Set when a recorded change got a later ``at``, because the step around it
    #: ran again and changed the key first: that step, and the recorded ``at``,
    #: which still orders it among the other steps inside that step.
    follows: tuple[StepChanges, int] | None = None


class _Latest:
    """The latest change to each key."""

    __slots__ = ("by_key", "every")

    def __init__(self) -> None:
        self.by_key: dict[Any, _Change] = {}
        # A clear, or a record that lost every key: a change to all the keys
        # that aren't in ``by_key``.
        self.every: _Change | None = None

    def of(self, key: Any) -> _Change | None:
        return self.by_key.get(key) or self.every

    def __bool__(self) -> bool:
        return bool(self.by_key) or self.every is not None


class _Saved:
    """The state the run started this dispatch with, and what it lacks."""

    def __init__(self, raw_state: str | None, raw_through: str | None) -> None:
        self._raw = raw_state
        self._values: dict[str, Any] | None = None
        through = _parse_through(raw_through)
        self.newest: int = through.get("at", 0)
        self.lost: set[Any] = set(through.get("lost", ()))
        self.all_lost: bool = through.get("all_lost", False)
        self.not_lost: set[Any] = set(through.get("not_lost", ()))
        # The ``too_large`` changes the saved state includes, by ``at``. Each uses
        # the saved value of its key, which can be a later one. A known limit:
        # a step inside another sets a large value, the outer step is tried
        # again and sets the key again, and the run pauses before it gets to the
        # inner step. The next worker then takes the outer step's value for the
        # inner step's, and no error says so. Leaving such a change out would
        # make runs fail in which a later value rightly replaced it.
        # Without a saved state nothing is in it. A state saved without this
        # list comes from an SDK that didn't know about lost values, so which
        # large changes it has isn't known: they count as lost.
        self.includes: set[int] = set(through.get("too_large", ()))

    @property
    def values(self) -> dict[str, Any]:
        """Its own copy: the run may have edited the one it started from."""
        values = self._values
        if values is None:
            values = self._values = json.loads(self._raw) if self._raw else {}
        return values

    def lacks(self, key: Any) -> bool:
        return key in self.lost or (self.all_lost and key not in self.not_lost)


def _parse_through(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        through = json.loads(raw)
        kinds = {"at": int, "lost": list, "all_lost": bool, "not_lost": list, "too_large": list}
        if not isinstance(through, dict) or any(
            not isinstance(through[name], kind) for name, kind in kinds.items() if name in through
        ):
            raise ValueError("unexpected shape")
        if any(type(at) is not int for at in [*through.get("too_large", ()), through.get("at", 0)]):
            raise ValueError("an 'at' is not a whole number")
        if any(
            not isinstance(key, str)
            for name in ("lost", "not_lost")
            for key in through.get(name, ())
        ):
            raise ValueError("a key is not text")
    except (ValueError, TypeError) as error:
        raise StateLoadError(f"Dispatched {THROUGH} can't be read: {error}") from error
    return through


@dataclass(frozen=True, repr=False)
class _Record:
    """One step's recorded changes, as read back."""

    every: _Change | None
    changes: list[tuple[str, _Change]]


def _read_record(payload: bytes) -> _Record:
    def at(value: Any) -> int:
        if type(value) is not int:
            raise ValueError("an 'at' is not a whole number")
        return value

    try:
        record = json.loads(payload)
        if "all_too_large_at" in record:
            return _Record(_Change(at(record["all_too_large_at"]), _UNKNOWN, 0, None), [])
        cleared_at = record.get("cleared_at")
        every = _Change(at(cleared_at), _DELETED, 0, None) if cleared_at is not None else None
        changes = []
        for entry in record["changes"]:
            if not isinstance(entry["key"], str):
                raise ValueError("a key is not text")
            if entry.get("deleted"):
                value = _DELETED
            elif entry.get("too_large"):
                value = _UNKNOWN
            else:
                value = entry["value"]
            changes.append((entry["key"], _Change(at(entry["at"]), value, 0, None)))
        return _Record(every, changes)
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        # Going on without them would be the silent loss this prevents.
        raise _LostStateValueError(
            f"The ctx.state changes recorded for a finished step can't be read: {error}"
        ) from error


def _fingerprint(value: Any) -> bytes | None:
    """Changes when ``value`` is edited in place. None when that can't be told."""
    try:
        return hashlib.blake2b(pickle.dumps(value, protocol=5), digest_size=16).digest()
    except Exception:
        return None


def _as_json(value: Any) -> bytes | None:
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode(
            "utf-8"
        )
    except Exception:
        return None


def _json_key(key: Any) -> bytes | None:
    """``key`` as JSON writes a dict's key, which is what a pause saves."""
    if isinstance(key, str):
        return _as_json(key)
    try:
        return _as_json(next(iter(json.loads(json.dumps({key: 0})))))
    except Exception:
        return None


class StepStateLog:
    """What the steps of one dispatch changed, and what was lost for good."""

    def __init__(
        self, entity: WorkflowEntity, *, raw_state: str | None, raw_through: str | None
    ) -> None:
        self.lock = threading.RLock()
        self.run_id = entity.run_id
        self._entity = entity
        self._saved = _Saved(raw_state, raw_through)
        self._latest = _Latest()
        self._seq = 0
        self._newest = max(self._saved.newest, *self._saved.includes, 0)
        # When each key was last changed here, by anything.
        self._touched: dict[Any, int] = {}
        # Keys that still hold what the saved state gave them, never handed out.
        self._unread: set[Any] = set(self._saved.values) if raw_state else set()
        # Once the state was handed out as a dict, a key can change unseen.
        self._handed_out = False
        self._lost: set[Any] = {key for key in self._saved.lost if key not in self._saved.values}
        self._all_lost = self._saved.all_lost
        # When the state was last cleared while every key was lost.
        self._all_lost_until = 0
        self._not_lost = set(self._saved.not_lost)
        # Changes recorded here without their value, by ``at``, and when.
        self._made_here: dict[int, int] = {}
        # The running steps that were handed the whole state as a dict.
        self._have_whole: set[StepChanges] = set()

    # What WorkflowState calls. The caller holds ``lock`` for a change, and has
    # already made it in the state itself.

    def read(self, key: Any) -> None:
        """Before ``key``'s value is handed out."""
        with self.lock:
            if self._is_lost(key):
                raise _LostStateValueError(
                    f"The value of ctx.state[{key!r}] is lost. A finished step set it, and it "
                    "was too large to record with the step (64 KiB for each step), or isn't "
                    "JSON. The run went on without a saved copy of it. Set or delete the key "
                    "to go on without the value, or start the run again."
                )
            value = self._values.get(key, _MISSING)
            if isinstance(value, _IMMUTABLE):
                return
            self._unread.discard(key)
            fingerprint: bytes | None = None
            for step in self._open_steps():
                known = step._reads.get(key)
                if known is not None and known[0] is value:
                    continue
                if fingerprint is None:
                    fingerprint = _fingerprint(value)
                    if fingerprint is None:
                        return
                step._reads[key] = (value, fingerprint)

    def read_all(self) -> None:
        """Before the whole state is handed out as a dict that can be edited."""
        with self.lock:
            if self._all_lost or self._lost:
                names = ", ".join(sorted(repr(key) for key in self._lost)[:5]) or "some keys"
                raise _LostStateValueError(
                    f"ctx.state can't be read as a whole: the values of {names} are lost. They "
                    "were too large to record with the steps that set them, or aren't JSON. "
                    "Read the other keys one at a time, or start the run again."
                )
            self._handed_out = True
            for key in list(self._values):
                self.read(key)
            for step in self._open_steps():
                # An earlier copy stays: what it doesn't match is still to be
                # noted, when the step ends.
                if step._whole is None:
                    step._whole = dict(self._values)
                    self._have_whole.add(step)

    def changed(self, key: Any, value: Any = _DELETED) -> None:
        self._touch(key, value)
        steps = self._open_steps()
        if steps:
            self._note(steps, key, value)

    def clear(self) -> None:
        """Clear the state, which ``changed`` can't be told about afterwards."""
        self._seq += 1
        self._touched.update(dict.fromkeys([*self._values, *self._lost], self._seq))
        if self._all_lost:
            self._all_lost_until = self._seq
        self._values.clear()
        for step in self._have_whole:
            step._whole = {}
        self._unread.clear()
        self._lost.clear()
        self._not_lost.clear()
        self._all_lost = False
        steps = self._open_steps()
        if steps:
            change = _Change(self._next_at(), _DELETED, self._seq, steps[0])
            for latest in (self._latest, *(step._latest for step in steps)):
                latest.by_key.clear()
                latest.every = change

    @property
    def lost_keys(self) -> set[Any]:
        return set(self._lost)

    def through(self) -> dict[str, Any]:
        """What the state saved now includes, saved beside it."""
        with self.lock:
            through: dict[str, Any] = {}
            if self._newest:
                through["at"] = self._newest
            if self._lost:
                through["lost"] = sorted(map(str, self._lost))
            if self._all_lost:
                through["all_lost"] = True
                if self._not_lost:
                    through["not_lost"] = sorted(map(str, self._not_lost))
            if included := self._saved.includes | self._made_here.keys():
                through["too_large"] = sorted(included)
            return through

    # The rest is for StepChanges.

    @property
    def _values(self) -> dict[Any, Any]:
        return self._entity.state._state

    def _next_at(self) -> int:
        self._newest = max(time.time_ns() // 1000, self._newest + 1)
        return self._newest

    def _is_lost(self, key: Any) -> bool:
        return key in self._lost or (
            self._all_lost and key not in self._not_lost and key not in self._values
        )

    def _open_steps(self) -> list[StepChanges]:
        """The steps the current code runs in, the innermost first. One that
        ended isn't there: a task it left behind changes no record of its."""
        steps = []
        step = _running_step.get()
        while step is not None:
            if step._open and step._log is self:
                steps.append(step)
            step = step._outer
        return steps

    def _touch(self, key: Any, value: Any) -> None:
        self._seq += 1
        self._touched[key] = self._seq
        for step in self._have_whole:
            if step._whole is not None:
                if key in self._values:
                    step._whole[key] = self._values[key]
                else:
                    step._whole.pop(key, None)
        self._unread.discard(key)
        self._lost.discard(key)
        if self._all_lost:
            if value is _DELETED:
                self._not_lost.add(key)
            else:
                self._not_lost.discard(key)

    def _note(self, steps: list[StepChanges], key: Any, value: Any) -> None:
        change = _Change(self._next_at(), value, self._seq, steps[0])
        for latest in (self._latest, *(step._latest for step in steps)):
            latest.by_key[key] = change

    def _put(self, key: Any, value: Any) -> None:
        """Make ``key`` hold a recorded value, nothing, or nothing known."""
        if value is _DELETED or value is _UNKNOWN:
            self._values.pop(key, None)
        else:
            self._values[key] = value
        self._touch(key, value)
        if value is _UNKNOWN:
            self._lost.add(key)

    def _apply(self, key: Any, change: _Change) -> None:
        """Make ``key`` hold what a recorded change says, before it is moved."""
        if change.value is not _UNKNOWN:
            self._put(key, change.value)
        elif change.at in self._made_here:
            # Made on this worker, so the state still has it unless something
            # changed the key since.
            if self._touched_since(key, self._made_here[change.at]):
                self._put(key, _UNKNOWN)
            else:
                change.value = self._values.get(key, _UNKNOWN)
        elif change.at in self._saved.includes:
            change.value = self._put_saved(key)
        else:
            self._put(key, _UNKNOWN)

    def _put_saved(self, key: Any) -> Any:
        """Make ``key`` hold what the saved state has for it."""
        if key in self._saved.values:
            if key in self._unread and not self._handed_out:
                return self._values[key]
            # A copy for each use: the run may edit it.
            value = json.loads(json.dumps(self._saved.values[key]))
            self._put(key, value)
            self._unread.add(key)
            return value
        self._put(key, _UNKNOWN if self._saved.lacks(key) else _DELETED)
        return _UNKNOWN

    def _made_after_all(self, kept: _Change) -> None:
        """Give ``kept``, and what followed it, a later ``at``.

        Another worker's clock was ahead, so a recorded change that lost to
        ``kept`` has the later ``at``. The next worker only has the records to
        go by, and would choose the other one.

        What followed ``kept`` moves with it, in the same order, or it would
        come before ``kept`` there. Only a change that still decides what a key
        holds moves: a replaced one would come back. And only while a step that
        records it still runs. So a value that a step set after a kept clear is
        gone on the next worker if that step has finished by now: its record is
        written. That takes two workers whose clocks disagree, and is left so.
        """
        latest = self._latest
        deciding = [*latest.by_key.values(), *([latest.every] if latest.every else [])]
        for change in sorted(deciding, key=lambda change: change.seq):
            step = change.step
            while step is not None and not step._open:
                step = step._outer
            if step is not None and change.seq >= kept.seq:
                change.at = self._next_at()

    def _touched_since(self, key: Any, seq: int) -> bool:
        return self._touched.get(key, 0) > seq


_running_step: ContextVar[StepChanges | None] = ContextVar("agnt5_step_state", default=None)
_current_log: ContextVar[StepStateLog | None] = ContextVar("agnt5_step_state_log", default=None)


def use_log(log: StepStateLog | None) -> Token[StepStateLog | None]:
    """Make ``log`` the one the current run's steps record in."""
    return _current_log.set(log)


def stop_using_log(token: Token[StepStateLog | None]) -> None:
    _current_log.reset(token)


def log_for_dispatch(entity: WorkflowEntity, metadata: dict[str, str]) -> StepStateLog | None:
    """The log of a dispatch, or None when the runtime hands nothing back."""
    if metadata.get(CAPABILITY) != "true":
        return None
    return StepStateLog(
        entity,
        raw_state=metadata.get("workflow_state"),
        raw_through=metadata.get(THROUGH) if metadata.get("workflow_state") else None,
    )


def changes_of_step(run_id: str) -> StepChanges | None:
    """What one step, tool or model call of ``run_id`` changes, or None."""
    log = _current_log.get()
    if log is None or log.run_id != run_id:
        return None
    return StepChanges(log, _running_step.get())


class StepChanges:
    """What one step changed, over all the tries this worker makes of it.

    A failed try's changes stay in the state, so they stay in the record too.
    """

    def __init__(self, log: StepStateLog, outer: StepChanges | None) -> None:
        self._log = log
        self._outer = outer
        self._open = False
        self._latest = _Latest()
        self._reads: dict[Any, tuple[Any, bytes]] = {}
        # The state as this step knows it, once it was handed out as a dict.
        # Where the state differs, that dict was edited.
        self._whole: dict[Any, Any] | None = None
        self._asked_at = 0
        # The changes as the last try left them, ready to be recorded.
        self._written: _Written | None = None

    def asking(self) -> None:
        """The runtime is asked about the step from here on."""
        self._asked_at = self._log._seq

    @contextmanager
    def running(self) -> Iterator[None]:
        """Around one try of the step."""
        token = _running_step.set(self)
        self._open = True
        try:
            yield
        except Exception:
            self._end()
            raise
        else:
            self._end()
        finally:
            self._open = False
            # Here, as a cancelled try notes nothing but is over too.
            self._let_go()
            _running_step.reset(token)
            self.asking()

    def recorded_with(
        self, evidence: tuple[ActivationEvidence, ...]
    ) -> tuple[ActivationEvidence, ...]:
        """``evidence`` and the step's changes. Just ``evidence`` without any."""
        if self._written is None:
            return evidence
        from .activation import ActivationEvidence

        room = _EVIDENCE_LIMIT - sum(len(item.payload) for item in evidence)
        payload, without_value = self._written.fitted(room)
        if len(payload) > room:
            # The rest only describes the call, so it gives way.
            evidence = ()
        with self._log.lock:
            for at in without_value:
                self._log._made_here[at] = self._log._seq
        if without_value:
            logger.warning(
                "A step changed ctx.state in a way that can't be recorded with it: its changes "
                "are over 64 KiB, or a value isn't JSON. If the worker is lost before the run "
                "next pauses, reading such a value raises StateLoadError."
            )
        return (*evidence, ActivationEvidence.inline(STEP_CHANGES, payload))

    def replay(self, evidence: Iterable[ActivationEvidence]) -> None:
        """Make the changes the step recorded when it ended, instead of running it."""
        for item in evidence:
            if item.evidence_type == STEP_CHANGES:
                self._replay(_read_record(item.payload))

    def _replay(self, record: _Record) -> None:
        log = self._log
        with log.lock:
            log._seq += 1
            ats = [change.at for _, change in record.changes]
            if record.every is not None:
                ats.append(record.every.at)
            log._newest = max(log._newest, *ats, 0)
            outer = self._enclosing()
            into = [step._latest for step in outer if step._open]
            made = False
            if record.every is not None:
                made = self._replay_every(record.every, into)
            for key, change in sorted(record.changes, key=lambda item: item[1].at):
                change.step = self
                known = log._latest.of(key)
                if self._wins(known, change):
                    made = True
                    log._apply(key, change)
                    self._follow(known, change)
                    log._latest.by_key[key] = change
                log._seq += 1
                change.seq = log._seq
                for latest in into:
                    if self._wins(latest.of(key), change):
                        latest.by_key[key] = change
            if made:
                # The run has state to keep when it ends, as if the step ran.
                log._entity._state_changes.append(
                    {
                        "key": "__replayed__",
                        "value": None,
                        "timestamp": time.time(),
                        "deleted": False,
                    }
                )

    def _replay_every(self, change: _Change, into: list[_Latest]) -> bool:
        """A clear, or a record without any values: a change to every key."""
        log = self._log
        change.step = self
        change.seq = log._seq
        # What takes the place of a key's change that is newer than this one,
        # but which this one follows. Moving this one itself would also undo
        # what steps beside it changed in between.
        instead: dict[Any, _Change] = {}
        for key, known in log._latest.by_key.items():
            if known.at > change.at and self._wins(known, change):
                instead[key] = _Change(change.at, change.value, change.seq, self)
                log._apply(key, instead[key])
                self._follow(known, instead[key])
        for latest in into:
            self._take_every(latest, change, instead)
        since = log._made_here.get(change.at, 0)
        if change.value is _UNKNOWN and since > log._all_lost_until:
            # Written on this worker, so the state has what the step changed,
            # and which other keys there are is known. Only the keys that
            # something changed since are lost.
            for key in [key for key in log._touched if log._touched_since(key, since)]:
                known = log._latest.of(key)
                if key not in instead and self._wins(known, change):
                    log._put(key, _UNKNOWN)
                    log._latest.by_key[key] = _Change(change.at, _UNKNOWN, change.seq, self)
                    self._follow(known, log._latest.by_key[key])
            log._latest.by_key.update(instead)
            return True
        if not self._take_every(log._latest, change, instead):
            return bool(instead)
        later = set(log._latest.by_key)
        if change.value is _DELETED:
            for key in [key for key in log._values if key not in later]:
                log._put(key, _DELETED)
            log._lost &= later
            log._all_lost = False
            log._not_lost.clear()
        elif change.at in log._saved.includes:
            for key in {*log._values, *log._saved.values, *log._lost} - later:
                log._put_saved(key)
            log._lost |= log._saved.lost - log._saved.values.keys() - later
            log._all_lost = log._saved.all_lost
            log._not_lost = (log._saved.not_lost - later) | self._known_absent(later)
        else:
            for key in [key for key in log._values if key not in later]:
                log._put(key, _DELETED)
            log._lost &= later
            log._all_lost = True
            log._not_lost = self._known_absent(later)
        return True

    def _known_absent(self, keys: set[Any]) -> set[Any]:
        log = self._log
        if not log._all_lost:
            return set()
        return {key for key in keys if key not in log._values and key not in log._lost}

    def _take_every(self, latest: _Latest, change: _Change, instead: dict[Any, _Change]) -> bool:
        known_every = latest.every
        wins = self._wins(known_every, change)
        for key, known in list(latest.by_key.items()):
            if self._wins(known, change):
                if key in instead:
                    latest.by_key[key] = instead[key]
                elif wins:
                    del latest.by_key[key]
                else:
                    latest.by_key[key] = _Change(change.at, change.value, change.seq, self)
        if not wins:
            return False
        if known_every is not None and known_every.at > change.at:
            # It follows a clear, which stays the newest change to every key.
            every = _Change(known_every.at, change.value, change.seq, self)
            every.follows = (self._followed(known_every), change.at)
            latest.every = every
        else:
            latest.every = change
        return True

    def _wins(self, known: _Change | None, change: _Change) -> bool:
        """Whether a recorded change of this step replaces the one a key has.

        A step this one runs in made its change before it got here, so the
        recorded one follows it. Any other step ran beside this one, and the
        later ``at`` wins. A change made while the runtime was asked stays.
        """
        if known is None:
            return True
        enclosing = self._enclosing()
        if known.follows is not None and known.follows[0] in enclosing:
            # Both are inside the step that ran again, in their old order.
            return change.at >= known.follows[1]
        by = known.step
        step = by
        while step is not None:
            if step is self:
                # This step ran here, and the runtime then said what it had
                # recorded before.
                return True
            step = step._outer
        if by is not None and by._open and known.seq > self._asked_at:
            if known.at <= change.at:
                self._log._made_after_all(known)
            return False
        return by in enclosing or change.at >= known.at

    def _followed(self, known: _Change) -> StepChanges:
        """The step whose newer change a recorded one of this step follows."""
        if known.follows is not None:
            return known.follows[0]
        assert known.step is not None
        return known.step

    def _follow(self, known: _Change | None, change: _Change) -> None:
        """Give ``change``, which replaces ``known``, a later ``at`` than that has.

        The step around this one was started again and changed the key first.
        With its old ``at``, the change would lose on the next worker to that
        of a step beside them, which ``known`` had replaced here.
        """
        if known is not None and known.at > change.at:
            by = self._followed(known)
            if by in self._enclosing():
                change.follows = (by, change.at)
                change.at = self._log._next_at()

    def _enclosing(self) -> list[StepChanges]:
        steps = []
        step = self._outer
        while step is not None:
            steps.append(step)
            step = step._outer
        return steps

    def _end(self) -> None:
        """Note what the try edited in place, and write its changes out."""
        log = self._log
        with log.lock:
            self._note_edits()
            self._written = _Written(self._latest) if self._latest else None

    def _let_go(self) -> None:
        """Keep no more of the state: each copy is kept up to date while it's here."""
        with self._log.lock:
            self._reads.clear()
            self._whole = None
            self._log._have_whole.discard(self)

    def _note_edits(self) -> None:
        log = self._log
        steps = [self, *(step for step in self._enclosing() if step._open)]
        values = log._values if self._reads or self._whole is not None or self._latest else {}

        def note(key: Any, value: Any) -> None:
            log._touch(key, value)
            log._note(steps, key, value)

        # A step beside this one can have edited the same object and still run.
        # Its edit is recorded here too, and made twice if the worker is lost
        # before that step ends. Which of them made it isn't known, and leaving
        # it out would lose the edits this step did make.
        for key, (value, before) in self._reads.items():
            own = self._latest.by_key.get(key)
            if own is not None and own.value is value:
                # Its value is written out below whatever it is by now.
                continue
            if values.get(key, _MISSING) is value and _fingerprint(value) != before:
                note(key, value)
        for key, change in list(self._latest.by_key.items()):
            # Another step recorded the same object after this one set it, so
            # an edit made since then is in neither record's order.
            if (
                not isinstance(change.value, _IMMUTABLE)
                and values.get(key, _MISSING) is change.value
                and log._latest.by_key.get(key) is not change
            ):
                note(key, change.value)
        if self._whole is not None:
            # The dict itself was handed out, so keys can come and go unseen.
            whole = self._whole
            for key in [*values, *(key for key in whole if key not in values)]:
                value = values.get(key, _DELETED)
                if value is not whole.get(key, _DELETED):
                    note(key, value)


class _Written:
    """One step's changes as JSON, before they are made to fit."""

    def __init__(self, latest: _Latest) -> None:
        every = latest.every
        self._cleared_at = every.at if every is not None and every.value is _DELETED else None
        self._newest = max(
            [change.at for change in latest.by_key.values()] + ([every.at] if every else [])
        )
        # An inner step's record had lost every key, so this one has too.
        self._all_unknown = every is not None and every.value is _UNKNOWN
        self._entries: list[tuple[int, bytes, bytes | None, bool]] = []
        if self._all_unknown:
            return
        for key, change in latest.by_key.items():
            name = _json_key(key)
            if name is None:
                logger.warning(
                    "A ctx.state key of type %s can't be recorded: use text", type(key).__name__
                )
                continue
            head = b'{"key":%b,"at":%d,' % (name, change.at)
            if change.value is _DELETED:
                self._entries.append((change.at, head, b'"deleted":true}', False))
            elif change.value is _UNKNOWN:
                self._entries.append((change.at, head, None, True))
            else:
                value = _as_json(change.value)
                body = b'"value":%b}' % value if value is not None else None
                self._entries.append((change.at, head, body, False))

    def fitted(self, room: int) -> tuple[bytes, list[int]]:
        """The record in ``room`` bytes, and the ``at`` of each change made
        here that it holds no value for."""
        too_large = b'"too_large":true}'
        cleared = b"null" if self._cleared_at is None else b"%d" % self._cleared_at
        start, end = b'{"cleared_at":%b,"changes":[' % cleared, b"]}"
        bodies = [body if body is not None else too_large for _, _, body, _ in self._entries]
        size = len(start) + len(end) + max(len(bodies) - 1, 0)
        size += sum(len(head) + len(body) for (_, head, _, _), body in zip(self._entries, bodies))
        if size > room:
            for index in sorted(range(len(bodies)), key=lambda i: len(bodies[i]), reverse=True):
                if size <= room or len(bodies[index]) <= len(too_large):
                    break
                size -= len(bodies[index]) - len(too_large)
                bodies[index] = too_large
        if self._all_unknown or size > room:
            return b'{"all_too_large_at":%d}' % self._newest, [self._newest]
        record = b",".join(head + body for (_, head, _, _), body in zip(self._entries, bodies))
        without_value = [
            at
            for (at, _, _, was_unknown), body in zip(self._entries, bodies)
            if body is too_large and not was_unknown
        ]
        return start + record + end, without_value
