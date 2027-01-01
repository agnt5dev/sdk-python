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

Code can hold a list or dict of the state, and edit it there. A change that kept
such objects says which, so that it goes into the same ones: see
``_held_values``. Known limits of that:

- A list or dict that steps side by side edit, or set in the place of another, is
  in no record: see ``StepChanges._to_record``. Another worker only has what they
  changed if a pause saved it and workflow code doesn't set the key again.
- On one worker, a step that is tried again and gives the key a new value, which
  a step beside it edits, can lose that edit when it gets to a finished step
  inside it.
- What workflow code edits while one step that uses the same value runs is there
  twice on another worker: the step recorded it, and the code runs again.
- Workflow code that copies every level of a saved value, or a value with only
  text and numbers in it, and sets that again after a pause can lose what was
  changed later than the last recorded change. See ``_is_made_of_the_saved``.
- A step that replaces a list with a copy, fails and is tried again can lose
  what it then edits through the old list.
- What a finished step left running edits in an object it took before the step
  ended isn't seen. What it edits after the step set a copy is, but then edits
  through a list that the workflow held from before can be missing.
- After a pause, a list inside a value that such work edited isn't the one that
  code holds any more, so later edits through that are missing. The outermost
  list or dict stays the one it holds.
- What a step edits in an object that isn't JSON, such as a dataclass, is
  missing when the run set the object again. Without the step reading the object
  from the state, the edit isn't seen at all.
- When a step's changes together pass 64 KiB, its record can have a value without
  where the parts of it were. After a pause, edits through an item that workflow
  code held can then be missing, if it also sets the key again.
- After a value over 64 KiB couldn't be brought back, an item that the workflow
  took from it may not be part of the state any more. If a worker was also lost
  before the pause, what the workflow added after the step can be there twice.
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

from ._held_values import (
    ONLY_THE_VALUE,
    Before,
    Kept,
    cant_compare,
    json_kind,
    json_name,
    same,
    updated,
)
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

# What a record has in place of a value it holds no room for.
_TOO_LARGE = b'"too_large":true}'
# What a record says at least of a value that was only edited.
_LEAST = json.dumps(ONLY_THE_VALUE.entries(), separators=(",", ":")).encode()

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
    #: The value was only edited in place: code that holds it still does.
    edit: bool = False
    #: For a recorded change, the containers it kept, if any. For one without its
    #: value, a digest of what the step left.
    kept: Kept | None = None
    digest: str | None = None
    recorded: bool = False
    #: False for a recorded change that lost to the one the key has.
    won: bool = True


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
        # Keys that got their value from work a finished step left running, and
        # when. The step is skipped, so nothing makes such a change again.
        self.late: dict[Any, int] = through.get("late", {})
        # The same for edits that steps made side by side. Workflow code can have
        # made them too, so these don't count once it gave the key a value again.
        self.late_unless_set: dict[Any, int] = through.get("late_unless_set", {})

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
        kinds = {
            "at": int,
            "lost": list,
            "all_lost": bool,
            "not_lost": list,
            "too_large": list,
            "late": dict,
            "late_unless_set": dict,
        }
        if not isinstance(through, dict) or any(
            not isinstance(through[name], kind) for name, kind in kinds.items() if name in through
        ):
            raise ValueError("unexpected shape")
        ats = [through.get("at", 0), *through.get("too_large", ())]
        ats += [*through.get("late", {}).values(), *through.get("late_unless_set", {}).values()]
        if any(type(at) is not int for at in ats):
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
            every = _Change(at(record["all_too_large_at"]), _UNKNOWN, 0, None, recorded=True)
            return _Record(every, [])
        cleared_at = record.get("cleared_at")
        every = None
        if cleared_at is not None:
            every = _Change(at(cleared_at), _DELETED, 0, None, recorded=True)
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
            change = _Change(at(entry["at"]), value, 0, None, recorded=True)
            if value is not _DELETED:
                change.digest = entry.get("sha256")
                if "edited" in entry:
                    change.kept = Kept.read(entry["edited"])
                    change.edit = change.kept.outermost
            changes.append((entry["key"], change))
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


def _json_kind(value: Any) -> type | None:
    return str if isinstance(value, str) else json_kind(value)


def _digest(value: Any) -> str:
    """Of a value that was read back from JSON."""
    return hashlib.sha256(_as_json(value) or b"").hexdigest()


def _before(value: Any) -> Before:
    try:
        return Before.of(value)
    except RuntimeError:
        # Another thread edits it, or it is nested too deep for JSON.
        return Before.changed_since(value, ONLY_THE_VALUE)
    except Exception as error:
        cant_compare(error)
        # Knows nothing that was in it, so it never says that it changed.
        return Before(value)


def _same(held: Any, recorded: Any) -> bool:
    try:
        return same(held, recorded)
    except Exception as error:
        cant_compare(error)
        return False


class _Held:
    """The values that code outside a step may hold, as they were at one time.

    A step can edit such a value without reading it from the state, so nothing
    tells about the edit but a comparison when the step ends. When steps ran side
    by side, no record says it, see ``StepChanges._to_record``. The next pause
    then says that the saved value has such edits. Known limits: when workflow
    code also gives the key a value again, what the steps edited is missing on
    another worker, as it is without recorded changes. And what workflow code
    edits while a single step runs counts as that step's, so it can be there twice.
    """

    __slots__ = ("beside", "values")

    def __init__(self, values: dict[Any, Before]) -> None:
        self.values = values
        #: Whether some of the steps ran side by side.
        self.beside = False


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
        # When each key was last set or deleted here, and by which step or
        # record. An edit in place isn't here: the key holds the same object.
        self._set_seq: dict[Any, int] = {}
        self._set_by: dict[Any, _Change] = {}
        # Keys that code which runs again set, deleted or cleared here.
        self._set_again: set[Any] = set()
        # Keys that lack what a finished step changed, see ``_put_saved``.
        self._behind: set[Any] = set()
        # What this worker has already, as it made the change or brought it back:
        # each recorded change, by step, key and ``at``, with the key here, when
        # it had it, and whether the key got it.
        self._here: dict[tuple[tuple[str, ...], str, int], tuple[Any, int, bool]] = {}
        self._every_here: dict[tuple[tuple[str, ...], int], int] = {}
        # Keys whose value comes from work a finished step left running.
        self._late: dict[Any, int] = dict(self._saved.late)
        self._late_unless_set: dict[Any, int] = dict(self._saved.late_unless_set)
        # What such work was the last to read, to see later whether it edited that.
        self._late_reads: dict[Any, tuple[StepChanges, Any, bytes]] = {}
        # Keys that still hold what the saved state gave them, never handed out.
        self._unread: set[Any] = set(self._saved.values) if raw_state else set()
        # Once the state was handed out as a dict, a key can change unseen.
        self._handed_out = False
        # How a saved list or dict was when it was first handed out. Code can make
        # a new value of it.
        self._handed_saved: dict[Any, Before] = {}
        self._lost: set[Any] = {key for key in self._saved.lost if key not in self._saved.values}
        self._all_lost = self._saved.all_lost
        # When the state was last cleared while every key was lost.
        self._all_lost_until = 0
        self._not_lost = set(self._saved.not_lost)
        # Changes recorded here without their value, by ``at``, and when.
        self._made_here: dict[int, int] = {}
        # The running steps that were handed the whole state as a dict.
        self._have_whole: set[StepChanges] = set()
        # The running steps that read a value they can edit.
        self._reading: set[StepChanges] = set()
        # Keys whose list or dict other code can hold, as the state handed it
        # out or was given it, and how each was when that was last looked at.
        self._held: dict[Any, Before | None] = {}
        # The steps that were called and didn't end, each with the held values
        # as they were when its code started, and those whose code runs now.
        self._called: dict[StepChanges, _Held] = {}
        self._running: set[StepChanges] = set()
        # The held values as they were last recorded, or when the first of the
        # running steps started.
        self._recorded = _Held({})
        # Keys that a step changed beside another since then, so that no record
        # says it.
        self._unrecorded: set[Any] = set()
        # The state as it is known here, once it was handed out as a dict.
        self._whole: dict[Any, Any] = {}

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
            # Before this read, so that the edit is older than what a later step
            # records. An edit from here on is of the code that reads now.
            self._note_late_edit(key)
            self._late_reads.pop(key, None)
            if key in self._unread and key not in self._set_seq and json_kind(value) is not None:
                self._handed_saved[key] = _before(value)
            self._unread.discard(key)
            self._hand_out(key, value)
            fingerprint: bytes | None = None
            left_by = self._left_running()
            if left_by is not None:
                fingerprint = _fingerprint(value)
                if fingerprint is not None:
                    self._late_reads[key] = (left_by, value, fingerprint)
            for step in self._open_steps():
                step._note_first(key, value)
                known = step._reads.get(key)
                if known is not None and known[0] is value:
                    continue
                if fingerprint is None:
                    fingerprint = _fingerprint(value)
                    if fingerprint is None:
                        return
                step._reads[key] = (value, fingerprint)
                self._reading.add(step)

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
            if not self._handed_out:
                self._whole = dict(self._values)
            self._handed_out = True
            for key in list(self._values):
                self.read(key)
            for step in self._open_steps():
                # An earlier copy stays: what it doesn't match is still to be
                # noted, when the step ends. But what other code did beside it
                # with a dict from before isn't its own.
                if step._whole is None or (step._whole_from_before and step._beside):
                    step._whole = dict(self._values)
                    self._have_whole.add(step)
                step._whole_from_before = False

    def changed(self, key: Any, value: Any = _DELETED, *, held: Any = None) -> None:
        """``held`` is what the key had until now. Setting that again only says
        that it was edited: other code that holds it still does."""
        edit = held is value and json_kind(value) is not None
        steps = self._open_steps()
        for step in steps:
            step._note_first(key, held, seen=False)
            if not edit:
                step._note_found(key, held)
        late = None if edit else self._late_reads.pop(key, None)
        if late is not None and late[1] is held and _fingerprint(held) != late[2]:
            # Seen only now, and the new value can be a copy that has the edit.
            self._mark_late(key, self._next_at())
        self._touch(key, value, edit=edit)
        if not edit:
            self._given(key, value)
        left_by = self._left_running()
        if steps or left_by is not None:
            change = self._note(steps, key, value, edit=edit, by=left_by)
            if left_by is not None:
                self._mark_late(key, change.at)

    def clear(self) -> None:
        """Clear the state, which ``changed`` can't be told about afterwards."""
        self._seq += 1
        keys = {*self._values, *self._lost, *self._set_seq, *self._late, *self._late_unless_set}
        self._set_seq.update(dict.fromkeys(keys, self._seq))
        self._set_again.update(keys)
        for key in list(self._late):
            self._late_was_replaced(key)
        self._held.clear()
        for held in self._compared():
            held.values.clear()
        if self._all_lost:
            self._all_lost_until = self._seq
        self._values.clear()
        self._whole = {}
        for step in self._have_whole:
            step._whole = {}
        self._unread.clear()
        self._lost.clear()
        self._not_lost.clear()
        self._all_lost = False
        steps = self._open_steps()
        left_by = self._left_running()
        if steps or left_by is not None:
            change = _Change(self._next_at(), _DELETED, self._seq, left_by or steps[0])
            for latest in (self._latest, *(step._latest for step in steps)):
                latest.by_key.clear()
                latest.every = change
            for step in steps:
                step._replaced_all = True
                step._replaced.clear()
                step._found.clear()
            self._set_by.update(dict.fromkeys(keys, change))
            if left_by is not None:
                for key in keys:
                    self._mark_late(key, change.at)

    @property
    def lost_keys(self) -> set[Any]:
        return set(self._lost)

    def through(self) -> dict[str, Any]:
        """What the state saved now includes, saved beside it."""
        with self.lock:
            for key in list(self._late_reads):
                self._note_late_edit(key)
            # A step can ask a question while others run, or have ended.
            self._mark_unrecorded()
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
            for name, marks in (
                ("late", self._late),
                ("late_unless_set", self._late_unless_set),
            ):
                late = {json_name(key): at for key, at in marks.items()}
                late.pop(None, None)
                if late:
                    through[name] = late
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

    def _left_running(self) -> StepChanges | None:
        """The step that ended and left the current code running, if one did."""
        step = _running_step.get()
        return step if step is not None and step._log is self and not step._open else None

    def _given(self, key: Any, value: Any) -> None:
        """Code that runs again set or deleted ``key``."""
        self._set_again.add(key)
        self._forget_held(key)
        if json_kind(value) is not None:
            self._hand_out(key, value)

    def _hand_out(self, key: Any, value: Any) -> None:
        """Other code can hold ``value`` from here on."""
        if json_kind(value) is None:
            return
        missing = [held for held in self._compared() if key not in held.values]
        before = self._as_now(key, value) if missing else None
        if before is not None:
            for held in missing:
                held.values[key] = before
        self._held.setdefault(key, before)

    def _compared(self) -> list[_Held]:
        """All that is compared with the state once a step's code ends."""
        if not self._running:
            return []
        alone = [self._called[step] for step in self._running if not step._beside]
        return [*alone, self._recorded]

    def _as_now(self, key: Any, value: Any) -> Before:
        known = self._held.get(key)
        if known is None or known.value is not value or not known.unchanged():
            known = _before(value)
            if key in self._held:
                self._held[key] = known
        return known

    def _starts(self, step: StepChanges) -> None:
        """The code of ``step`` starts."""
        held = self._called[step]
        if not step._beside:
            for key in list(self._held):
                if json_kind(self._values.get(key)) is not None:
                    held.values[key] = self._as_now(key, self._values[key])
                else:
                    del self._held[key]
            if self._handed_out and step._whole is None:
                # It can change the state through a dict that other code got.
                step._whole = dict(self._values)
                step._whole_from_before = True
                self._have_whole.add(step)
        if not self._running:
            if self._handed_out:
                self._whole = dict(self._values)
            self._recorded = _Held(
                {
                    key: held.values.get(key) or self._as_now(key, self._values[key])
                    for key in self._held
                    if json_kind(self._values.get(key)) is not None
                }
            )
        self._running.add(step)

    def _stops(self, step: StepChanges) -> None:
        """The code of ``step`` is over, however it ended."""
        self._running.discard(step)
        self._called[step].values.clear()
        self._recorded.beside = self._recorded.beside or step._beside
        if self._running:
            return
        self._mark_unrecorded()
        self._recorded = _Held({})
        self._unrecorded.clear()

    def _mark_unrecorded(self) -> None:
        """Note which keys have changes that steps side by side left out of their
        records, or that code beside them made.

        The saved state has them, also where something replaced the value since:
        the new one can be a copy, with the same edits in it.
        """
        recorded = self._recorded
        if not recorded.beside and not any(step._beside for step in self._running):
            return
        if not (recorded.values or self._unrecorded or self._handed_out):
            # Looking at the state would start to save one.
            return
        values = self._values
        keys = set(self._unrecorded)
        for key, before in recorded.values.items():
            if values.get(key, _MISSING) is before.value and not before.unchanged():
                keys.add(key)
        if self._handed_out:
            keys.update(
                key
                for key in {*values, *self._whole}
                if values.get(key, _MISSING) is not self._whole.get(key, _MISSING)
            )
        for key in keys:
            if self._is_lost(key):
                # The saved state doesn't have it either, and says so.
                continue
            self._touch(key, values.get(key, _DELETED), edit=True)
            self._mark_late(key, self._next_at(), unless_set=True)

    def _mark_late(self, key: Any, at: int, *, unless_set: bool = False) -> None:
        """The next worker only finds this change in the saved state."""
        self._late.pop(key, None)
        self._late_unless_set.pop(key, None)
        (self._late_unless_set if unless_set else self._late)[key] = at

    def _late_was_replaced(self, key: Any) -> None:
        """The new value can be a copy, with the same edits in it. Then only the
        saved state has them, but for code that makes the value again."""
        at = self._late.pop(key, None)
        if at is not None:
            self._late_unless_set[key] = at

    def _saved_late(self, key: Any) -> int | None:
        """When work whose change is in no record changed the saved value."""
        if key in self._saved.late:
            return self._saved.late[key]
        return None if key in self._set_again else self._saved.late_unless_set.get(key)

    def _note_late_edit(self, key: Any) -> None:
        """What work left running edited in place, which nothing told about.

        Only what it read after its step ended, and until other code read it. Of
        an object it had before, it isn't known whether that work or other code
        edited it, and code that runs again would then make its own edit twice.
        That is left so.
        """
        late = self._late_reads.get(key)
        if late is None:
            return
        left_by, value, before = late
        now = _fingerprint(value) if self._values.get(key, _MISSING) is value else before
        if now is not None and now != before:
            self._late_reads[key] = (left_by, value, now)
            self._touch(key, value, edit=True)
            outer = [step for step in left_by._enclosing() if step._open]
            self._mark_late(key, self._note(outer, key, value, edit=True, by=left_by).at)

    def _touch(self, key: Any, value: Any, *, edit: bool = False) -> None:
        self._seq += 1
        if not edit:
            self._set_seq[key] = self._seq
            self._late_was_replaced(key)
            self._behind.discard(key)
        if self._handed_out:
            for whole in (self._whole, *(step._whole for step in self._have_whole)):
                if whole is None:
                    continue
                if key in self._values:
                    whole[key] = self._values[key]
                else:
                    whole.pop(key, None)
        self._unread.discard(key)
        self._lost.discard(key)
        if self._all_lost:
            if value is _DELETED:
                self._not_lost.add(key)
            else:
                self._not_lost.discard(key)

    def _note(
        self,
        steps: list[StepChanges],
        key: Any,
        value: Any,
        *,
        edit: bool = False,
        by: StepChanges | None = None,
    ) -> _Change:
        change = _Change(self._next_at(), value, self._seq, by or steps[0], edit=edit)
        for latest in (self._latest, *(step._latest for step in steps)):
            latest.by_key[key] = change
        if not edit:
            self._set_by[key] = change
            for step in steps:
                step._replaced[key] = change
        return change

    def _set_now(self, key: Any, change: _Change) -> None:
        self._set_seq[key], self._set_by[key] = change.seq, change

    def _last_set_by(self, key: Any) -> _Change | None:
        """The step or record that set ``key`` last, or None for other code."""
        by = self._set_by.get(key)
        return by if by is not None and by.seq == self._set_seq.get(key) else None

    def _stands(self, key: Any, seq: int) -> bool:
        """Whether a change this worker had by ``seq`` is still in the state, or
        was followed there by one that won't be made again: by code outside
        steps, which runs once for each worker."""
        return self._set_seq.get(key, 0) <= seq or self._last_set_by(key) is None

    def _put(self, key: Any, value: Any) -> None:
        """Make ``key`` hold a recorded value, nothing, or nothing known."""
        if value is _DELETED or value is _UNKNOWN:
            self._values.pop(key, None)
            self._forget_held(key)
        else:
            self._values[key] = value
        self._touch(key, value)
        if value is _UNKNOWN:
            self._lost.add(key)

    def _apply(self, key: Any, change: _Change) -> bool:
        """Make ``key`` hold what a recorded change says, before it is moved.

        Returns whether it does now, and not what it held. ``change`` gets the
        value.
        """
        held = self._values.get(key)
        if self._is_made_of_the_saved(key, change.at):
            change.value = held
            return False
        if change.kept is not None and json_kind(held) is not None:
            saved = change.at <= self._saved.newest and key not in self._set_seq
            if saved or _same(held, change.value):
                # What it holds has the change already: it is the saved value, or
                # a copy that a step which ran again made of what it had. Where
                # the parts were before the change says nothing about it.
                change.value = held
                return False
        late = self._saved_late(key)
        if late is not None and change.at < late:
            # Work the step left running changed it later, and saved that.
            if key in self._values and key not in self._set_seq:
                # It still is the saved one, though other code may have edited
                # it here already, and may hold it.
                change.value = held
                replaced = False
            else:
                replaced = self._put_saved(key, change, late=True)
            self._mark_late(key, late, unless_set=key not in self._saved.late)
            return replaced
        if change.value is not _UNKNOWN:
            return self._hold(key, change, change.value, change.kept)
        if change.at in self._saved.includes:
            return self._put_saved(key, change)
        if self._stays_an_object(key, change):
            return False
        # Also for one made on this worker, which only gets here once something
        # that runs again replaced the value.
        self._put(key, _UNKNOWN)
        return True

    def _hold(self, key: Any, change: _Change, value: Any, kept: Kept | None) -> bool:
        """Make ``key`` hold ``value``, in the objects it holds if they were kept."""
        held = self._values.get(key, _MISSING)
        if kept is not None and key in self._behind:
            # It isn't as the step found it, so the parts are in other places.
            kept = ONLY_THE_VALUE if change.edit else None
        if kept is None or json_kind(value) is None or json_kind(held) is not json_kind(value):
            self._behind.discard(key)
            change.value = value
            self._put(key, value)
            self._forget_held(key)
            return True
        # The steps that didn't edit it until now: this edit isn't theirs.
        unedited = [
            step
            for step in self._reading
            if step._reads.get(key, (None,))[0] is held
            and _fingerprint(held) == step._reads[key][1]
        ]
        same_since = [
            before
            for before in self._compared()
            if key in before.values
            and before.values[key].value is held
            and before.values[key].unchanged()
        ]
        try:
            value = updated(held, value, kept)
        except Exception as error:
            # A class of the workflow's own can refuse to be changed. The run
            # goes on with what it holds, as it does without recorded changes.
            logger.warning(
                "What a finished step changed in a ctx.state value is missing: a list or dict in "
                "it refused the change (%s). A later step may bring it back.",
                type(error).__name__,
            )
            change.value = held
            self._behind.add(key)
            return False
        self._behind.discard(key)
        change.value = value
        if value is held:
            self._touch(key, held, edit=True)
            now = _fingerprint(held) if unedited else None
            if now is not None:
                for step in unedited:
                    step._reads[key] = (held, now)
        else:
            self._put(key, value)
            same_since = self._compared()
        if key in self._held:
            for before in same_since:
                before.values[key] = self._as_now(key, value)
        return True

    def _forget_held(self, key: Any) -> None:
        """``key`` got a value that no other code can hold yet."""
        self._held.pop(key, None)
        for held in self._compared():
            held.values.pop(key, None)

    def _put_saved(self, key: Any, change: _Change, *, late: bool = False) -> bool:
        """Make ``key`` hold what the saved state has for it."""
        if key not in self._saved.values:
            # Without a value, but not lost: it was deleted before the pause.
            change.value = _UNKNOWN if self._saved.lacks(key) else _DELETED
            self._put(key, change.value)
            return True
        saved = self._saved.values[key]
        held = self._values.get(key, _MISSING)
        untouched = key in self._unread and not self._handed_out
        if untouched or (held is not _MISSING and _same(held, saved)):
            # Other code may hold it, and goes on to edit it.
            change.value = held
            return False
        if self._stays_an_object(key, change):
            return False
        kept = None
        if late:
            # Later than the step's own change, so where the parts were then
            # isn't known.
            kept = ONLY_THE_VALUE if change.edit else None
        elif change.digest is not None:
            if change.digest == _digest(saved):
                kept = change.kept
            elif key in self._set_again and _json_kind(held) is _json_kind(saved):
                # The saved value also has later edits, by code that runs again
                # and has set the key here. It makes those edits again too, so
                # with the saved value they would be there twice. A later step
                # can bring this one's change back. A known limit: if none does,
                # it is missing, as it is without recorded changes.
                logger.warning(
                    "What a finished step changed in a ctx.state value is missing: the value was "
                    "too large to record with the step, and it changed again before the run "
                    "paused. A later step may bring it back."
                )
                change.value = held
                self._behind.add(key)
                return False
            elif change.edit:
                # Nothing has set the key since the run went on, so it takes the
                # saved value. Where the parts of that were isn't known.
                kept = ONLY_THE_VALUE
        # A copy for each use: the run may edit it.
        replaced = self._hold(key, change, json.loads(json.dumps(saved)), kept)
        if kept is None:
            self._unread.add(key)
        return replaced

    def _is_made_of_the_saved(self, key: Any, at: int) -> bool:
        """Whether ``key`` was set to a value made of the saved one, which has
        what was changed by ``at``.

        Workflow code often fills in defaults, as in ``{"items": [], **saved}``.
        A recorded change would take out what the saved value had after it.
        Known limit: this isn't seen when that code copied every level.
        """
        saved = self._handed_saved.get(key)
        if saved is None or at > self._saved.newest or key not in self._set_seq:
            return False
        return key in self._values and saved.has_part_of(self._values[key])

    def _stays_an_object(self, key: Any, change: _Change) -> bool:
        """Whether ``key`` keeps an object of the workflow's own, such as a
        dataclass, instead of a step's change to it that isn't known.

        Code that runs again has set it here, and uses it as that object. The
        saved state could only have it as a dict.
        """
        held = self._values.get(key, _MISSING)
        if (
            change.value is not _UNKNOWN
            or change.digest is not None
            or key not in self._set_again
            or held is _MISSING
            or _as_json(held) is not None
        ):
            return False
        logger.warning(
            "What a finished step changed in a ctx.state value is missing: the value isn't "
            "JSON, so it couldn't be recorded with the step, and the run set it again. Keep "
            "lists, dicts, text and numbers in ctx.state to have such changes back."
        )
        change.value = held
        self._behind.add(key)
        return True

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


def changes_of_step(run_id: str, name: str = "") -> StepChanges | None:
    """What one step, tool or model call of ``run_id`` changes, or None.

    ``name`` tells it from the others that run in the same step.
    """
    log = _current_log.get()
    if log is None or log.run_id != run_id:
        return None
    return StepChanges(log, _running_step.get(), name)


class StepChanges:
    """What one step changed, over all the tries this worker makes of it.

    A failed try's changes stay in the state, so they stay in the record too.
    """

    def __init__(self, log: StepStateLog, outer: StepChanges | None, name: str) -> None:
        self._log = log
        self._outer = outer
        # The names of the steps it runs in, the outermost first, and its own.
        self._path: tuple[str, ...] = (*(outer._path if outer is not None else ()), name)
        self._open = False
        self._latest = _Latest()
        self._reads: dict[Any, tuple[Any, bytes]] = {}
        # Whether another step was called before this one ended, or the other way
        # round, in any of its tries. The code of the two needn't run at the same
        # time: the runtime's answers can come one after the other, and workflow
        # code can act on one result before the other step's code starts.
        self._beside = False
        # Keys that it, or a step inside it, set or deleted, with the last such
        # change. Of the others it only edits the value, and says which parts of
        # that it kept.
        self._replaced: dict[Any, _Change] = {}
        self._replaced_all = False
        # Keys that had a list or dict when it first set them, since any clear.
        self._found: set[Any] = set()
        self._first: dict[Any, Before] = {}
        # The state as this step knows it, once it was handed out as a dict.
        # Where the state differs, that dict was edited.
        self._whole: dict[Any, Any] | None = None
        # Whether code before it got that dict, and not the step itself.
        self._whole_from_before = False
        self._asked_at = 0
        # The changes as the last try left them, ready to be recorded.
        self._written: _Written | None = None

    def asking(self) -> None:
        """The runtime is asked about the step from here on."""
        log = self._log
        if log._have_whole:
            with log.lock:
                for step in self._enclosing():
                    if step._open:
                        step._note_whole()
        self._asked_at = log._seq

    def begins(self) -> None:
        """It is called, or tried again after a wait."""
        log = self._log
        with log.lock:
            if self in log._called:
                return
            around = self._enclosing()
            log._called[self] = _Held({})
            for other in log._called:
                if other is not self and other not in around and self not in other._enclosing():
                    self._beside = other._beside = True

    def ends(self) -> None:
        """The code that called it goes on."""
        self._closes()
        # Only its record needed what it first read.
        self._first.clear()

    def _closes(self) -> None:
        with self._log.lock:
            self._log._called.pop(self, None)

    @contextmanager
    def all_tries(self) -> Iterator[None]:
        """Around every try of the step, and recording how it ended."""
        self.begins()
        try:
            yield
        finally:
            self.ends()

    @contextmanager
    def waiting(self) -> Iterator[None]:
        """Between two tries, when it counts as ended."""
        self._closes()
        try:
            yield
        finally:
            self.begins()

    def _note_first(self, key: Any, value: Any, *, seen: bool = True) -> None:
        """Keep how ``value`` was before the step changes it. Without having
        ``seen`` it in the state, the step can only have it from elsewhere, and
        may have edited it already."""
        if key in self._first or not self._may_only_edit(key) or json_kind(value) is None:
            return
        called = self._log._called.get(self)
        known = called.values.get(key) if called is not None else None
        if known is not None and known.value is value:
            self._first[key] = known
        elif seen:
            self._first[key] = self._log._as_now(key, value)

    def _note_found(self, key: Any, held: Any) -> None:
        """Before a change that gives ``key`` another value than ``held``."""
        if key not in self._replaced and json_kind(held) is not None:
            self._found.add(key)

    def _may_only_edit(self, key: Any) -> bool:
        return not self._replaced_all and key not in self._replaced

    @contextmanager
    def running(self) -> Iterator[None]:
        """Around one try of the step."""
        token = _running_step.set(self)
        log = self._log
        # Not called by itself: then it is only called for as long as it runs.
        alone = self not in log._called
        self.begins()
        with log.lock:
            log._starts(self)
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
            if alone:
                self._closes()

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
            into = [step for step in self._enclosing() if step._open]
            # What this worker has already. Bringing it back once more would
            # undo what was edited since in the objects that the state holds.
            here = {}
            for name, change in record.changes:
                known = log._here.get((self._path, name, change.at))
                if known is not None and log._stands(known[0], known[1]):
                    here[name] = known
            made = False
            if record.every is not None:
                made = self._replay_every(record.every, into, {key for key, _, _ in here.values()})
            for name, change in sorted(record.changes, key=lambda item: item[1].at):
                change.step = self
                if name in here:
                    self._replay_here(here[name], change, into)
                elif self._replay_change(name, change, into):
                    made = True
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

    def _replay_change(self, key: Any, change: _Change, into: list[StepChanges]) -> bool:
        log = self._log
        recorded_at = change.at
        known = log._latest.of(key)
        change.won = self._wins(self._rival(key, known), change)
        replaced = False
        held = log._values.get(key)
        for step in into:
            if not change.edit:
                step._note_found(key, held)
        if change.won:
            if change.kept is not None and json_kind(held) is not None:
                for step in into:
                    step._note_first(key, held)
            replaced = log._apply(key, change)
            self._follow(known, change)
            log._latest.by_key[key] = change
        log._seq += 1
        change.seq = log._seq
        if replaced:
            log._set_now(key, change)
        log._here[(self._path, key, recorded_at)] = (key, change.seq, change.won)
        for step in into:
            if self._wins(self._rival(key, step._latest.of(key)), change):
                step._latest.by_key[key] = change
            if not change.edit:
                step._replaced[key] = step._latest.by_key.get(key, change)
        return change.won

    def _replay_here(
        self, here: tuple[Any, int, bool], change: _Change, into: list[StepChanges]
    ) -> None:
        """The state has the change, so only the steps around it take it over."""
        log = self._log
        key, change.seq, change.won = here
        if change.won and key in log._values and log._set_seq.get(key, 0) <= change.seq:
            recorded, change.value = change.value, log._values[key]
            unedited = recorded is not _UNKNOWN and _same(change.value, recorded)
        else:
            unedited = False
        for step in into:
            known = step._latest.of(key)
            if known is None or (known.seq < change.seq and self._wins(known, change)):
                step._latest.by_key[key] = change
            if change.kept is not None and key not in step._first and step._may_only_edit(key):
                # The step around it was started again as a whole, and finds the
                # change made. Where the parts were before is known from the
                # record, unless something edited the value since.
                kept = ONLY_THE_VALUE if change.edit else Kept(others_new=True)
                step._first[key] = Before.changed_since(
                    log._values.get(key), change.kept if unedited else kept
                )
            if not change.edit:
                step._replaced[key] = step._latest.by_key.get(key, change)

    def _replay_every(self, change: _Change, into: list[StepChanges], here: set[Any]) -> bool:
        """A clear, or a record without any values: a change to every key."""
        log = self._log
        change.step = self
        change.seq = log._seq
        recorded_at = change.at
        since = log._made_here.get(recorded_at, 0) if change.value is _UNKNOWN else 0
        had = since or log._every_here.get((self._path, recorded_at), 0)

        # The keys that keep what they hold, worked out before any changes.
        stays = {*here, *(key for key in log._values if log._is_made_of_the_saved(key, change.at))}
        if had:
            stays.update(key for key in {*log._set_seq, *log._values} if log._stands(key, had))
        # The keys that something else changed since then, which this replaces.
        replaced: dict[Any, _Change] = {}
        # What takes the place of a key's change that is newer than this one,
        # but which this one follows. Moving this one itself would also undo
        # what steps beside it changed in between.
        instead: dict[Any, _Change] = {}
        for key, known in log._latest.by_key.items():
            if key in stays or known.at <= change.at:
                continue
            if self._wins(self._rival(key, known), change):
                instead[key] = _Change(change.at, change.value, change.seq, self, recorded=True)
                if log._apply(key, instead[key]):
                    replaced[key] = instead[key]
                self._follow(known, instead[key])
        for step in into:
            self._take_every(step._latest, change, instead, stays)
            step._replaced_all = True
            # Its record has the clear, so it needs what the step sets after that.
            step._found.clear()
        if since > log._all_lost_until:
            # Written on this worker, so the state has what the step changed,
            # and which other keys there are is known. Only the keys that
            # something set since are lost.
            for key in [key for key in log._set_seq if key not in stays and key not in instead]:
                known_change = log._latest.of(key)
                if self._wins(self._rival(key, known_change), change):
                    lost = _Change(change.at, _UNKNOWN, change.seq, self, recorded=True)
                    log._put(key, _UNKNOWN)
                    log._latest.by_key[key] = replaced[key] = lost
                    self._follow(known_change, lost)
            log._latest.by_key.update(instead)
            made = True
        else:
            made = bool(instead)
            if self._take_every(log._latest, change, instead, stays):
                made = True
                self._change_every(change, stays, replaced)
        log._seq += 1
        change.seq = log._seq
        for key, made_instead in replaced.items():
            made_instead.seq = change.seq
            log._set_now(key, made_instead)
        log._every_here[(self._path, recorded_at)] = change.seq
        return made

    def _change_every(self, change: _Change, stays: set[Any], replaced: dict[Any, _Change]) -> None:
        """Make the state what ``change`` left, but for the keys changed later."""
        log = self._log
        later = {*log._latest.by_key, *(stays & log._values.keys())}
        saved_later = [
            key
            for key in {*log._saved.late, *log._saved.late_unless_set} - later
            if change.at < (log._saved_late(key) or 0)
        ]
        replaced.update(dict.fromkeys({*log._values, *log._set_seq, *saved_later} - later, change))
        if change.value is _UNKNOWN and change.at in log._saved.includes:
            for key in {*log._values, *log._saved.values, *log._lost} - later:
                log._put_saved(key, _Change(change.at, _UNKNOWN, change.seq, self))
            log._lost |= log._saved.lost - log._saved.values.keys() - later
            log._all_lost = log._saved.all_lost
            log._not_lost = (log._saved.not_lost - later) | self._known_absent(later)
        else:
            for key in [key for key in log._values if key not in later]:
                log._put(key, _DELETED)
            log._lost &= later
            log._all_lost = change.value is _UNKNOWN
            log._not_lost = self._known_absent(later)
        for key in saved_later:
            log._apply(key, _Change(change.at, change.value, change.seq, self))

    def _known_absent(self, keys: set[Any]) -> set[Any]:
        log = self._log
        if not log._all_lost:
            return set()
        return {key for key in keys if key not in log._values and key not in log._lost}

    def _take_every(
        self,
        latest: _Latest,
        change: _Change,
        instead: dict[Any, _Change],
        stays: set[Any],
    ) -> bool:
        known_every = latest.every
        wins = self._wins(known_every, change)
        for key, known in list(latest.by_key.items()):
            if key not in stays and self._wins(self._rival(key, known), change):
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

    def _rival(self, key: Any, known: _Change | None) -> _Change | None:
        """What a recorded change of ``key`` is compared with.

        When the step around this one only edited the value of a step beside
        them, that step's change decides: it isn't replaced for the edit. One
        that is inside the step around this one is reached again after it.
        """
        if known is None or not known.edit or known.seq > self._asked_at:
            return known
        enclosing = self._enclosing()
        by = self._log._last_set_by(key)
        if known.step not in enclosing or by is None or by.seq > known.seq:
            return known
        around = known.step._path
        if by.step is not None and by.step._path[: len(around)] == around:
            return known
        return known if by.step in enclosing else by

    def _wins(self, known: _Change | None, change: _Change) -> bool:
        """Whether a recorded change of this step replaces the one a key has.

        A step this one runs in made its change before it got here, so the
        recorded one follows it. Any other step ran beside this one, and the
        later ``at`` wins. A change made while the runtime was asked stays.
        Two workers can give the same ``at``. Then the names of the steps
        decide, so that each worker chooses the same one.
        """
        if known is None:
            return True
        enclosing = self._enclosing()
        by = known.step
        if known.follows is not None and known.follows[0] in enclosing:
            # Both are inside the step that ran again, in their old order.
            return self._later(change.at, known.follows[1], by)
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
        return by in enclosing or self._later(change.at, known.at, by)

    def _later(self, at: int, other: int, by: StepChanges | None) -> bool:
        # The first names that differ are those of the outermost such steps.
        # Python orders text as its UTF-8 bytes are ordered.
        return at > other or (at == other and (by is None or self._path >= by._path))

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
            changes = self._to_record()
            for key, change in self._latest.by_key.items():
                if changes.get(key) is not change:
                    log._unrecorded.add(key)
            has_changes = bool(changes) or self._latest.every is not None
            self._written = _Written(self, changes) if has_changes else None
            among_others = self._beside or log._recorded.beside or len(log._running) > 1
            for key, change in changes.items():
                log._here[(self._path, json_name(key), change.at)] = (key, change.seq, change.won)
                value = log._values.get(key, _DELETED)
                if change.value is value:
                    log._unrecorded.discard(key)
                    if among_others and json_kind(value) is not None:
                        # What changes from here on is in no record yet.
                        log._recorded.values[key] = log._as_now(key, value)
            if self._latest.every is not None:
                every = self._latest.every
                log._every_here[(self._path, every.at)] = every.seq
            # What another thread of it changes from here on isn't in the record.
            self._open = False

    def _to_record(self) -> dict[Any, _Change]:
        """The changes that go into the step's record.

        A step that ran beside another leaves out a list or dict that it only
        edited, or that it set in the place of another, as it can be made of that
        one: ``{**job, "done": True}``. A record has the whole value, and workflow
        code can have changed that too, as when it notes each step's result. It
        makes its changes again on another worker, where the record would make
        them twice, or take them back. So what such steps change is missing there
        unless a pause saved it, as it is without recorded changes. On this worker
        the change still counts in the order of changes.
        """
        if not self._beside:
            return self._latest.by_key
        changes = {}
        for key, change in self._latest.by_key.items():
            if change.edit:
                own = self._replaced.get(key)
                if own is None:
                    continue
                if own.value is not change.value:
                    # Something else gave the key another value, which it edited.
                    change = own
            if key not in self._found or json_kind(change.value) is None:
                changes[key] = change
        return changes

    def _let_go(self) -> None:
        """Keep no more of the state: each copy is kept up to date while it's here."""
        with self._log.lock:
            self._reads.clear()
            self._whole = None
            self._log._have_whole.discard(self)
            self._log._reading.discard(self)
            self._log._stops(self)

    def _note_edits(self) -> None:
        log = self._log
        steps = [self, *(step for step in self._enclosing() if step._open)]
        # Without any, looking at the state would start to save one.
        values = log._values if self._reads or self._whole is not None or self._latest else {}
        if log._held:
            values = log._values

        def note(key: Any, value: Any) -> None:
            log._touch(key, value, edit=True)
            log._note(steps, key, value, edit=True)

        # Workflow code can have edited the same object while the step ran. That
        # is recorded here too, and made twice on another worker.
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
        self._note_whole()
        if self._beside:
            return
        for key, held_before in log._called[self].values.items():
            value = values.get(key, _MISSING)
            if held_before.value is not value or held_before.unchanged():
                continue
            own = self._latest.by_key.get(key)
            if own is None or own.value is not value:
                note(key, value)
            if self._may_only_edit(key):
                self._first.setdefault(key, held_before)

    def _note_whole(self) -> None:
        """Note what the step changed in the dict that it was handed."""
        if self._whole is None or (self._whole_from_before and self._beside):
            # Code beside it can have made such a change, and makes it again.
            return
        log = self._log
        steps = [self, *(step for step in self._enclosing() if step._open)]
        # Keys can come and go in it unseen.
        whole, values = self._whole, log._values
        for key in [*values, *(key for key in whole if key not in values)]:
            value = values.get(key, _DELETED)
            if value is not whole.get(key, _DELETED):
                for step in steps:
                    step._note_found(key, whole.get(key))
                log._touch(key, value)
                log._given(key, value)
                log._note(steps, key, value)


@dataclass(slots=True, repr=False)
class _Entry:
    """One key's change as JSON, in the form that is recorded."""

    at: int
    head: bytes
    body: bytes = _TOO_LARGE
    #: The value, to tell in a shorter form what it was.
    text: bytes | None = None
    #: The containers it kept, if any, and whether its outermost one is among them.
    kept: bytes | None = None
    edit: bool = False
    was_unknown: bool = False

    def shorter(self) -> Iterator[bytes]:
        """Each says less than the one before it."""
        if self.text is not None:
            if self.kept is not None:
                # The value counts for more than where its parts were.
                yield b'"value":%b%b}' % (self.text, b',"edited":%b' % _LEAST if self.edit else b"")
            digest = b'"sha256":"%b"}' % _digest(json.loads(self.text)).encode()
            if self.kept is not None:
                yield b'"too_large":true,"edited":%b,%b' % (self.kept, digest)
            if self.edit:
                yield b'"too_large":true,"edited":%b,%b' % (_LEAST, digest)
            else:
                yield b'"too_large":true,%b' % digest
        yield _TOO_LARGE


class _Written:
    """One step's changes as JSON, before they are made to fit."""

    def __init__(self, step: StepChanges, changes: dict[Any, _Change]) -> None:
        latest = step._latest
        every = latest.every
        self._cleared_at = every.at if every is not None and every.value is _DELETED else None
        self._newest = max(
            [change.at for change in changes.values()] + ([every.at] if every else [])
        )
        # An inner step's record had lost every key, so this one has too.
        self._all_unknown = every is not None and every.value is _UNKNOWN
        self._entries: list[_Entry] = []
        if self._all_unknown:
            return
        for key, change in changes.items():
            name = _as_json(json_name(key))
            if name is None or name == b"null":
                logger.warning(
                    "A ctx.state key of type %s can't be recorded: use text", type(key).__name__
                )
                continue
            entry = _Entry(change.at, b'{"key":%b,"at":%d,' % (name, change.at))
            self._entries.append(entry)
            if change.value is _DELETED:
                entry.body = b'"deleted":true}'
                continue
            if change.value is _UNKNOWN:
                entry.was_unknown = True
                continue
            entry.text = _as_json(change.value)
            if entry.text is None:
                continue
            entry.body = b'"value":%b}' % entry.text
            before = step._first.get(key)
            if before is not None and json_kind(change.value) is not None:
                self._add_kept(entry, change.value, before, step._may_only_edit(key))

    @staticmethod
    def _add_kept(entry: _Entry, value: Any, before: Before, only_edit: bool) -> None:
        try:
            kept = before.kept(value, set_anew=not only_edit)
        except Exception:
            # Nested too deep, or code of the value's own raised.
            return
        if only_edit or kept.places:
            entry.kept, entry.edit = _as_json(kept.entries()), kept.outermost
            entry.body = b'"value":%b,"edited":%b}' % (entry.text, entry.kept)

    def fitted(self, room: int) -> tuple[bytes, list[int]]:
        """The record in ``room`` bytes, and the ``at`` of each change made
        here that it holds no value for.

        It is made shorter in rounds. In each, every change takes its next
        form, the largest first, until the record fits.
        """
        cleared = b"null" if self._cleared_at is None else b"%d" % self._cleared_at
        start, end = b'{"cleared_at":%b,"changes":[' % cleared, b"]}"
        entries = sorted(self._entries, key=lambda entry: entry.at)
        bodies = [entry.body for entry in entries]
        size = len(start) + len(end) + max(len(entries) - 1, 0)
        size += sum(len(entry.head) + len(entry.body) for entry in entries)
        forms = {}
        if size > room:
            forms = {index: entry.shorter() for index, entry in enumerate(entries)}
        while size > room and forms:
            for index in sorted(forms, key=lambda i: len(bodies[i]), reverse=True):
                body = next(forms[index], None)
                if body is None:
                    del forms[index]
                elif len(body) < len(bodies[index]):
                    size -= len(bodies[index]) - len(body)
                    bodies[index] = body
                if size <= room:
                    break
        if self._all_unknown or size > room:
            return b'{"all_too_large_at":%d}' % self._newest, [self._newest]
        record = b",".join(entry.head + body for entry, body in zip(entries, bodies))
        return start + record + end, [
            entry.at
            for entry, body in zip(entries, bodies)
            if body.startswith(b'"too_large"') and not entry.was_unknown
        ]
