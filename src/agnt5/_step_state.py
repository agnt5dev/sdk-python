"""Bringing back what finished steps changed in ``ctx.state``.

A finished step isn't run again when its run goes on, so its changes to
``ctx.state`` have to come back with its result. State comes back for steps that
run one at a time: such a step records its last change to each key with its
outcome, and a run that skips the step makes them again.

Each change has an ``at``: a clock that never goes back within a run. Of two
recorded changes to one key the later one wins.

After a pause the saved state wins over every change recorded before it. It has
them all, and the run can skip the code that changed a key since. One case puts
the saved value back: code that runs again set the key without having read it, and
the step was the last to change that key before the pause. See ``_lacks_saved``.

A step runs alone when no other step, question or sleep is open from its call
until its caller gets the result. Another one that changed the state only records
that it did. A run that gets to such a marker takes back what it got from records
since the state was last saved: half of the changes can be worse than none. From a
change like that on, nothing is recorded until a pause saves the state.

It is on when the runtime hands the recorded changes back, which sdk-core says
in a dispatch's metadata. Without that nothing is recorded or brought back.

Code can hold a list or dict of the state, and edit it there. A change that kept
such objects says which, so that it goes into the same ones: see
``_held_values``.

Known limits:

- An entry that workflow code adds to a list after a recorded edit of it keeps
  that edit there when the run gets to a marker.
- What workflow code edits while the code of a step runs can be there twice on
  another worker, whether that step uses the value or not: the step recorded the
  edit, and the code runs again. Or the step's own change is missing, after a
  pause or when a step around it is tried again. Only what that code changes
  before the step's own code starts is noticed.
- Code between two skipped steps reads the saved state after a pause, not what
  the first step left.
- Workflow code that sets a value, and edits it again after a step, without a
  check whether it did so before the pause, loses the step's change.
- Results of steps side by side that workflow code collects in the state are
  changes beside the steps that still run, so little of such a run is recorded.
- A pause can save the state before the run gets to a step that an earlier worker
  finished, if branches sleep with something else than ``ctx.sleep``, or in a
  step that is tried again and changes the same keys first. That step's changes
  count as saved, and are missing.
- What a finished step left running edits in an object it took before the step
  ended isn't seen.
- A step that replaces a list with a copy, fails and is tried again can lose
  what it then edits through the old list.
- What a step edits in an object that isn't JSON, such as a dataclass, is
  missing when the run set the object again. Without the step reading the object
  from the state, the edit isn't seen at all.
- Code sets a list or dict, and keeps hold of one inside it. When it sets it
  again after a pause, and more than one change before the pause was made in
  there, what the code then edits in the inner one can be missing: what is held
  isn't what the last step found. See ``_held_values.updated``. Only the value
  itself is still the one that code holds.
- If workflow code replaced that value, and doesn't again after the pause, an
  edit of the old one goes into the new one.
- When a step's changes together pass 64 KiB, its record can have a value without
  where the parts of it were. Edits through an item that code held can then be
  missing.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import pickle
import threading
import time
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ._held_values import (
    ONLY_THE_VALUE,
    Before,
    Kept,
    NotAsFoundError,
    cant_compare,
    json_kind,
    json_name,
    same,
    updated,
)
from .exceptions import StateLoadError, WaitingForUserInputException, _LostStateValueError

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

_ALL_IN_PLACE = Kept([((), ())])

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
    #: For a recorded change, the containers it kept, if any.
    kept: Kept | None = None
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
        # Without a mark, an older SDK saved it, or a worker with this turned off.
        # Nothing says then which changes it has, so it counts as having them all.
        self.unmarked = bool(raw_state) and not raw_through
        self._values: dict[str, Any] | None = None
        through = _parse_through(raw_through)
        #: What was recorded by then is in the state, or was followed up there.
        self.newest: float = math.inf if self.unmarked else through.get("at", 0)
        #: For each key that a step changed last, the ``at`` its record has.
        self.last: dict[Any, int] = through.get("last", {})
        self.lost: set[Any] = set(through.get("lost", ()))
        self.all_lost: bool = through.get("all_lost", False)
        self.not_lost: set[Any] = set(through.get("not_lost", ()))

    @property
    def values(self) -> dict[str, Any]:
        """Its own copy: the run may have edited the one it started from."""
        values = self._values
        if values is None:
            values = self._values = json.loads(self._raw) if self._raw else {}
        return values

    def value(self, key: Any) -> Any:
        """What it has for ``key``, as a copy, as the run may edit it."""
        if key in self.values:
            return json.loads(json.dumps(self.values[key]))
        lost = key in self.lost or (self.all_lost and key not in self.not_lost)
        return _UNKNOWN if lost else _DELETED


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
            "last": dict,
        }
        if not isinstance(through, dict) or any(
            not isinstance(through[name], kind) for name, kind in kinds.items() if name in through
        ):
            raise ValueError("unexpected shape")
        if any(
            type(at) is not int for at in (through.get("at", 0), *through.get("last", {}).values())
        ):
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
    #: When a step ended that changed the state, but didn't record how.
    not_recorded_at: int | None = None


def _read_record(payload: bytes) -> _Record:
    def at(value: Any) -> int:
        if type(value) is not int:
            raise ValueError("an 'at' is not a whole number")
        return value

    try:
        record = json.loads(payload)
        if record.get("not_recorded"):
            return _Record(None, [], at(record["at"]))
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
                if "edited" in entry:
                    change.kept = Kept.read(entry["edited"], entry.get("before"))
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


def _before(value: Any) -> Before:
    if json_kind(value) is None:
        return Before(value)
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
        self._newest = time.time_ns() // 1000 if self._saved.unmarked else int(self._saved.newest)
        # When each key was last set or deleted here, and by which step or
        # record. An edit in place isn't here: the key holds the same object.
        self._set_seq: dict[Any, int] = {}
        self._set_by: dict[Any, _Change] = {}
        # When each list or dict was seen to be edited since it was last looked at.
        self._edit_seq: dict[Any, int] = {}
        # When code outside steps got the outcomes of steps, see ``StepChanges.replay``.
        self._outcomes: list[tuple[float, int]] = []
        # Keys that code which runs again set, deleted or cleared here, each with
        # whether it had read the key before, and the keys that were read.
        self._set_again: dict[Any, bool] = {}
        self._read: set[Any] = set()
        # For each key that a step changed last, the ``at`` its record has.
        self._last: dict[Any, int] = dict(self._saved.last)
        # Keys that lack what a finished step changed, as they can't take it.
        self._behind: set[Any] = set()
        # Keys that still have a value which a finished step had replaced before
        # the pause. A later step's edit was in the new one.
        self._outdated: set[Any] = set()
        # What this worker has already, as it made the change or brought it back:
        # each recorded change, by step, key and ``at``, with the key here, when
        # it had it, and whether the key got it.
        self._here: dict[tuple[tuple[str, ...], str, int], tuple[Any, int, bool]] = {}
        self._every_here: dict[tuple[tuple[str, ...], int], int] = {}
        # How often the run changed the state in a way that no record says, and
        # how many of those a step records that ran alone around them. While
        # there are more, nothing is recorded until the state is saved. Otherwise
        # another worker would have later changes without those they were made on.
        self._unrecorded = 0
        self._recorded_around = 0
        # When each key was last changed in such a way here.
        self._unrecorded_seq: dict[Any, int] = {}
        # Steps that recorded no more than that, with their ``at``, whose change
        # this worker has made or went on without already.
        self._markers_here: set[tuple[tuple[str, ...], int]] = set()
        # For each key with recorded changes, what it held without them, or None
        # when that can't be told, and what the last one left.
        self._own: dict[Any, Before | None] = {}
        self._left: dict[Any, Before] = {}
        # The same, once a recorded change gave the key another object, as the
        # first one was then. Code that holds it can go on to edit it.
        self._own_then: dict[Any, Before] = {}
        # What was recorded by then isn't brought back: a later change is in no
        # record, and half of what the run had can be worse than nothing.
        self._not_before = 0
        # When code outside steps last cleared the state.
        self._cleared = 0
        self._warned = False
        # The questions and sleeps that the run waits for.
        self._waits = 0
        # What work that a finished step left running was the last to read, to see later whether it edited that.
        self._late_reads: dict[Any, tuple[StepChanges, Any, bytes]] = {}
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
        # The running steps that read a value they can edit.
        self._reading: set[StepChanges] = set()
        # Keys whose list or dict other code can hold, as the state handed it
        # out or was given it, and how each was when that was last looked at.
        self._held: dict[Any, Before] = {}
        # The steps that were called and didn't end, each with the held values
        # as they were when its code started, and those whose code runs now.
        self._called: dict[StepChanges, dict[Any, Before]] = {}
        self._running: set[StepChanges] = set()

    # What WorkflowState calls. The caller holds ``lock`` for a change, and has
    # already made it in the state itself.

    def read(self, key: Any) -> None:
        """Before ``key``'s value is handed out."""
        with self.lock:
            self._read.add(key)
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
            self._handed_out = True
            for key in list(self._values):
                self.read(key)
            for step in self._open_steps():
                # An earlier copy stays: what it doesn't match is still to be
                # noted, when the step ends.
                if step._whole is None:
                    step._whole = dict(self._values)
                    self._have_whole.add(step)

    def changed(self, key: Any, value: Any = _DELETED, *, held: Any = None) -> None:
        """``held`` is what the key had until now. Setting that again only says
        that it was edited: other code that holds it still does."""
        edit = held is value and json_kind(value) is not None
        steps = self._open_steps()
        for step in steps:
            step._note_first(key, held, seen=False)
        late = None if edit else self._late_reads.pop(key, None)
        if late is not None and late[1] is held and _fingerprint(held) != late[2]:
            # Seen only now, and the new value can be a copy that has the edit.
            self._not_recorded({key: self._seq + 1}, late[0])
        self._touch(key, value, edit=edit)
        if not edit:
            self._given(key, value)
        left_by = self._left_running()
        if steps or left_by is not None:
            self._note(steps, key, value, edit=edit, by=left_by)
            if left_by is not None:
                self._not_recorded({key: self._seq}, left_by)

    def clear(self) -> None:
        """Clear the state, which ``changed`` can't be told about afterwards."""
        self._seq += 1
        keys = {*self._values, *self._lost, *self._set_seq}
        self._set_seq.update(dict.fromkeys(keys, self._seq))
        for key in keys:
            self._set_again.setdefault(key, self._was_read(key))
        self._last.clear()
        self._held.clear()
        for held in self._compared():
            held.clear()
        if self._all_lost:
            self._all_lost_until = self._seq
        self._values.clear()
        for step in self._have_whole:
            step._whole = {}
        self._lost.clear()
        self._not_lost.clear()
        self._all_lost = False
        for known in (self._own, self._left):
            known.clear()
        steps = self._open_steps()
        left_by = self._left_running()
        if not steps and left_by is None:
            self._cleared = self._seq
        if steps or left_by is not None:
            change = _Change(self._next_at(), _DELETED, self._seq, left_by or steps[0])
            for latest in (self._latest, *(step._latest for step in steps)):
                latest.by_key.clear()
                latest.every = change
            for step in steps:
                step._replaced_all = True
                step._replaced.clear()
            self._set_by.update(dict.fromkeys(keys, change))
            if left_by is not None:
                self._not_recorded(dict.fromkeys(keys, self._seq), left_by)

    @property
    def lost_keys(self) -> set[Any]:
        return set(self._lost)

    @contextmanager
    def waits(self) -> Iterator[None]:
        """A question or sleep is open from here on, unless the block fails or is
        cancelled before the run pauses. A step beside it doesn't run alone: the
        run goes on with the answer, and then gets to the step. One that asks or
        sleeps itself can."""
        with self.lock:
            self._waits += 1
            asking = self._open_steps()
            for step in self._called:
                step._beside = step._beside or step not in asking
        try:
            yield
        except WaitingForUserInputException:
            raise
        except BaseException:
            self.waited()
            raise

    def waited(self) -> None:
        with self.lock:
            self._waits -= 1

    def through(self) -> dict[str, Any]:
        """What the state saved now includes, saved beside it."""
        with self.lock:
            for key in list(self._late_reads):
                self._note_late_edit(key)
            for key in list(self._held):
                if json_kind(self._values.get(key)) is not None:
                    self._as_now(key, self._values[key])
            through: dict[str, Any] = {}
            if self._newest:
                through["at"] = self._newest
            # An edit of the whole state as a dict would go unseen.
            named = [] if self._handed_out else [key for key in self._last if isinstance(key, str)]
            if named:
                through["last"] = {key: self._last[key] for key in sorted(named)}
            if self._lost:
                through["lost"] = sorted(map(str, self._lost))
            if self._all_lost:
                through["all_lost"] = True
                if self._not_lost:
                    through["not_lost"] = sorted(map(str, self._not_lost))
            return through

    # The rest is for StepChanges.

    @property
    def _values(self) -> dict[Any, Any]:
        return self._entity.state._state

    def _warn_not_recorded(self, step: str) -> None:
        if not self._warned:
            self._warned = True
            logger.warning(
                "ctx.state changed while step %s ran beside other work, which can't be recorded. If "
                "the worker is lost before the run next pauses, every change that steps made since "
                "the last pause is missing. Return results from steps that run side by side, and "
                "change ctx.state once all of them are done.",
                step,
            )

    def _keep_own(self, key: Any) -> None:
        """Before a recorded change of ``key`` is made: keep what it holds without
        any, to put that back if the run gets to a marker."""
        if key not in self._own:
            lost = self._is_lost(key)
            self._own[key] = _before(_UNKNOWN if lost else self._values.get(key, _MISSING))
        elif not self._as_recorded(key):
            self._own[key] = None

    def _as_recorded(self, key: Any) -> bool:
        """Whether nothing changed ``key`` since the last recorded change to it."""
        left = self._left.get(key)
        return (
            left is not None and left.value is self._values.get(key, _MISSING) and left.unchanged()
        )

    def _reach_marker(self, step: StepChanges, at: int, into: list[StepChanges]) -> None:
        """A finished step changed the state beside others. What was recorded
        before is then half of what the run had, which can be worse than nothing.
        So each key gets back what it would have without recorded changes. Not
        on the worker that ran the step: that has all of it.

        Known limit: a key that other code edited after a recorded change keeps
        both, as its edit can't be told from the rest.
        """
        self._newest = max(self._newest, at)
        if at <= self._saved.newest:
            # The saved state has the change.
            return
        self._not_recorded()
        self._warn_not_recorded(step._path[-1])
        if (step._path, at) in self._markers_here:
            return
        self._markers_here.add((step._path, at))
        # Also what the run recorded later, as it can't have had this change.
        self._not_before = self._next_at()
        # Only a record can have lost keys that it doesn't name.
        self._all_lost = self._all_lost and self._saved.all_lost
        for key in list(self._own):
            own, as_recorded = self._own.pop(key), self._as_recorded(key)
            own_then = self._own_then.pop(key, None)
            self._left.pop(key, None)
            if own is None or not as_recorded:
                continue
            if own_then is None or own_then.unchanged():
                own.put_back()
            if own.value is _UNKNOWN:
                self._put(key, _UNKNOWN)
                continue
            value = _DELETED if own.value is _MISSING else own.value
            held = self._values.get(key)
            if key in self._held and json_kind(held) is json_kind(value) is not None:
                # Code took this list or dict since, and goes on to edit it.
                value = updated(held, value, _ALL_IN_PLACE)
            if value is _DELETED:
                self._values.pop(key, None)
            else:
                self._values[key] = value
            self._touch(key, value)
            self._forget_held(key)
            self._hand_out(key, value)
            change = _Change(self._next_at(), value, self._seq, step)
            for latest in (self._latest, *(one._latest for one in into)):
                latest.by_key[key] = change
            for one in into:
                one._replaced[key] = change
            self._set_by[key] = change

    def _not_recorded(
        self, keys: Mapping[Any, int] | None = None, left_by: StepChanges | None = None
    ) -> None:
        """The state changed in a way that no record says: on this worker when
        ``keys`` were. ``left_by`` is the finished step whose work did it, if one
        did."""
        self._changed_unrecorded(keys or {})
        if not self._has_gap:
            self._next_at()
        self._unrecorded += 1
        if left_by is not None:
            around = left_by._enclosing()
            for step in self._called:
                # Even if the change is only seen while this one runs.
                step._after_gap = step._after_gap or step not in around

    def _changed_unrecorded(self, keys: Mapping[Any, int]) -> None:
        for key, seq in keys.items():
            self._unrecorded_seq[key] = max(seq, self._unrecorded_seq.get(key, 0))

    @property
    def _has_gap(self) -> bool:
        return self._unrecorded > self._recorded_around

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
        self._set_again.setdefault(key, self._was_read(key))
        self._own.pop(key, None)
        self._left.pop(key, None)
        self._forget_held(key)
        if json_kind(value) is not None:
            self._hand_out(key, value)

    def _was_read(self, key: Any) -> bool:
        return self._handed_out or key in self._read

    def _hand_out(self, key: Any, value: Any) -> None:
        """Other code can hold ``value`` from here on."""
        if json_kind(value) is None:
            return
        missing = [held for held in self._compared() if key not in held]
        if missing or key not in self._held:
            before = self._held[key] = self._as_now(key, value)
            for held in missing:
                held[key] = before

    def _compared(self) -> list[dict[Any, Before]]:
        """All that is compared with the state once a step's code starts or ends."""
        return [
            held
            for step, held in self._called.items()
            if step in self._running or not step._started
        ]

    def _as_now(self, key: Any, value: Any) -> Before:
        known = self._held.get(key)
        if known is None or known.value is not value or not known.unchanged():
            if known is not None and known.value is value:
                self._seq += 1
                self._edit_seq[key] = self._seq
                self._last.pop(key, None)
            known = _before(value)
            if key in self._held:
                self._held[key] = known
        return known

    def _starts(self, step: StepChanges) -> None:
        """The code of ``step`` starts."""
        held = self._called[step]
        if not step._started:
            step._note_changed_first(held)
            held.clear()
        for key in list(self._held):
            if json_kind(self._values.get(key)) is not None:
                held[key] = self._as_now(key, self._values[key])
            else:
                del self._held[key]
        if self._handed_out and step._whole is None:
            # It can change the state through a dict that other code got.
            step._whole = dict(self._values)
            self._have_whole.add(step)
        self._running.add(step)

    def _stops(self, step: StepChanges) -> None:
        """The code of ``step`` is over, however it ended."""
        self._running.discard(step)
        self._called[step].clear()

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
            self._note(outer, key, value, edit=True, by=left_by)
            self._not_recorded({key: self._seq}, left_by)

    def _touch(self, key: Any, value: Any, *, edit: bool = False) -> None:
        self._seq += 1
        self._last.pop(key, None)
        if not edit:
            self._set_seq[key] = self._seq
            self._edit_seq.pop(key, None)
            self._behind.discard(key)
            self._outdated.discard(key)
        if self._handed_out:
            for whole in [step._whole for step in self._have_whole]:
                if whole is None:
                    continue
                if key in self._values:
                    whole[key] = self._values[key]
                else:
                    whole.pop(key, None)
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
        steps, which runs once for each worker, or that no record has. Making
        this one again would then lose the other."""
        return (
            self._set_seq.get(key, 0) <= seq
            or self._last_set_by(key) is None
            or self._unrecorded_seq.get(key, 0) > seq
        )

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
        at = change.at
        if self._stays(key, change, change.step):
            change.value = held if key in self._values else _DELETED
            if at <= self._saved.newest and not change.edit:
                self._outdated.add(key)
            return False
        if at <= self._saved.newest:
            # What other code left here goes, also when the run gets to a marker.
            self._own.pop(key, None)
            replaced = self._put_saved(key, change)
        else:
            self._keep_own(key)
            replaced = self._apply_changed(key, change, held)
            own = self._own[key]
            if own is not None and own.value is held is not self._values.get(key):
                self._own_then[key] = _before(held)
            self._left[key] = _before(self._values.get(key, _MISSING))
        if key not in self._behind:
            self._last[key] = at
        return replaced

    def _apply_changed(self, key: Any, change: _Change, held: Any) -> bool:
        if change.kept is not None and json_kind(held) is not None and _same(held, change.value):
            # What it holds has the change already: it is a copy that a step which
            # ran again made of what it had. Where the parts were before the
            # change says nothing about it.
            change.value = held
            return False
        if change.value is not _UNKNOWN:
            return self._hold(key, change, change.value, change.kept)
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
            if key in before and before[key].value is held and before[key].unchanged()
        ]
        try:
            value = updated(held, value, kept, as_found=change.at > self._saved.newest)
        except NotAsFoundError:
            # An edit through a part of it is missing then. In another part it
            # would be wrong.
            return self._hold(key, change, value, ONLY_THE_VALUE if change.edit else None)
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
            fingerprint = _fingerprint(held) if unedited else None
            if fingerprint is not None:
                for step in unedited:
                    step._reads[key] = (held, fingerprint)
        else:
            self._put(key, value)
            same_since = self._compared()
        if key in self._held:
            # Not an edit by other code.
            now = self._held[key] = _before(value)
            for before in same_since:
                before[key] = now
        return True

    def _forget_held(self, key: Any) -> None:
        """``key`` got a value that no other code can hold yet."""
        self._held.pop(key, None)
        for held in self._compared():
            held.pop(key, None)

    def _put_saved(self, key: Any, change: _Change) -> bool:
        """Make ``key`` hold what the saved state has for it, which is what the
        step left that recorded ``change``."""
        if self._stays_an_object(key, change):
            return False
        change.value = self._saved.value(key)
        if change.value is _UNKNOWN:
            self._put(key, _UNKNOWN)
            return True
        kept = None if change.edit and key in self._outdated else change.kept
        return self._hold(key, change, change.value, kept)

    def _stays(self, key: Any, change: _Change, step: StepChanges | None) -> bool:
        """Whether ``key`` keeps what it holds instead of a recorded change: it
        isn't clear that the change is newer."""
        if change.at <= self._saved.newest:
            stays = not self._lacks_saved(key, change.at)
        else:
            stays = change.at <= self._not_before
        return stays or (step is not None and self._changed_since_asked(key, step))

    def _lacks_saved(self, key: Any, at: int) -> bool:
        """Whether ``key`` lost its saved value, which the step left that made a
        change ``at``.

        The saved state is newer than what was recorded before. The run can have
        skipped the code that changed it since, as with a loop that goes on from
        a place in the state. So the change isn't made again. But code that runs
        again can set a key to what it starts with, and the step that it then
        skips was the last to change it. Code that read the key first can have
        made the new value of the saved one.
        """
        return self._set_again.get(key) is False and self._saved.last.get(key) == at

    def _changed_since_asked(self, key: Any, step: StepChanges) -> bool:
        """Whether code outside steps changed ``key`` after the runtime was asked
        about ``step``. That code went on without the step's result, as it did on
        the worker that ran the step. Which of the two came first there isn't
        known, unless it had the outcome of a later step: then it came second."""
        if self._set_seq.get(key, self._cleared) > step._asked_at:
            return self._last_set_by(key) is None
        value = self._values.get(key, _MISSING)
        if key in self._held and json_kind(value) is not None:
            self._as_now(key, value)
        return self._edit_seq.get(key, 0) > step._asked_at

    def _stays_an_object(self, key: Any, change: _Change) -> bool:
        """Whether ``key`` keeps an object of the workflow's own, such as a
        dataclass, instead of a step's change to it that isn't known.

        Code that runs again has set it here, and uses it as that object. The
        saved state could only have it as a dict.
        """
        held = self._values.get(key, _MISSING)
        if (
            change.value is not _UNKNOWN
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
        # Whether another step, a question or a sleep was open between its call
        # and its end, waits between its tries included. The code of the two
        # needn't run at the same time: the runtime's answers can come one after
        # the other, and workflow code can act on one result before the other
        # step's code starts.
        self._beside = False
        # Keys that it, or a step inside it, set or deleted, with the last such
        # change. Of the others it only edits the value, and says which parts of
        # that it kept.
        self._replaced: dict[Any, _Change] = {}
        self._replaced_all = False
        self._first: dict[Any, Before] = {}
        # The state as this step knows it, once it was handed out as a dict.
        # Where the state differs, that dict was edited.
        self._whole: dict[Any, Any] | None = None
        # Whether the run had changes in no record when it was called.
        self._after_gap = False
        # When it was called, whether its code ran since, and the keys that the
        # code around it changed in between.
        self._called_at: int | None = None
        self._started = False
        self._changed_first: set[Any] = set()
        # How many of the run's unrecorded changes its record has, once its last try ended.
        self._records_around = 0
        self._asked_at = 0
        # Where the runtime wrote how it ended. One that ended here did so after
        # all that an earlier worker recorded.
        self._ended_at = math.inf
        # When its code got the outcomes of the steps in it, in this try.
        self._outcomes: list[tuple[float, int]] = []
        # The changes as the last try left them, ready to be recorded.
        self._written: _Written | _NotRecorded | None = None

    def asking(self) -> None:
        """The runtime is asked about the step from here on."""
        log = self._log
        if log._have_whole:
            with log.lock:
                for step in self._enclosing():
                    if step._open:
                        step._note_whole()
        with log.lock:
            for key in list(log._held):
                value = log._values.get(key)
                if json_kind(value) is not None:
                    log._as_now(key, value)
            self._asked_at = log._seq
            if self._called_at is None:
                self._called_at = log._seq

    def follows_its_reader(self) -> None:
        """Its code starts once other code has read its stream, on every worker. So
        what that code changed since the call comes before it everywhere."""
        self._called_at = None

    def begins(self) -> None:
        """It is called."""
        log = self._log
        with log.lock:
            if self in log._called:
                return
            around = self._enclosing()
            log._called[self] = {}
            self._after_gap = log._has_gap
            self._beside = self._beside or log._waits > 0
            for other in log._called:
                if other is not self and other not in around and self not in other._enclosing():
                    self._beside = other._beside = True

    def ends(self, ended_at: int = 0) -> None:
        """The code that called it goes on. ``ended_at`` is for a step that is
        only replayed after that, see ``replay``."""
        log = self._log
        if ended_at:
            self._ended_at = ended_at
        with log.lock:
            self._is_over()
            outcomes = (self._outer or log)._outcomes
            if not outcomes or outcomes[-1][0] < self._ended_at:
                outcomes.append((self._ended_at, log._seq))
        # Only its record needed what it first read.
        self._first.clear()

    def _is_over(self) -> None:
        log = self._log
        log._called.pop(self, None)
        if not self._beside:
            log._recorded_around = max(log._recorded_around, self._records_around)

    @contextmanager
    def all_tries(self) -> Iterator[None]:
        """Around every try of the step, and recording how it ended."""
        self.begins()
        try:
            yield
        finally:
            self.ends()

    def _note_first(self, key: Any, value: Any, *, seen: bool = True) -> None:
        """Keep how ``value`` was before the step changes it. Without having
        ``seen`` it in the state, the step can only have it from elsewhere, and
        may have edited it already."""
        if key in self._first or not self._may_only_edit(key) or json_kind(value) is None:
            return
        called = self._log._called.get(self)
        known = called.get(key) if called is not None else None
        if known is not None and known.value is value:
            self._first[key] = known
        elif seen:
            self._first[key] = self._log._as_now(key, value)

    def _note_changed_first(self, before: dict[Any, Before]) -> None:
        """Its code starts. Note what the code around it changed since the call.

        Another worker makes that change after the call too, and then leaves the
        key alone. So if the step changes the same key, its record couldn't bring
        that back, and it counts as not alone. ``before`` has the lists and dicts
        that were handed out since the call."""
        self._started = True
        log, called_at = self._log, self._called_at
        if called_at is None:
            return
        around = self._enclosing()
        for key in {*log._set_seq, *log._held}:
            value = log._values.get(key, _MISSING)
            if key in log._held and json_kind(value) is not None:
                log._as_now(key, value)
            by = log._last_set_by(key)
            was = before.get(key)
            if (
                (log._set_seq.get(key, 0) > called_at and (by is None or by.step in around))
                or log._edit_seq.get(key, 0) > called_at
                or (was is not None and was.value is value and not was.unchanged())
            ):
                self._changed_first.add(key)

    def _may_only_edit(self, key: Any) -> bool:
        return not self._replaced_all and key not in self._replaced

    @contextmanager
    def running(self) -> Iterator[None]:
        """Around one try of the step."""
        token = _running_step.set(self)
        log = self._log
        # Not called by itself: then it is only called for as long as it runs.
        uncalled = self not in log._called
        self.begins()
        with log.lock:
            log._starts(self)
        self._outcomes.clear()
        self._records_around = 0
        self._open = True
        try:
            yield
        except Exception:
            self._end()
            raise
        except BaseException:
            # A cancelled try notes nothing, so what it changed is in no record.
            if self._latest:
                with log.lock:
                    log._not_recorded(self._changed_when())
            raise
        else:
            self._end()
        finally:
            self._open = False
            # Here, as a cancelled try is over too.
            self._let_go()
            _running_step.reset(token)
            # The runtime can still answer with what an earlier worker recorded.
            self._asked_at = log._seq
            if uncalled:
                with log.lock:
                    self._is_over()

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
            if isinstance(self._written, _Written):
                self._was_last()
        if isinstance(self._written, _NotRecorded):
            with self._log.lock:
                self._log._markers_here.add((self._path, self._written.at))
                # Only now: if its last try had failed, the next one makes the
                # changes of its own code again.
                self._log._changed_unrecorded(self._written.changed)
            self._log._warn_not_recorded(self._path[-1])
        if without_value:
            logger.warning(
                "A step changed ctx.state in a way that can't be recorded with it: its changes "
                "are over 64 KiB, or a value isn't JSON. If the worker is lost before the run "
                "next pauses, reading such a value raises StateLoadError."
            )
        return (*evidence, ActivationEvidence.inline(STEP_CHANGES, payload))

    def replay(self, evidence: Iterable[ActivationEvidence], ended_at: int = 0) -> None:
        """Make the changes the step recorded when it ended, instead of running it.

        ``ended_at`` is the journal offset of its outcome. Results come back at
        once here, so code can get the one of a later step, and change the state
        after it, before this step is even called. Without an offset any other
        result can be of a later step, and this one's of a later step than any.
        """
        if ended_at:
            self._ended_at = ended_at
        outcomes = (self._outer or self._log)._outcomes
        first_later = bisect_right(outcomes, ended_at, key=lambda outcome: outcome[0])
        if first_later < len(outcomes):
            self._asked_at = min(self._asked_at, outcomes[first_later][1])
        for item in evidence:
            if item.evidence_type == STEP_CHANGES:
                self._replay(_read_record(item.payload))

    def _replay(self, record: _Record) -> None:
        log = self._log
        with log.lock:
            log._seq += 1
            if record.not_recorded_at is not None:
                into = [step for step in self._enclosing() if step._open]
                log._reach_marker(self, record.not_recorded_at, into)
                return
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
        change.won = self._wins(known, change)
        replaced = False
        held = log._values.get(key)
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
            if self._wins(step._latest.of(key), change):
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
        keys = {*log._values, *log._set_seq, *log._lost}
        stays = {*here, *(key for key in keys if log._stays(key, change, self))}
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
            if self._wins(known, change):
                instead[key] = _Change(change.at, change.value, change.seq, self, recorded=True)
                if log._apply(key, instead[key]):
                    replaced[key] = instead[key]
                self._follow(known, instead[key])
        for step in into:
            self._take_every(step._latest, change, instead, stays)
            step._replaced_all = True
        if since > log._all_lost_until:
            # Written on this worker, so the state has what the step changed,
            # and which other keys there are is known. Only the keys that
            # something set since are lost.
            for key in [key for key in log._set_seq if key not in stays and key not in instead]:
                known_change = log._latest.of(key)
                if self._wins(known_change, change):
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
        later = {*log._latest.by_key, *stays}
        replaced.update(dict.fromkeys({*log._values, *log._set_seq} - later, change))
        if change.at <= log._saved.newest:
            for key in {*log._values, *log._set_seq} - later:
                log._apply(key, _Change(change.at, change.value, change.seq, self))
            return
        held = log._values.keys() - later
        for key in held:
            log._keep_own(key)
            log._put(key, _DELETED)
            log._left[key] = _before(_MISSING)
            log._last[key] = change.at
        log._lost &= later
        log._all_lost = change.value is _UNKNOWN
        log._not_lost = self._known_absent(later)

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
            if key not in stays and self._wins(known, change):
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
        by = known.step
        if known.follows is not None and known.follows[0] in enclosing:
            # Both are inside the step that ran again, in their old order.
            return change.at >= known.follows[1]
        step = by
        while step is not None:
            if step is self:
                # This step ran here, and the runtime then said what it had
                # recorded before.
                return True
            step = step._outer
        if by is not None and by._open and known.seq > self._asked_at:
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
            self._beside = self._beside or self._overtaken()
            self._written = None
            edited = self._edited_beside() if self._beside else []
            if (self._latest or edited) and (self._beside or self._after_gap):
                log._not_recorded()
                self._written = _NotRecorded(log._next_at(), self._changed_when(edited))
            elif self._latest:
                self._written = _Written(self, self._latest.by_key)
            if not (self._beside or self._after_gap):
                # Its record has what the steps in it left out.
                self._records_around = log._unrecorded
            for key, change in self._latest.by_key.items():
                log._here[(self._path, json_name(key), change.at)] = (key, change.seq, change.won)
                held = log._held.get(key)
                if held is not None and held.value is change.value and not held.unchanged():
                    # Its own edit, so that it isn't taken for one by other code.
                    log._held[key] = _before(change.value)
                    log._last.pop(key, None)
            if self._latest.every is not None:
                every = self._latest.every
                log._every_here[(self._path, every.at)] = every.seq
            # What another thread of it changes from here on isn't in the record.
            self._open = False

    def _was_last(self) -> None:
        """Note that the step was the last to change its keys, once its record
        says how. What a failed try changed is in no record."""
        log, every = self._log, self._latest.every
        if every is not None:
            log._last.update(
                (key, every.at) for key, seq in log._set_seq.items() if seq == every.seq
            )
        log._last.update((key, change.at) for key, change in self._latest.by_key.items())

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
            if key in log._held:
                # Seen, so that it isn't taken for a later edit by other code.
                log._held[key] = _before(value)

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
        for key, held_before in log._called[self].items():
            value = values.get(key, _MISSING)
            if held_before.value is not value or held_before.unchanged():
                continue
            own = self._latest.by_key.get(key)
            if own is None or own.value is not value:
                note(key, value)
            if self._may_only_edit(key):
                self._first.setdefault(key, held_before)

    def _overtaken(self) -> bool:
        """Whether code that runs again changed a key after the step did, or
        between its call and its start. It is then not clear that it does so
        again after the step, or before it: a skipped step takes no time."""
        log = self._log
        enclosing = self._enclosing()

        def after(key: Any, seq: int) -> bool:
            if log._set_seq.get(key, log._cleared) <= seq:
                return False
            by = log._last_set_by(key)
            return by is None or by.step in enclosing

        every = self._latest.every
        if self._changed_first and (
            every or not self._changed_first.isdisjoint(self._latest.by_key)
        ):
            return True
        return any(after(key, change.seq) for key, change in self._latest.by_key.items()) or (
            every is not None and any(after(key, every.seq) for key in [*log._set_seq, None])
        )

    def _edited_beside(self) -> list[Any]:
        """The lists and dicts edited while the step ran beside other code. The
        step can have done that without reading the state."""
        values = self._log._values
        return [
            key
            for key, before in self._log._called[self].items()
            if values.get(key, _MISSING) is before.value and not before.unchanged()
        ]

    def _changed_when(self, edited: Iterable[Any] = ()) -> dict[Any, int]:
        """When it last changed each key. Nothing tells when a value that was only
        ``edited`` was."""
        log = self._log
        every = self._latest.every
        when = dict.fromkeys(log._set_seq, every.seq) if every is not None else {}
        when.update(dict.fromkeys(edited, log._seq + 1))
        when.update((key, change.seq) for key, change in self._latest.by_key.items())
        return when

    def _note_whole(self) -> None:
        """Note what the step changed in the dict that it was handed."""
        if self._whole is None:
            return
        log = self._log
        steps = [self, *(step for step in self._enclosing() if step._open)]
        # Keys can come and go in it unseen.
        whole, values = self._whole, log._values
        for key in [*values, *(key for key in whole if key not in values)]:
            value = values.get(key, _DELETED)
            if value is not whole.get(key, _DELETED):
                log._touch(key, value)
                log._given(key, value)
                log._note(steps, key, value)


@dataclass(slots=True, repr=False)
class _Entry:
    """One key's change as JSON, in the form that is recorded."""

    at: int
    head: bytes
    body: bytes = _TOO_LARGE
    text: bytes | None = None
    #: The containers it kept with what they held before, if any, and whether its
    #: outermost one is among them.
    kept: bytes | None = None
    edit: bool = False
    was_unknown: bool = False

    def shorter(self) -> Iterator[bytes]:
        """Each says less than the one before it."""
        if self.text is not None:
            if self.kept is not None:
                # The value counts for more than where its parts were.
                yield b'"value":%b%b}' % (self.text, b',"edited":%b' % _LEAST if self.edit else b"")
                yield b'"too_large":true,%b}' % self.kept
            if self.edit:
                yield b'"too_large":true,"edited":%b}' % _LEAST
        yield _TOO_LARGE


class _NotRecorded:
    """Says that the step changed the state, but not how."""

    def __init__(self, at: int, changed: dict[Any, int]) -> None:
        self.at = at
        # When it last changed each key, which only this worker knows.
        self.changed = changed

    def fitted(self, room: int) -> tuple[bytes, list[int]]:
        return b'{"not_recorded":true,"at":%d}' % self.at, []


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
            entry.edit = kept.outermost
            entry.kept = b'"edited":%b' % _as_json(kept.entries())
            if kept.before is not None:
                entry.kept += b',"before":"%b"' % kept.before.encode()
            entry.body = b'"value":%b,%b}' % (entry.text, entry.kept)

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
