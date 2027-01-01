"""Keeping the lists and dicts that code holds when a value is brought back.

A step can edit a value of ``ctx.state`` in place while other code holds the
value, or a list or dict inside it. When the step is skipped, its result has to
go into those same objects: a copy would leave the other code with objects that
are no longer in the state, and what it changes in them would be lost.

So the worker that ran the step says which containers it kept and where they
were. It tells them apart by identity. Pairing them by position or by content
later would put an edit on the wrong item.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from operator import is_
from typing import Any

logger = logging.getLogger(__name__)

Path = tuple[Any, ...]
_NESTS = (dict, list, tuple)


def json_name(key: Any) -> Any:
    """``key`` as JSON writes a dict's key, or None if it can't."""
    if isinstance(key, str):
        return key
    try:
        return next(iter(json.loads(json.dumps({key: 0}))))
    except (TypeError, ValueError):
        return None


def kind(value: Any) -> type | None:
    """What ``value`` is in JSON, if it can be edited in place."""
    if isinstance(value, dict):
        return dict
    return list if isinstance(value, list) else None


def json_kind(value: Any) -> type | None:
    """The same, also for a tuple. JSON has it as a list, and what is in it can
    be edited in place."""
    return list if isinstance(value, tuple) else kind(value)


def _children(value: Any) -> Iterable[tuple[Any, Any]]:
    if isinstance(value, dict):
        return [(json_name(key), child) for key, child in value.items()]
    if isinstance(value, (list, tuple)):
        return enumerate(value)
    return ()


def _at(value: Any, path: Path) -> Any:
    """What is at ``path`` in ``value``, or None."""
    for step in path:
        if isinstance(value, dict):
            value = value[step] if step in value else dict(_children(value)).get(step)
        elif isinstance(value, (list, tuple)) and type(step) is int and 0 <= step < len(value):
            value = value[step]
        else:
            return None
    return value


@dataclass
class Kept:
    """Which containers of a value are the ones from before a change."""

    #: Where each is now, and where it was. None for a new one that took the
    #: place of another. One that isn't here was kept where it is, unless it is
    #: inside a new one.
    places: list[tuple[Path, Path | None]] = field(default_factory=list)
    #: Whether all that aren't in ``places`` are new.
    others_new: bool = False
    #: A digest of what the ones in ``places`` held when the step first saw them,
    #: see ``_digest``. None when it isn't known.
    before: str | None = None

    @classmethod
    def read(cls, entries: Any, before: Any = None) -> Kept:
        """From a record. Raises ValueError or TypeError when it isn't one."""
        kept = cls(before=before)
        for entry in entries:
            if entry is None:
                kept.others_new = True
                continue
            now, was = entry
            for path in (now, was):
                if path is None and path is was:
                    continue
                if not isinstance(path, list) or any(type(step) not in (str, int) for step in path):
                    raise ValueError("a path is not a list of keys and positions")
            kept.places.append((tuple(now), None if was is None else tuple(was)))
        return kept

    def entries(self) -> list[Any]:
        return [*self.places, *([None] if self.others_new else [])]

    @property
    def outermost(self) -> bool:
        """Whether the value itself is the one from before."""
        return any(not now and was is not None for now, was in self.places)


#: Only the value itself is known to be the one from before.
ONLY_THE_VALUE = Kept([((), ())], others_new=True)


class Before:
    """A value as it was at one time: its containers, and what was in them."""

    def __init__(self, value: Any) -> None:
        self.value = value
        # By identity: the first path, the container, and what was in it. None
        # when that isn't known, so it counts as changed. Holding the containers
        # keeps each identity from being used again.
        self._was: dict[int, tuple[Path, Any, Any]] = {}

    @classmethod
    def of(cls, value: Any) -> Before:
        before = cls(value)
        left: list[tuple[Path, Any]] = [((), value)]
        while left:
            path, found = left.pop()
            if id(found) in before._was:
                continue
            inside = dict(found) if isinstance(found, dict) else list(found)
            before._was[id(found)] = (path, found, inside)
            nested = [
                ((*path, step), child)
                for step, child in _children(found)
                if isinstance(child, _NESTS)
            ]
            left.extend(reversed(nested))
        return before

    @classmethod
    def changed_since(cls, value: Any, kept: Kept) -> Before:
        """For a value read only after the change that ``kept`` tells about."""
        before = cls(value)
        places = dict(kept.places)

        def walk(path: Path, now: Any, in_new: bool) -> None:
            was = places[path] if path in places else None if in_new or kept.others_new else path
            if was is not None:
                before._was.setdefault(id(now), (was, now, None))
            for step, child in _children(now):
                if isinstance(child, _NESTS):
                    walk((*path, step), child, was is None)

        walk((), value, True)
        return before

    def unchanged(self) -> bool:
        """Whether the value is as it was. Quick, as each container is compared
        only with its own copy: what they hold is mostly the same object."""
        try:
            return all(_as_it_was(found, inside) for _, found, inside in self._was.values())
        except RuntimeError:
            # Another thread edits it.
            return False
        except Exception as error:
            cant_compare(error)
            return True

    def put_back(self) -> None:
        """Make every container hold again what it did."""
        for _, found, inside in self._was.values():
            if inside is not None and not _has(found, inside):
                _put_back(found, inside)

    def _had_container(self, path: Path) -> bool:
        """Whether there was one at ``path``. True when that isn't known."""
        value = self.value
        for step in path:
            _, _, inside = self._was.get(id(value), (None, None, None))
            if inside is None:
                return True
            value = _at(inside, (step,))
            if not isinstance(value, _NESTS):
                return False
        return True

    def kept(self, value: Any, *, set_anew: bool = False) -> Kept:
        """Which containers of ``value`` were there before. ``set_anew`` says
        that ``value`` itself counts as new, whatever it is.

        Only those are listed that another worker can't find by leaving what it
        has where it is: the ones that changed, that are in another place, or
        that are in a new container. One in several places is listed at each.
        """
        changed: dict[int, bool] = {}

        def differs(now: Any) -> bool:
            if id(now) not in changed:
                changed[id(now)] = False
                changed[id(now)] = compare(now)
            return changed[id(now)]

        def compare(now: Any) -> bool:
            _, _, was = self._was.get(id(now), (None, None, None))
            if was is None or len(was) != len(now):
                return True
            pairs: Iterable[tuple[Any, Any]]
            if isinstance(now, dict):
                if any(key not in was for key in now):
                    return True
                pairs = [(was[key], now[key]) for key in now]
            else:
                pairs = zip(was, now)
            for a, b in pairs:
                if a is b:
                    if isinstance(b, _NESTS) and differs(b):
                        return True
                elif not _same_leaf(a, b):
                    return True
            return False

        kept = Kept()
        found: list[Any] = []

        def walk(path: Path, now: Any, in_new: bool) -> None:
            was = None if set_anew and not path else self._was.get(id(now))
            if was is None:
                if path and not in_new and self._had_container(path):
                    kept.places.append((path, None))
            elif kind(now) is not None or not path:
                # The value itself always, which says that it isn't a new one.
                if in_new or path != was[0] or not path or differs(now):
                    kept.places.append((path, was[0]))
                    if was[0]:
                        found.append(was[2])
                in_new = False
            for step, child in _children(now):
                if isinstance(child, _NESTS):
                    # A tuple isn't listed, so one in a new container is new.
                    walk((*path, step), child, was is None or in_new)

        walk((), value, False)
        kept.before = _digest(found)
        return kept


_warned: set[str] = set()


def cant_compare(error: Exception) -> None:
    """Say once that an edit of some value isn't noticed."""
    name = type(error).__name__
    if name not in _warned:
        _warned.add(name)
        logger.warning(
            "A value in ctx.state can't be compared with what it was: its own code raised %s. "
            "What a step changes in it in place isn't recorded with the step.",
            name,
        )


def _as_it_was(found: Any, inside: Any) -> bool:
    if inside is None or len(inside) != len(found):
        return False
    if isinstance(found, dict):
        if all(map(is_, inside, found)) and all(map(is_, inside.values(), found.values())):
            return True
        return all(
            key in inside and (inside[key] is child or _same_leaf(inside[key], child))
            for key, child in list(found.items())
        )
    return all(map(is_, inside, found)) or all(
        a is b or _same_leaf(a, b) for a, b in zip(inside, found)
    )


def _same_leaf(a: Any, b: Any) -> bool:
    if isinstance(a, _NESTS) or isinstance(b, _NESTS):
        return False
    if isinstance(a, bool) != isinstance(b, bool) or isinstance(a, float) != isinstance(b, float):
        return False
    try:
        return bool(a == b)
    except Exception:
        # Not JSON then, and an array for one can't say it with a single answer.
        return False


def same(held: Any, recorded: Any) -> bool:
    """Whether ``held`` reads as ``recorded`` once it is written as JSON."""
    if isinstance(recorded, dict):
        if not isinstance(held, dict) or len(held) != len(recorded):
            return False
        named = dict(_children(held))
        return named.keys() == recorded.keys() and all(
            same(named[key], child) for key, child in recorded.items()
        )
    if isinstance(recorded, list):
        return (
            isinstance(held, (list, tuple))
            and len(held) == len(recorded)
            and all(same(a, b) for a, b in zip(held, recorded))
        )
    return _same_leaf(held, recorded)


class NotAsFoundError(Exception):
    """What is held isn't what the step found, so the places that it recorded can
    be those of other containers."""


def updated(held: Any, recorded: Any, kept: Kept, *, as_found: bool = True) -> Any:
    """``recorded``, made of the containers in ``held`` that were kept.

    Returns ``held`` itself, changed in place, when that was. Where a container
    was kept but isn't in ``held``, there is a new one: an edit on the wrong
    item is worse than one that is lost.

    Without ``as_found`` it isn't known that ``held`` is what the step found: the
    run can have changed the value before it, and skip that code now. Then another
    container can be at the place of one that was kept, and an edit by code that
    holds it would go into the wrong item. So those in ``kept`` have to hold what
    the step found in them, and those that it left alone what ``recorded`` has.
    Otherwise this raises NotAsFoundError.

    Raises what a container raises that refuses the change. When this raises, no
    container has changed.
    """
    places = [was for _, was in kept.places if was]
    if places and not as_found:
        if kept.before is None or _digest([_at(held, was) for was in places]) != kept.before:
            raise NotAsFoundError
    # All looked up before any of them changes.
    targets: dict[Path, Any] = {}
    contents: dict[int, Any] = {}
    for now, was in kept.places:
        targets[now] = None
        if was is None:
            continue
        found, value = _at(held, was), _at(recorded, now)
        if kind(found) is None or kind(found) is not kind(value):
            continue
        # The same object can be in several places, but only with one content.
        if contents.setdefault(id(found), value) == value:
            targets[now] = found
    planned: dict[int, tuple[Any, Any]] = {}

    def built(path: Path, value: Any, beside: Any, in_new: bool) -> Any:
        """``beside`` is what ``held`` has at the same path."""
        if kind(value) is None:
            return value
        target = targets.get(path)
        in_tuple = False
        if not path and isinstance(beside, tuple):
            if same(beside, value):
                return beside
            in_tuple = kept.outermost and kind(value) is list
        elif path not in targets and not in_new and not kept.others_new:
            if isinstance(beside, tuple):
                if same(beside, value):
                    return beside
                in_tuple = True
            elif kind(beside) is kind(value) and id(beside) not in contents:
                if not as_found and not _left_alone(beside, value):
                    raise NotAsFoundError
                target = beside
        new = target is None
        there = dict(_children(beside))
        inside: Any
        if isinstance(value, dict):
            inside = {
                key: built((*path, key), child, there.get(key), new) for key, child in value.items()
            }
            if not new:
                # A key that isn't text is recorded as text, but stays here.
                keys = {json_name(key): key for key in target}
                inside = {keys.get(key, key): child for key, child in inside.items()}
        else:
            inside = [
                built((*path, index), child, there.get(index), new and not in_tuple)
                for index, child in enumerate(value)
            ]
        if in_tuple and len(inside) == len(beside):
            if all(a is b or _same_leaf(a, b) for a, b in zip(beside, inside)):
                # Only what is in it changed, so the tuple can stay.
                return beside
        if new:
            return inside
        planned[id(target)] = (target, inside)
        return target

    # When the value itself was kept, it is always listed.
    result = built((), recorded, held, True)
    done: list[tuple[Any, Any]] = []
    try:
        for target, inside in planned.values():
            # A class of its own can refuse any change, also one that does nothing.
            if type(target) not in (dict, list) and _has(target, inside):
                continue
            done.append((target, dict(target) if isinstance(target, dict) else list(target)))
            _fill(target, inside)
    except Exception:
        for target, inside in reversed(done):
            if not _has(target, inside):
                _put_back(target, inside)
        raise
    return result


def _left_alone(held: Any, recorded: Any) -> bool:
    """Whether both have the same content, apart from what is in the lists and
    dicts inside them, which are looked at on their own."""
    there, now = dict(_children(held)), dict(_children(recorded))
    return there.keys() == now.keys() and all(
        json_kind(there[key]) is json_kind(child)
        if json_kind(child) is not None
        else _same_leaf(there[key], child)
        for key, child in now.items()
    )


def _content(value: Any) -> dict[Any, Any] | None:
    """What a list or dict holds itself. Of a list or dict inside it only which of
    the two it is: what that holds is looked at on its own. None for anything else."""
    if json_kind(value) is None:
        return None
    return {
        name: [child] if inside is None else inside.__name__
        for name, child in _children(value)
        for inside in (json_kind(child),)
    }


def _digest(found: list[Any]) -> str | None:
    """Of what each of these containers holds. None for none of them, and when
    one isn't known or isn't JSON."""
    contents = [_content(each) for each in found]
    if not contents or None in contents:
        return None
    try:
        text = json.dumps(
            [[isinstance(each, dict), content] for each, content in zip(found, contents)],
            sort_keys=True,
            allow_nan=False,
        )
    except (TypeError, ValueError, RecursionError):
        return None
    return hashlib.blake2b(text.encode(), digest_size=8).hexdigest()


def _has(target: Any, inside: Any) -> bool:
    if isinstance(target, dict):
        if list(target) != list(inside):
            return False
        target, inside = target.values(), inside.values()
    elif len(target) != len(inside):
        return False
    return all(a is b or _same_leaf(a, b) for a, b in zip(target, inside))


def _fill(target: Any, inside: Any) -> None:
    if isinstance(target, dict):
        target.clear()
        target.update(inside)
    else:
        target[:] = inside


def _put_back(target: Any, inside: Any) -> None:
    try:
        _fill(target, inside)
    except Exception:
        # It refuses that too, so past what its class adds.
        if isinstance(target, dict):
            dict.clear(target)
            dict.update(target, inside)
        else:
            list.__setitem__(target, slice(None), inside)
