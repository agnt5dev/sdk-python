"""Which answer belongs to which question.

A question is named by the work it is inside and its number there. A resumed
run doesn't run the body of a finished step again, so a number shared with the
workflow's own questions would shift them, and one would take an answer given
to another.

The runtime and the gateway know a question by one number, ``pause_index``,
which is unique in the run. A pause carries the answers so far by that number,
and beside them which question each number is of. Earlier versions ignore those
entries.

A step with retries can ask something else on a later try, and the answer to
the try before isn't for it. So inside such a step a question is known by what
it asks too, and the pause saves a hash of that. The steps inside are numbered
from the start on each try, as in a resumed run, so what finished isn't done
again and nobody is asked twice.

Versions up to 0.20.1 numbered all of a run's questions together and saved an
answer by that number alone. Such an answer is only used when it is certain
whose it is. Otherwise the run stops: an approval given to the wrong question
can't be taken back.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import hashlib
import json
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
from functools import partial
from inspect import Signature
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import CellType, FunctionType, MethodType, ModuleType
from typing import TYPE_CHECKING, Any, TypeVar
from weakref import WeakSet

from pydantic import BaseModel

if TYPE_CHECKING:
    from ._step_numbers import StepNumbers

T = TypeVar("T")

_NAME = "__agnt5__/question@"
_ANSWER = "__agnt5__/answer@"

_UNKNOWN_QUESTION = (
    "this run holds an answer that an earlier version of the SDK saved without saying which "
    "question it was for, and this worker can't tell. Start this run again. On the earlier version "
    "it could go on, but a question could get the answer to another one."
)
_OTHER_INPUT = (
    "a step with retries was tried again and called a step inside it with another input, or one "
    "that can't be compared, and a question was asked there. This worker can't tell which answer counts now. Give each such inner step a key of its own and start this run again."
)


class _Tries:
    """What the tries of a step with retries have in common, with those of the
    steps inside it."""

    def __init__(self) -> None:
        # The numbers of the calls of each step, by the work they are made in,
        # and then those of the calls with one input.
        self.calls: dict[tuple[str, str], list[Any]] = {}
        self.same_input: dict[tuple[str, str, str], list[Any]] = {}
        self.inputs = _Inputs()


class Work:
    """Work whose finished result a resumed run uses without running it."""

    def __init__(
        self,
        name: str = "",
        outer: Work | None = None,
        *,
        again: bool | None = False,
        retried: bool | None = False,
        resumed: bool | None = None,
        other_input: bool | None = False,
    ) -> None:
        self.name = name
        # Whether it is inside a step with retries, and whether it is one too.
        self.nested = outer is not None and outer.retried
        self.retried = bool(retried) or self.nested
        # Whether an earlier attempt of the run may have tried it.
        if resumed is None:
            resumed = outer.resumed if outer is not None and self.nested else True
        self.resumed = resumed
        # A later try gave it another input, and a resumed run could take the
        # result of the earlier one.
        self.other_input = bool(other_input) or (outer is not None and outer.other_input)
        self.tries = outer.tries if outer is not None and self.nested else _Tries()
        self._start(bool(again) or (outer is not None and outer.again))

    def next_try(self) -> Work:
        """The same work, counted from the start, as its body runs again after
        it failed. What the failed try left running keeps its own count."""
        work = copy.copy(self)
        work._start(True)
        return work

    def _start(self, again: bool) -> None:
        # Whether this is a try after one that failed in this attempt.
        self.again = again
        self.asked = 0
        # Set once this try asked something else than the tries before it.
        self._other = ""
        self._calls: Counter[str] = Counter()
        # How many calls of a step this try made, in all and with one input.
        self._reached: Counter[tuple[str, ...]] = Counter()

    def numbered(self, step: str, given: tuple[Any, ...], new: Callable[[], T]) -> tuple[T, bool]:
        """The number of a step called now, and whether a resumed run would
        give this call another one.

        A later try finds its steps by their order, as a resumed run does. A
        call with another input is another step.
        """
        if not self.retried:
            return new(), False
        call = (self.name, step)
        same = (*call, _hash(self.tries.inputs.shown(*given)))
        numbers = self.tries.calls.setdefault(call, [])
        known = self.tries.same_input.setdefault(same, [])
        position, at = self._reached[call], self._reached[same]
        self._reached.update((call, same))
        if at == len(known):
            while (number := new()) in numbers:
                pass
            known.append(number)
            numbers.append(number)
        return known[at], known[at] != numbers[min(position, len(numbers) - 1)]

    def called(self, kind: str) -> str:
        """The name of a call made from here, by its kind and its number."""
        number = self._calls[kind]
        self._calls[kind] += 1
        return f"{kind}#{number}"

    def next_question(self) -> str:
        self.asked += 1
        return self._name_with(self._other)

    def name_if_other(self, question: str) -> str:
        """The name of the latest question if it is another than the one that
        an earlier try asked in its place."""
        return self._name_with(_hash(self._other + question))

    def went_another_way(self, question: str) -> None:
        self._other = _hash(self._other + question)

    def _name_with(self, other: str) -> str:
        number = str(self.asked - 1) + (f"~{other}" if other else "")
        # The whole hash: a caller can choose the names of steps, and must not
        # be able to make two that are the same here.
        return f"{_hash(self.name)}:{number}" if self.name else number


_work: ContextVar[Work | None] = ContextVar("agnt5_question_work", default=None)


def enter(name: str, **how: Any) -> Token[Work | None]:
    """Name the questions asked from here on by this work, until ``leave``."""
    return _work.set(Work(name, _work.get(), **how))


def leave(token: Token[Work | None]) -> None:
    _work.reset(token)


@contextmanager
def inside(*name: str, **how: Any) -> Iterator[None]:
    """Run work that has no activation, known by its name in the work around it."""
    outer = _work.get()
    # Each part has its length before it, so different parts never join into
    # the same name.
    parts = (outer.name if outer is not None else "", *name)
    token = enter("".join(f"{len(part)}:{part}" for part in parts), **how)
    try:
        yield
    finally:
        leave(token)


def current_work(own: Work) -> Work:
    """The work whose body is running, or the workflow's own."""
    return _work.get() or own


def restart_work() -> None:
    """The body that is running starts again, so its questions and the steps
    inside it are the same ones."""
    work = _work.get()
    if work is not None:
        _work.set(work.next_try())


class Questions:
    """The questions of one attempt of a run."""

    def __init__(
        self,
        entity: Any,
        metadata: Mapping[str, str] | None,
        stops: StepNumbers,
        *,
        durable: bool = False,
    ) -> None:
        self._entity = entity
        self._durable = durable
        self._metadata = metadata or {}
        self._stops = stops
        self._own = Work()
        # The task that runs the workflow, and the others that used this so far.
        self._task = _current_task()
        self._branches: WeakSet[asyncio.Task[Any]] = WeakSet()
        self._loaded = False
        # The number each question has, by its name.
        self._numbers: dict[str, int] = {}
        self._saved: set[str] = set()
        # What was asked under each name, as a hash, and after it what else got
        # that answer in this attempt.
        self._asked: dict[str, list[str]] = {}
        # Whether a resumed run finds each question where it was asked, or None
        # when an earlier version saved it and didn't say.
        self._found_again: dict[int, bool | None] = {}
        # The questions this attempt reached.
        self._used: set[int] = set()
        # Where the last pause saved each step and each answer. A resume saves
        # its answer last.
        self._steps: dict[str, int] = {}
        self._answers: dict[int, int] = {}
        # Numbers no question can have any more.
        self._unused: set[int] = set()
        # Answers without a name that work this attempt didn't run may have used.
        self._doubtful: set[int] = set()

    @property
    def _here(self) -> Work:
        return current_work(self._own)

    @property
    def position(self) -> int:
        """How many questions were asked before this point, in the same work."""
        return self._here.asked

    def called(self, kind: str) -> str:
        return self._here.called(kind)

    def numbered(self, step: str, given: tuple[Any, ...], new: Callable[[], T]) -> tuple[T, bool]:
        return self._here.numbered(step, given, new)

    def next(self, question: str, input_type: str, options: Any = None) -> int:
        """The number of the question asked now."""
        self._stops.raise_if_stopped()
        self._load()
        name = self._name_here(_hash(json.dumps([question, input_type, options], default=str)))
        number = self._number_of(name, question, input_type)
        self._used.add(number)
        return number

    def _number_of(self, name: str, question: str, input_type: str) -> int:
        # The number an earlier version gave it, when nothing was skipped.
        reached = self._entity._pause_index
        self._entity._pause_index += 1
        number = self._numbers.get(name)
        unnamed = self._unnamed()
        if number is not None and (name in self._saved or reached not in unnamed):
            if self._here.nested:
                self._stop_if_a_later_try_asked(number)
            return number
        if unnamed:
            if unnamed & self._doubtful or not (reached in unnamed or max(unnamed) < reached):
                self._stops.stop_because(_UNKNOWN_QUESTION)
            if reached in unnamed:
                self._stop_if_a_later_try_asked(reached)
                self._check_order(reached, question, input_type)
                return self._name(name, reached)
            # Left by a try that failed. They were for questions already asked.
            for left in unnamed:
                self._unused.add(left)
                self._save(left, "")
        used = self._answered() | set(self._numbers.values()) | self._unused
        return self._name(name, max(used, default=-1) + 1)

    def _name_here(self, asked: str) -> str:
        """The name of the question asked now.

        A step with retries that is tried again can plan something else and
        ask about that. The answer to the try before isn't for it. Elsewhere
        a question is known by its place, as its text can hold a time.
        """
        work = self._here
        name = place = work.next_question()
        if work.retried:
            # What the tries asked in this place, the latest one last.
            here = [
                known
                for known in sorted(self._numbers, key=self._numbers.__getitem__)
                if known in (place, work.name_if_other(self._asked[known][0]))
            ]
            same = [known for known in here if asked in self._asked[known]]
            if same:
                name = same[-1]
            elif here and work.again:
                name = work.name_if_other(asked)
            elif here:
                # A resumed run goes on where it paused, at the latest question.
                name = here[-1]
        texts = self._asked.setdefault(name, [])
        if asked not in texts:
            texts.append(asked)
        if name != place:
            work.went_another_way(texts[0])
        return name

    def _stop_if_a_later_try_asked(self, number: int | None = None, step: str = "") -> None:
        """Stop the run when it is about to use an answer, or the result of a
        step, and a later answer can be for the same place in a later try.

        Earlier versions counted on from one try to the next: 0.20.1 did with
        questions and steps, and later ones with the steps inside where the
        runtime has no durable steps. A resumed run starts from the top and
        would act on the first answer.
        """
        work = self._here
        if not (work.retried and work.resumed):
            return
        answered = self._answered()
        latest = max(answered, default=0)
        if latest in self._used or (number is not None and number >= latest):
            return
        names = {known: name for name, known in self._numbers.items()}
        name, found_again = names.get(latest), self._found_again.get(latest)
        if name is not None and (self._durable or found_again or ":" not in name):
            return
        finished, came = self._steps.get(step), self._answers.get(latest)
        if finished is not None and came is not None and finished > came:
            return
        if found_again is False:
            self._stops.stop_because(_OTHER_INPUT)
        # A step that asked nothing hides no answer. What was asked outside steps,
        # or by the step around it, wasn't asked in it.
        around = f"{_hash(work.name)}:"
        if number is not None or any(
            ":" in names.get(earlier, ":") and not names.get(earlier, "").startswith(around)
            for earlier in answered - {latest}
        ):
            self._stops.stop_because(_UNKNOWN_QUESTION)

    def skipped(self, step: str | None = None, *, attempt: int | None = None) -> None:
        """Note work whose body this attempt doesn't run.

        Args:
            step: The key a pause saved it under, if it did.
            attempt: The attempt it finished as, for work that begins on record.
                A question releases such work, so it then runs again as another.
        """
        self._load()
        self._in_branches()
        if attempt == 1:
            return
        self._stop_if_a_later_try_asked(step=step or "")
        for number in self._unnamed():
            if self._may_have_used(step, number):
                self._doubtful.add(number)

    def ended(self, name: str) -> None:
        """Note the end of a durable body that ran in this attempt.

        It hadn't finished when the run paused, so the last question was asked
        inside it. An answer it didn't use now was for an earlier try of it.
        """
        if any(known.startswith(f"{_hash(name)}:") for known in self._numbers):
            self._doubtful |= self._unnamed()

    def _may_have_used(self, step: str | None, number: int) -> bool:
        finished, answered = self._steps.get(step or ""), self._answers.get(number)
        if finished is not None and answered is not None and finished < answered:
            return False
        # Without a redelivery, what is finished now had finished before the
        # pause that this answer ended.
        return number != self._latest or self._metadata.get("lease_attempt") != "0"

    def _check_order(self, number: int, question: str, input_type: str) -> None:
        """Branches of a workflow can reach their questions in another order now.

        The pause has the text of the latest question only, so that is the one
        answer a branch can be sure of. Outside branches the order is certain
        and the text isn't compared, because it may change between attempts.
        """
        if not self._in_branches():
            return
        latest = (self._metadata.get("question"), self._metadata.get("input_type"))
        if number != self._latest or (question, input_type) != latest:
            self._stops.stop_because(_UNKNOWN_QUESTION)

    def _in_branches(self) -> bool:
        """Whether code of the workflow may be running side by side."""
        task = _current_task()
        if task is not None and task is not self._task:
            self._branches.add(task)
        return any(not branch.done() for branch in self._branches)

    @property
    def _latest(self) -> int | None:
        if "user_response" not in self._metadata:
            return None
        return self._entity._resumed_pause_index

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        for position, event in enumerate(self._entity._step_events):
            key = str(event.get("step_name", ""))
            answer = _number(key, self._answer_prefix)
            number = _number(key, _NAME)
            if answer is not None:
                self._answers[answer] = position
            elif number is None:
                self._steps[key] = position
            elif event.get("result"):
                name = str(event["result"])
                self._numbers[name] = number
                self._saved.add(name)
                self._asked[name] = [str(event.get("asked"))]
                self._found_again[number] = event.get("found_again")
            else:
                self._unused.add(number)

    @property
    def _answer_prefix(self) -> str:
        return f"user_response:{self._entity.run_id}:"

    def _answered(self) -> set[int]:
        numbers = (_number(key, self._answer_prefix) for key in self._entity._completed_steps)
        return {number for number in numbers if number is not None}

    def _unnamed(self) -> set[int]:
        return self._answered() - set(self._numbers.values()) - self._unused

    def _name(self, name: str, number: int) -> int:
        self._numbers[name] = number
        self._save(number, name)
        return number

    def _save(self, number: int, name: str) -> None:
        self._entity._save_step_event(
            {
                "step_name": f"{_NAME}{number}",
                "handler_name": "question",
                "input": None,
                "result": name,
                "asked": self._asked[name][0] if name else "",
                "found_again": not self._here.other_input,
            }
        )


class CheckpointedQuestions:
    """The questions of a serverless run, whose names and answers are kept in
    its checkpoint. A dispatch brings the latest answer only."""

    def __init__(self, checkpoints: dict[str, Any], answers: Mapping[int, Any]) -> None:
        self._checkpoints = checkpoints
        self._own = Work()
        self._reached = 0
        self._task = _current_task()
        self._numbers = {
            str(name): number
            for key, name in checkpoints.items()
            if (number := _number(key, _NAME)) is not None
        }
        # An answer to a question that an earlier version asked.
        self._unnamed: dict[int, Any] = {}
        for number, answer in answers.items():
            if number in self._numbers.values():
                checkpoints[f"{_ANSWER}{number}"] = answer
            else:
                self._unnamed[number] = answer

    def next(self) -> tuple[int, bool, Any]:
        """The number of the question asked now, whether it has an answer, and
        the answer."""
        name = current_work(self._own).next_question()
        reached = self._reached
        self._reached += 1
        number = self._numbers.get(name)
        if number is None:
            # An earlier version found an answer by how many questions came
            # before, and asked again when none was there. Branches can come in
            # another order, so they ask again too.
            if reached in self._unnamed and _current_task() is self._task:
                number = reached
                self._checkpoints[f"{_ANSWER}{number}"] = self._unnamed.pop(reached)
            else:
                number = max({*self._numbers.values(), *self._unnamed}, default=-1) + 1
            self._numbers[name] = number
            self._checkpoints[f"{_NAME}{number}"] = name
        answer = f"{_ANSWER}{number}"
        return number, answer in self._checkpoints, self._checkpoints.get(answer)


def _hash(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


# Values that their text says everything about.
_PLAIN = (type(None), bool, int, float, str, bytes, bytearray)
_PLAIN += (date, datetime, time, timedelta, Decimal, uuid.UUID)
_PLAIN += (type(Path()), PurePosixPath, PureWindowsPath)


class _Inputs:
    """Tells whether two calls of a step in one attempt have the same input."""

    def __init__(self) -> None:
        # Kept, so that no other object can get the same id.
        self._objects: dict[int, Any] = {}
        self._open: set[int] = set()

    def shown(self, work: Any, *given: Any) -> str:
        """What a step runs, and its arguments, as text that is the same only
        for the same input.

        An answer mustn't count for another input, so one with something in it
        that can't be compared is never the same as another.
        """
        try:
            return json.dumps(self._parts([work, given]))
        except Exception:
            return uuid.uuid4().hex

    def _parts(self, value: Any) -> list[Any]:
        from .context import Context

        kind = type(value)
        named = f"{kind.__module__}.{kind.__qualname__}"

        def all_of(*parts: Any) -> list[Any]:
            return [named, *(self._parts(part) for part in parts)]

        # Only these types themselves: a subclass can hold more than its text says.
        if kind in _PLAIN:
            return [named, repr(value)]
        if isinstance(value, Enum):
            return all_of(value.__dict__)
        if kind in (list, tuple):
            return all_of(*value)
        if kind in (set, frozenset):
            return sorted(all_of(*value), key=json.dumps)
        if kind is dict:
            return sorted(all_of(*value.items()), key=json.dumps)
        if isinstance(value, Context):
            # Another one for each try, and not what the step is about.
            return [named]
        if isinstance(value, FunctionType):
            return self._function(value)
        if isinstance(value, MethodType):
            return all_of(value.__func__, value.__self__)
        if isinstance(value, partial):
            return all_of(value.func, value.args, value.keywords, value.__dict__)
        if isinstance(value, BaseModel):
            return all_of(value.__dict__, value.__pydantic_extra__, value.__pydantic_private__)
        if isinstance(value, (*_PLAIN, list, tuple, set, frozenset, dict)):
            raise TypeError(f"{named} can hold more than its items")
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            fields = {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
            return all_of({**getattr(value, "__dict__", {}), **fields})
        frame = getattr(value, "cr_frame", None) or getattr(value, "ag_frame", None)
        if frame is not None:
            return [*self._itself(frame.f_code), *all_of(dict(frame.f_locals))]
        if isinstance(value, (type, ModuleType, Signature)):
            # A signature can't change. An ``@function`` holds its own.
            return self._itself(value)
        raise TypeError(f"{named} can't be compared")

    def _function(self, function: Any) -> list[Any]:
        if id(function) in self._open:
            # It holds itself.
            return ["open"]
        self._open.add(id(function))
        try:
            cells = [_content(cell) for cell in function.__closure__ or ()]
            held = [cells, function.__defaults__, function.__kwdefaults__, function.__dict__]
            return [*self._itself(function.__code__), self._parts(held)]
        finally:
            self._open.discard(id(function))

    def _itself(self, value: Any) -> list[Any]:
        self._objects[id(value)] = value
        return ["object", id(value)]


def _content(cell: CellType) -> Any:
    try:
        return cell.cell_contents
    except ValueError:
        # Nothing was assigned to the variable yet.
        return None


def _number(key: str, prefix: str) -> int | None:
    number = key.removeprefix(prefix)
    return int(number) if number != key and number.isascii() and number.isdigit() else None


def _current_task() -> asyncio.Task[Any] | None:
    try:
        return asyncio.current_task()
    except RuntimeError:
        return None
