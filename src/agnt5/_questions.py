"""Which answer belongs to which question.

A question is named by the work it is inside and its number there. A resumed
run doesn't run the body of a finished step again, so a number shared with the
workflow's own questions would shift them, and one would take an answer given
to another.

The runtime and the gateway know a question by one number, ``pause_index``,
which is unique in the run. A pause carries the answers so far by that number,
and beside them which question each number is of. Earlier versions ignore those
entries.

Versions up to 0.20.1 numbered all of a run's questions together and saved an
answer by that number alone. Such an answer is only used when it is certain
whose it is. Otherwise the run stops: an approval given to the wrong question
can't be taken back.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import TYPE_CHECKING, Any
from weakref import WeakSet

if TYPE_CHECKING:
    from ._step_numbers import StepNumbers

_NAME = "__agnt5__/question@"
_ANSWER = "__agnt5__/answer@"

_UNKNOWN_QUESTION = (
    "this run holds an answer that an earlier version of the SDK saved without saying which "
    "question it was for, and this worker can't tell. Start this run again. On the earlier version "
    "it could go on, but a question could get the answer to another one."
)


class Work:
    """Work whose finished result a resumed run uses without running it."""

    def __init__(self, name: str = "", *, again: bool = False) -> None:
        self.name = name
        self._start(again)

    def restart(self) -> None:
        """Count from the start, as the body runs again after it failed."""
        self._start(True)

    def _start(self, again: bool) -> None:
        # Whether this is a try after one that failed in this attempt.
        self.again = again
        self.asked = 0
        # Set once this try asked something else than the tries before it.
        self._other = ""
        self._calls: Counter[str] = Counter()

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


def enter(name: str, *, again: bool = False) -> Token[Work | None]:
    """Name the questions asked from here on by this work, until ``leave``."""
    outer = _work.get()
    return _work.set(Work(name, again=again or (outer is not None and outer.again)))


def leave(token: Token[Work | None]) -> None:
    _work.reset(token)


@contextmanager
def inside(*name: str) -> Iterator[None]:
    """Run work that has no activation, known by its name in the work around it."""
    outer = _work.get()
    # Each part has its length before it, so different parts never join into
    # the same name.
    parts = (outer.name if outer is not None else "", *name)
    token = enter("".join(f"{len(part)}:{part}" for part in parts))
    try:
        yield
    finally:
        leave(token)


def current_work(own: Work) -> Work:
    """The work whose body is running, or the workflow's own."""
    return _work.get() or own


def restart_work() -> None:
    """The body that is running starts again, so its questions are the same ones."""
    work = _work.get()
    if work is not None:
        work.restart()


class Questions:
    """The questions of one attempt of a run."""

    def __init__(self, entity: Any, metadata: Mapping[str, str] | None, stops: StepNumbers) -> None:
        self._entity = entity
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
        # What was asked under each name, as a hash.
        self._asked: dict[str, str] = {}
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

    def next(self, question: str, input_type: str, options: Any = None) -> int:
        """The number of the question asked now."""
        self._stops.raise_if_stopped()
        self._load()
        name = self._name_here(_hash(json.dumps([question, input_type, options], default=str)))
        # The number an earlier version gave it, when nothing was skipped.
        reached = self._entity._pause_index
        self._entity._pause_index += 1
        number = self._numbers.get(name)
        unnamed = self._unnamed()
        if number is not None and (name in self._saved or reached not in unnamed):
            return number
        if unnamed:
            if unnamed & self._doubtful or not (reached in unnamed or max(unnamed) < reached):
                self._stops.stop_because(_UNKNOWN_QUESTION)
            if reached in unnamed:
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

        Work that is tried again after it failed can plan something else and
        ask about that. The answer to the try before isn't for it. Elsewhere
        a question is known by its place, as its text can hold a time.
        """
        work = self._here
        name, other = work.next_question(), work.name_if_other(asked)
        changed = work.again and self._asked.get(name, asked) != asked
        if other in self._numbers or changed:
            work.went_another_way(asked)
            name = other
        self._asked[name] = asked
        return name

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
                self._asked[name] = str(event.get("asked"))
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
                "asked": self._asked.get(name, ""),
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


def _number(key: str, prefix: str) -> int | None:
    number = key.removeprefix(prefix)
    return int(number) if number != key and number.isascii() and number.isdigit() else None


def _current_task() -> asyncio.Task[Any] | None:
    try:
        return asyncio.current_task()
    except RuntimeError:
        return None
