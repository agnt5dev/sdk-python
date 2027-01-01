"""Which answer belongs to which question.

A question is named by the work it is inside and its number there. A resumed
run doesn't run the body of a finished step again, so a number shared with the
workflow's own questions would shift them, and one would take an answer given
to another.

The runtime and the gateway know a question by one number, ``pause_index``,
which is unique in the run. A pause carries the answers so far by that number,
and beside them which question each number is of. Earlier versions ignore those
entries.

The place alone doesn't say which question it is. Branches can reach their
questions in another order in a resumed run, and a question that is skipped now
moves the next one into its place. So the pause also saves a hash of what was
asked, and an answer is used for that question, wherever it comes in the same
work. Any other question is asked, unless it can be the same one with the time of
day in its text or other options. ``_Places`` has the rule. What a step returned
can print differently once a pause saved it, so the pause also has the hash of
the text with such values as they print then. ``_Printed`` makes it.

A finished step without a key is found by its name and number, and branches can
come to those in another order too. So the pause also saves what came before a
step that asked. ``_Inside`` has the rule.

A step with retries can ask something else on a later try, and the answer to
the try before isn't for it. So a question inside such a step is named by what
it asks too, and has a rule of its own. A resumed run can't tell that it goes on
in a later try, so the pause also says which answers came before a try that
failed, read or not. Those are only for the same question again.

A later try can also count on where a resumed run starts from the first number,
and so gets another result. Without durable steps that happens to the steps
inside without a key, and with them to the agent, model and tool calls made with
the workflow's context, also when the earlier call failed. So the run stops
before a question is asked where that could hide its answer or use it for
something else.

Some cases aren't noticed:

- Two branches ask the same text with the same options, or the same text comes
  again after a question that is skipped now. They can get each other's answer.
- A question with the time of day in it is skipped now, and another one that
  differs in nothing but the time comes in its place.
- On Python 3.11, a branch that hasn't called the SDK yet when another one asks
  in such a step isn't seen, and can get that step's result later.
- Two branches come to steps of one name that ask, and differ only in work that
  isn't seen here, such as a request of their own or helpers they start together
  before they make a call themselves. One can get the other's result.
- Without durable steps, a step inside without a key plans what the step with
  retries then asks itself. Such a step needs a key. So does a tool or model
  call that plans or asks, as its cached result is found by a number too.
- One try asks two questions side by side, and they come in another order in
  the resumed run.
- The worker is lost after a try failed and before the run pauses. Nothing says
  that the try failed, and the next question in the same place can still get the
  old answer. The same goes once for a run that an earlier version paused after
  a failed try.

Versions up to 0.20.1 numbered all of a run's questions together and saved an
answer by that number alone. Such an answer is only used when it is certain
whose it is. Otherwise the run stops: an approval given to the wrong question
can't be taken back.
"""

from __future__ import annotations

import asyncio
import copy
import datetime
import functools
import hashlib
import inspect
import json
import os
import re
import sys
import uuid
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Container, Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar, cast
from weakref import WeakSet

from ._serialization import deserialize, serialize
from .context import _current_context
from .exceptions import ActivationError, ActivationErrorCode

if TYPE_CHECKING:
    from ._step_numbers import StepNumbers

_NAME = "__agnt5__/question@"
_PLACE = "__agnt5__/place@"
_ANSWER = "__agnt5__/answer@"

# A question asked where another one was asked before gets a number from here on.
# Version 0.20.1 counts the questions, so it never takes that answer for the next
# question's when a run goes back to it.
_ASKED_THERE_AGAIN = 1_000_000

# The time of day, in a word of its own or in a timestamp. An amount, an ID, a date
# or a time zone is part of what is asked.
_TIME = re.compile(
    r"(?<!\S)([(\[\"']*(?:\d{4}-\d\d-\d\dT)?)"
    r"(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d(?:\.\d+)?)?(?:[ \t]?[AaPp][Mm])?"
    r"((?:Z|[+-]\d\d:?\d\d)?[)\]\"'.,;:!?]*)(?!\S)",
    re.ASCII,
)

# How long the branches beside a question get to reach theirs, where nothing says
# which steps are running.
TURN_SECONDS = 0.2
# How long a question waits for them where that is known. One of the steps can be
# waiting for its answer.
SETTLE_SECONDS = 60.0

_UNKNOWN_QUESTION = (
    "this run holds an answer that an earlier version of the SDK saved without saying which "
    "question it was for, and this worker can't tell. Start this run again. On the earlier version "
    "it could go on, but a question could get the answer to another one."
)
_ASKED_AGAIN = (
    "a step with retries was tried again, and a step inside it was about to ask a question after an "
    "earlier try finished that step or got an answer in one. A resumed run could then use the "
    "earlier result, so nobody was asked. Give the inner step a key of its own, or run on a runtime "
    "with durable steps, and start this run again."
)
_CALLED_AGAIN = (
    "a step with retries was tried again, and was about to ask a question after an agent, model or "
    "tool call that an earlier try had made too. A resumed run could then use another result, so "
    "nobody was asked. Make that call with the step's own context instead of the workflow's, or in a "
    "step inside with a key, and start this run again."
)


_OF_ANOTHER_BRANCH = (
    "a step that asked a question has finished, and the call that gets its result now comes after "
    "other work than the call that ran it. Branches can reach steps of one name in another order "
    "when a run goes on, so this can be another branch's result, and it wasn't used. Give steps "
    "that ask in parallel branches a key of their own, or different names where steps have no key. "
    "Then start this run again."
)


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
        unkeyed: str = "",
    ) -> None:
        self.name = name
        self.outer = outer
        # The task its body runs in. Another one that asks in it is a branch.
        self.task = _current_task()
        # For the workflow's own code, the other tasks that made a call so far.
        self.branches: WeakSet[asyncio.Task[Any]] = WeakSet()
        # What its branch ran before it.
        self.before = _before_this_call()
        path = _path.get()
        self.so_far = path.so_far if path is not None else 0
        # Whether it is inside a step with retries, and whether it is one too.
        self.nested = outer is not None and outer.retried
        self.retried = bool(retried) or self.nested
        # Whether an earlier attempt of the run may have tried it.
        if resumed is None:
            resumed = outer.resumed if outer is not None and self.nested else True
        self.resumed = resumed
        # The steps with retries whose next try runs this work again, also when it
        # had finished, and the steps without a key on the way to it.
        self.again_in: tuple[Work, ...] = ()
        self.unkeyed: tuple[str, ...] = ()
        if outer is not None:
            self.again_in = outer.own_and_around if unkeyed else outer.again_in
            self.unkeyed = (*outer.unkeyed, unkeyed)
        self.own_and_around = (*((self,) if retried else ()), *self.again_in)
        # The steps without a key that finished inside, in this try and before it.
        self.finished: set[str] = set()
        self.finished_before: set[str] = set()
        self._start(bool(again) or (outer is not None and outer.again))

    def next_try(self) -> Work:
        """The same work, counted from the start, as its body runs again after
        it failed. What the failed try left running keeps its own count."""
        work = copy.copy(self)
        work.own_and_around = (work, *self.again_in)
        work.finished, work.finished_before = set(), self.finished | self.finished_before
        work._start(True)
        return work

    def _start(self, again: bool) -> None:
        # Whether this is a try after one that failed in this attempt.
        self.again = again
        self.asked = 0
        # The calls this try made.
        self.made: set[tuple[str, int]] = set()
        # Set once a call got a number that a resumed run won't give it.
        self.shifted = self.outer is not None and self.outer.shifted
        # Set once this try asked something else than the tries before it.
        self._other = ""
        self._calls: Counter[str] = Counter()

    def note_finished(self, unkeyed: str) -> None:
        for step in self.own_and_around if unkeyed else ():
            step.finished.add(unkeyed)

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


class _Branch:
    """A task of the workflow, and what the ones that it started ran first."""

    def __init__(self, outer: _Branch | None = None) -> None:
        self.task = _current_task()
        # It and the tasks that it was started from.
        self.line: set[asyncio.Task[Any] | None] = {self.task}
        if outer is not None:
            self.line |= outer.line
        self.started = 0
        # The same without the tasks that run together with the next one.
        self.earlier = 0
        self.running: set[asyncio.Task[Any]] = set()


class _Path(NamedTuple):
    """What a branch ran so far, as the sum of the hashes of its calls: some can
    finish in another order in a resumed run."""

    branch: _Branch
    so_far: int
    # What it was before the latest call.
    before: int


# None in the workflow's own code, where the order is certain, and until a branch
# makes its first call. A task starts with what the one that started it ran.
_path: ContextVar[_Path | None] = ContextVar("agnt5_question_path", default=None)


def _came_to(own: Work, call: str) -> None:
    """Note a call for the steps that come after it in the same branch."""
    task, path = _current_task(), _path.get()
    if task is None or task is own.task:
        return
    own.branches.add(task)
    this = int(_hash(call)[:32], 16)
    if path is None:
        path = _Path(_Branch(), 0, 0)
    elif path.branch.task is not task:
        # The first call of a task that this branch started.
        outer = path.branch
        if not outer.running:
            outer.earlier = outer.started
        outer.started = (outer.started + this) % (1 << 128)
        outer.running.add(task)
        # Called after the tasks that were started together made their calls.
        task.add_done_callback(outer.running.discard)
        path = _Path(_Branch(outer), path.so_far + outer.earlier, 0)
    before = (path.so_far + path.branch.started) % (1 << 128)
    _path.set(_Path(path.branch, (path.so_far + this) % (1 << 128), before))


_Call = TypeVar("_Call", bound=Callable[..., Any])


def noted_by_its_caller(call: _Call) -> _Call:
    """Say which branch makes this call when it makes it: what it returns can be
    awaited in a task of its own. A branch that starts its first steps together
    has made no call itself by then."""

    @functools.wraps(call)
    def start(context: Any, *args: Any, **kwargs: Any) -> Any:
        if _path.get() is None and _current_task() is not context._questions.task:
            _path.set(_Path(_Branch(), 0, 0))
        return call(context, *args, **kwargs)

    # It still says that it is a coroutine function, so that mocks of it can be awaited.
    if sys.version_info >= (3, 12):
        return cast(_Call, inspect.markcoroutinefunction(start))
    start._is_coroutine = asyncio.coroutines._is_coroutine  # type: ignore[attr-defined]
    return cast(_Call, start)


def _before_this_call() -> str:
    """How deep this branch is, and what it ran."""
    path = _path.get()
    return "" if path is None else f"{len(path.branch.line)}:{path.before:032x}"


_SDK = os.path.dirname(__file__) + os.sep


def _runs_beside(own: Work) -> bool:
    """Whether a branch is open that this task wasn't started from."""
    path = _path.get()
    line = {_current_task()} if path is None else path.branch.line
    if any(not task.done() for task in own.branches - line):
        return True
    # One that hasn't called the SDK yet may still come to a step of this name.
    return any(_is_silent_branch(task, own) for task in _all_tasks() - line - {own.task})


def _is_silent_branch(task: asyncio.Task[Any], own: Work) -> bool:
    # Python 3.11 can't tell which run a task belongs to.
    variables = getattr(task, "get_context", dict)()
    questions = _questions_of(variables.get(_current_context))
    if questions is None or questions.task is not own.task:
        return False
    # The SDK's own, such as the one that keeps a step alive, ask nothing.
    code = getattr(task.get_coro(), "cr_code", None)
    return code is None or not code.co_filename.startswith(_SDK)


def _all_tasks() -> set[asyncio.Task[Any]]:
    try:
        return asyncio.all_tasks()
    except RuntimeError:
        return set()


def set_apart() -> Callable[[], None]:
    """Leave the calls made from here on out of what the branch ran, until the
    returned function is called. A resumed run may not make them again."""
    path = _path.get()
    if path is not None:
        _path.set(_Path(_Branch(path.branch), path.so_far, 0))

    def go_on() -> None:
        _path.set(path)

    return go_on


def came_to_call(context: Any, name: str) -> None:
    """Note a call of a model, tool or agent made with this context."""
    questions = _questions_of(context)
    if questions is not None:
        questions.came_to(name)


def _questions_of(context: Any) -> Any:
    """Those of the run that this context, or one around it, belongs to."""
    while context is not None:
        questions = getattr(context, "_questions", None)
        if questions is not None:
            return questions
        context = getattr(context, "parent_context", None)
    return None


def enter(name: str, **how: Any) -> tuple[Token[Work | None], Callable[[], None]]:
    """Name the questions asked from here on by this work, until ``leave``."""
    return _work.set(Work(name, _work.get(), **how)), set_apart()


def leave(token: tuple[Token[Work | None], Callable[[], None]]) -> None:
    work, go_on = token
    _work.reset(work)
    go_on()


def name_inside(*name: str) -> str:
    """The name of work that has no activation, in the work that is running."""
    outer = _work.get()
    # Each part has its length before it, so different parts never join into
    # the same name.
    parts = (outer.name if outer is not None else "", *name)
    return "".join(f"{len(part)}:{part}" for part in parts)


@contextmanager
def inside(*name: str, **how: Any) -> Iterator[None]:
    """Run work that has no activation, known by its name in the work around it."""
    outer = _work.get()
    token = enter(name_inside(*name), **how)
    try:
        yield
    finally:
        leave(token)
    if outer is not None:
        outer.note_finished(how.get("unkeyed", ""))


def current_work(own: Work) -> Work:
    """The work whose body is running, or the workflow's own."""
    return _work.get() or own


def _around(work: Work | None) -> Iterator[Work]:
    while work is not None:
        yield work
        work = work.outer


def note_call(namespace: str, number: int) -> None:
    """Note a call that a context numbered. The workflow's context counts on from
    one try of a step to the next, and starts from zero in a resumed run."""
    work = _work.get()
    if work is not None:
        if any((namespace, before) not in work.made for before in range(number)):
            work.shifted = True
        work.made.add((namespace, number))


def restart_work() -> None:
    """The body that is running starts again, so its questions and the steps
    inside it are the same ones."""
    work = _work.get()
    if work is not None:
        _work.set(work.next_try())
        path = _path.get()
        if path is not None:
            _path.set(_Path(_Branch(path.branch), work.so_far, 0))


# Set while a built-in tool asks for a model, to what the tool and agent are and a
# hash of what the agent was given. The model reads the answer, and no code does.
_asker: ContextVar[tuple[str, str]] = ContextVar("agnt5_asker", default=("", ""))


@contextmanager
def asking(asker: str, agent_call: str) -> Iterator[None]:
    token = _asker.set((asker, agent_call))
    try:
        yield
    finally:
        _asker.reset(token)


# What the texts of two calls are compared by, where the text that is shown can
# differ though the calls are the same.
_compared: ContextVar[str | None] = ContextVar("agnt5_compared_question", default=None)


@contextmanager
def compared_by(text: str) -> Iterator[None]:
    token = _compared.set(text)
    try:
        yield
    finally:
        _compared.reset(token)


@dataclass
class _Asked:
    """What was asked, and where. The texts and the options are hashed."""

    place: str
    # None when an earlier version didn't save it.
    question: str | None = None
    # The same for options in any order.
    unordered: str | None = None
    # The text alone, the one that the same code prints after the pause, and each
    # of the options.
    words: str | None = None
    printed: str | None = None
    options: list[str] = field(default_factory=list)
    # The same for two texts that differ only in the time of day, unless the
    # answer is an approval: a yes is only for the very text it was given to.
    timeless: str | None = None
    # Whether the same question came again and used the answer. That answer is
    # for no other question then, whatever comes in its place.
    matched: bool = False
    # Whether a branch asked it. Then the order of the questions isn't certain,
    # and for a step without a key neither is which one it is.
    in_branch: bool = False
    # For a question of a built-in tool: which tool and agent, a hash of what the
    # agent was given, or "" if that can't be compared, and the text.
    asker: str = ""
    agent_call: str = ""
    text: str = ""
    # What ``printed`` has in place of values that the pause leaves something of
    # out, each as a hash with one of the step that returned it.
    sources: list[list[str]] = field(default_factory=list)

    @classmethod
    def now(cls, own: Work, question: str, input_type: str, options: Any) -> _Asked:
        work = current_work(own)
        tasks = [_current_task(), *(around.task for around in _around(work))]
        asker, agent_call = _asker.get()
        text = _compared.get() or str(question)
        approval = input_type == "approval"
        timeless = text if approval else _TIME.sub("\\1\0time\\2", text)
        return cls(
            work.next_question(),
            _question_hash(question, input_type, options),
            **_loosely(text, input_type, options),
            timeless=_unordered_hash(timeless, input_type, options),
            in_branch=any(task is not own.task for task in tasks),
            asker=asker,
            agent_call=agent_call,
            text=question if asker else "",
        )

    @classmethod
    def load(cls, name: str, question: Any, saved: Mapping[str, Any]) -> _Asked:
        return cls(
            name.partition("~")[0],
            question,
            saved.get("unordered"),
            saved.get("words"),
            saved.get("printed"),
            saved.get("options") or [],
            saved.get("timeless", saved.get("unordered")),
            bool(saved.get("matched")),
            bool(saved.get("in_branch")),
            str(saved.get("asker") or ""),
            str(saved.get("agent_call") or ""),
            str(saved.get("text") or ""),
            saved.get("sources") or [],
        )

    def saved(self) -> dict[str, Any]:
        """Only what ``load`` can't tell without it: a pause has all questions."""
        saved = {
            "unordered": self.unordered,
            "words": self.words,
            "printed": self.printed,
            "sources": self.sources,
            "options": self.options,
            "matched": self.matched,
            "in_branch": self.in_branch,
        }
        if self.timeless != self.unordered:
            saved["timeless"] = self.timeless
        if self.asker:
            saved |= {"asker": self.asker, "agent_call": self.agent_call, "text": self.text}
        return {name: value for name, value in saved.items() if value}

    def same(self, other: _Asked) -> bool:
        return self.question == other.question or (
            self.unordered is not None and self.unordered == other.unordered
        )

    def same_words(self, now: _Asked, printed: _Printed) -> bool:
        if now.words == self.words:
            return True
        return now.words == self.printed and all(
            printed.only_source(form) == source for form, source in self.sources
        )


# A pause saves all there is to these, but for what is in them.
_SAVED_WHOLE = (dict, list, tuple, set, datetime.datetime, datetime.date, datetime.time, uuid.UUID)


class _Printed:
    """How a text reads once a pause saved what the steps returned: a model comes
    back as a dict, a tuple as a list and a timestamp as a text.

    A model loses its class and the fields it leaves out, so another one can read
    the same then. An answer for it counts while the step that returned it is the
    only one with a value that reads so. ``saved`` is None where a pause keeps
    only the text of such values. There, such a question is asked once more.
    """

    def __init__(
        self, results: Callable[[], Mapping[str, Any]], saved: Callable[[Any], Any] | None
    ) -> None:
        self._results = results
        self._saved = saved
        self._seen = -1
        # What each such value prints now and then, and which of them lose something.
        self._forms: dict[str, str] = {}
        self._lossy: set[str] = set()
        # The steps of the values that read so then, by the hash of how they read.
        self._steps: dict[str, list[str]] | None = None

    def later(self, asked: _Asked, question: str, input_type: str) -> None:
        """Add the hash of the text that the same code asks after the pause."""
        if self._saved is None:
            return
        self._look_again()
        if not self._forms:
            for result in self._results().values():
                # A value that can't be printed or saved doesn't make a run fail here.
                with suppress(Exception):
                    self._note(result)
        text = _compared.get() or str(question)
        found = sorted((form for form in self._forms if form and form in text), key=len, reverse=True)
        if not found:
            return
        # A number or a word is never replaced in the middle of a longer one.
        form = "|".join(map(re.escape, found))
        whole = rf"(?:(?<!\w)|(?!\w))(?:{form})(?:(?<!\w)|(?!\w))"
        replaced: set[str] = set()

        def then(match: re.Match[str]) -> str:
            replaced.add(match[0])
            return self._forms[match[0]]

        text = re.sub(whole, then, text)
        sources = []
        for reads in sorted({self._forms[form] for form in replaced & self._lossy}):
            source = self.only_source(_short_hash(reads))
            if source is None:
                return
            sources.append([_short_hash(reads), source])
        asked.printed, asked.sources = _words_hash(text, input_type), sources

    def only_source(self, reads: str) -> str | None:
        """The step that returned the one value that reads so after a pause."""
        self._look_again()
        if self._steps is None:
            self._steps = defaultdict(list)
            for key, result in self._results().items():
                if not key.startswith("__agnt5__/"):
                    with suppress(Exception):
                        self._note_steps(_short_hash(key), as_json(result))
        steps = self._steps.get(reads, [])
        return steps[0] if len(steps) == 1 else None

    def _look_again(self) -> None:
        results = self._results()
        if self._seen != len(results):
            self._seen = len(results)
            self._forms, self._lossy, self._steps = {}, set(), None

    def _note_steps(self, key: str, value: Any) -> None:
        assert self._steps is not None
        for form in {str(value), repr(value)}:
            self._steps[_short_hash(form)].append(key)
        if isinstance(value, (dict, list)):
            for one in value.values() if isinstance(value, dict) else value:
                self._note_steps(key, one)

    def _note(self, value: Any) -> tuple[bool, bool]:
        """Note this value and those in it. Returns whether it prints differently
        after the pause, and whether it has lost something then."""
        if value is None or type(value) in (str, int, float, bool):
            return False, False
        inside: Iterable[Any] = ()
        if isinstance(value, dict):
            inside = (*value, *value.values())
        elif isinstance(value, (list, tuple, set)):
            inside = value
        noted = [self._note(one) for one in inside]
        changes = any(one_changes for one_changes, _ in noted)
        lossy = type(value) not in _SAVED_WHOLE or any(one_lossy for _, one_lossy in noted)
        if not changes and type(value) in (dict, list):
            if type(value) is list or all(type(key) is str for key in value):
                return False, False
        then = self._saved(value)  # type: ignore[misc]
        for show in (str, repr, format):
            form = show(value)
            # Two values that print the same now can differ then. Neither is replaced.
            if self._forms.setdefault(form, show(then)) != show(then):
                self._forms[form] = form
            if lossy:
                self._lossy.add(form)
        return True, lossy


class _UnclearAnswerError(Exception):
    """No answer given in this place is certain to be for the question."""


class _Places:
    """Which question of the run so far is asked now, outside steps with retries.

    Only the questions of the same work count: a finished step doesn't ask again,
    so its answers are never used in a resumed run, and aren't for anyone else.
    """

    def __init__(self, printed: _Printed) -> None:
        self._printed = printed
        self.known: dict[int, _Asked] = {}
        # The questions of each place, and of each text in the same work.
        self._at: defaultdict[str, list[int]] = defaultdict(list)
        self._with: defaultdict[tuple[str, str | None], list[int]] = defaultdict(list)
        # The place that took each question in this attempt.
        self._taken: dict[int, str] = {}
        self._reworded: set[int] = set()

    def add(self, number: int, asked: _Asked) -> None:
        if number not in self.known:
            self._at[asked.place].append(number)
        self.known[number] = asked
        for text in (asked.question, asked.unordered):
            self._with[_work_of(asked), text].append(number)

    def find(self, now: _Asked, answered: Container[int]) -> int | None:
        """The same question, the one asked in this place first."""
        here = self._free(now, self._at[now.place])
        work = _work_of(now)
        same = [
            number
            for number in self._free(now, self._with[work, now.question])
            + self._free(now, self._with[work, now.unordered])
            if self.known[number].same(now)
        ]
        same += [number for number in here if self.known[number].question is None]
        if same:
            return min(same, key=lambda n: (self.known[n].place != now.place, n not in answered, n))
        printed = [
            number
            for number in here
            if self.known[number].same_words(now, self._printed) and self.known[number].options == now.options
        ]
        return max(printed, key=lambda n: (n in answered, n), default=None)

    def left(self, now: _Asked, answered: Container[int]) -> list[int]:
        """The answers given in this place whose questions didn't come again."""
        return sorted(
            number
            for number in self._free(now, self._at[now.place])
            if number in answered and not self.known[number].matched
        )

    def find_changed(
        self, now: _Asked, answered: Mapping[int, Any], offered: Any = None
    ) -> int | None:
        """The question that is asked now in another way, or None to ask it.

        Asking is always safe, but a text that changes each time the run goes on
        would be asked for ever. One with the time of day in it is asked once
        more, and the answer to that is used. An answer that chose an option
        counts while the same option is offered. In branches neither can be told
        from another question. With anything else that changes, the answer would
        be for another amount or order, so the run stops.
        """
        left = self.left(now, answered)
        in_order = not any(asked.in_branch for asked in (now, *(self.known[n] for n in left)))
        if now.asker:
            number = self._find_reworded(now, left, answered, in_order)
            if number is not None:
                self._reworded.add(number)
                return number
        if in_order:
            for number in reversed(left):
                known = self.known[number]
                if known.same_words(now, self._printed) and _offers(offered, answered[number], known.options):
                    return number
        if len(left) < 2:
            return None
        if in_order and self.known[left[-1]].timeless == now.timeless:
            return left[-1]
        raise _UnclearAnswerError(_unclear(now.place, left))

    def _find_reworded(
        self, now: _Asked, left: list[int], answered: Container[int], in_order: bool
    ) -> int | None:
        """The question that a model words anew now. The model is told what was
        asked, so it is enough that the same tool asked it for the same agent.

        The model can have used the same words before, in a pass that ended at a
        later question. Then it has to be the same call of the agent too. So it
        has to in branches, where no other answer may fit either.
        """
        same_call = sorted(
            number
            for number in self._free(now, self._at[now.place])
            if number in answered
            and self.known[number].asker == now.asker
            and self.known[number].agent_call == now.agent_call != ""
        )
        if not in_order:
            return same_call[0] if len(same_call) == 1 else None
        used = [
            number
            for number in same_call
            if self.known[number].matched and not self.known[number].in_branch
        ]
        same = [*used, *(number for number in left if self.known[number].asker == now.asker)]
        return same[-1] if same else None

    def use(self, number: int, now: _Asked, answered: bool) -> bool:
        """Take the question for this place. Returns whether what the pause saves
        about it changed."""
        known = self.known.get(number)
        self._taken[number] = now.place
        if known is None or known.question is None:
            self.add(number, now)
            return True
        same = known.same(now) or known.same_words(now, self._printed)
        if not same or not answered or (known.matched and known.unordered == now.unordered):
            return False
        known.matched = True
        if known.unordered != now.unordered:
            # It is found by what is asked now from here on.
            known.unordered, known.options = now.unordered, now.options
            self.add(number, known)
        return True

    def text_before(self, number: int) -> str | None:
        """What was asked, when the question has other words now."""
        return self.known[number].text if number in self._reworded else None

    def new_number(self, now: _Asked, taken: Iterable[int]) -> int:
        again = bool(self._at[now.place])
        first = _ASKED_THERE_AGAIN if again else 0
        numbers = (number for number in taken if (number >= _ASKED_THERE_AGAIN) is again)
        return max(numbers, default=first - 1) + 1

    def _free(self, now: _Asked, numbers: list[int]) -> list[int]:
        return [n for n in numbers if self._taken.get(n, now.place) == now.place]


def _work_of(asked: _Asked) -> str:
    return asked.place.rpartition(":")[0]


class _Inside:
    """The work each question was asked in, from the inside out, and what each
    of that came after in its branch.

    Without a key, a finished step is found by its name and number. Branches can
    come to it in another order in a resumed run, and one would get the result
    of another: an approval for something else. Where nothing ran beside it, a
    step before it can be missing because a resumed run skips it now.
    """

    def __init__(self) -> None:
        self._before: dict[int, dict[str, str]] = {}
        # The questions whose answer that work read. Others can be left there by
        # another branch, in a pass that didn't finish it.
        self._read: set[int] = set()
        # The questions that were asked beside another branch.
        self._beside: set[int] = set()
        self._numbers: defaultdict[str, set[int]] = defaultdict(set)

    def load(self, number: int, saved: Mapping[str, Any]) -> None:
        # An earlier version didn't save it.
        if "before" in saved:
            before = dict(zip(saved["within"], saved["before"]))
            self._add(number, before, "read" in saved, "beside" in saved)

    def asked(self, number: int, own: Work, answered: bool) -> bool:
        """Note a question, and return whether what the pause saves about it changed."""
        before = self.saved(number)
        works = {_hash(work.name): work.before for work in _around(current_work(own))}
        self._add(number, works, answered, _runs_beside(own))
        return self.saved(number) != before

    def _add(self, number: int, before: dict[str, str], read: bool, beside: bool) -> None:
        self._before[number] = before
        if read:
            self._read.add(number)
        if beside:
            self._beside.add(number)
        for name in before:
            self._numbers[name].add(number)

    def saved(self, number: int) -> dict[str, Any]:
        before = self._before.get(number)
        if before is None:
            return {}
        return {
            "before": [*before.values()],
            **({"read": True} if number in self._read else {}),
            **({"beside": True} if number in self._beside else {}),
        }

    def of_another_branch(self, work: str) -> bool:
        """Whether the finished work that is found now came after other calls."""
        name = _hash(work)
        asked = self._numbers.get(name, set())
        now = _before_this_call()
        for number in asked & self._read or asked:
            before = self._before[number][name]
            if before != now and (
                number in self._beside or before.partition(":")[0] != now.partition(":")[0]
            ):
                return True
        return False


def _unclear(place: str, left: list[int]) -> str:
    work, _, number = place.rpartition(":")
    return (
        f"question {int(number) + 1} of {'a step or a tool call' if work else 'the workflow'} isn't "
        f"one that this run asked there before, in pauses {' and '.join(map(str, left))}. This "
        "worker can't tell which question those answers are for, so it used none and asked nobody. "
        "Give every question a text that doesn't change when the run goes on, and options that don't: "
        "build them in a step, which returns the same then, also with an amount, an ID, a date or a "
        "time in them. Give steps "
        "that ask in parallel branches a key of their own, or different names where steps have no "
        "key. Then start this run again."
    )


class Questions:
    """The questions of one attempt of a run."""

    def __init__(
        self,
        entity: Any,
        metadata: Mapping[str, str] | None,
        stops: StepNumbers,
        *,
        durable: bool = False,
        saved: Callable[[Any], Any] | None,
    ) -> None:
        self._entity = entity
        self._printed = _Printed(lambda: entity._completed_steps, saved)
        self._durable = durable
        self._metadata = metadata or {}
        self._stops = stops
        self._own = Work()
        # The task that runs the workflow, and the others that used this so far.
        self._task = _current_task()
        self._branches: WeakSet[asyncio.Task[Any]] = WeakSet()
        self._loaded = False
        # The number each question has, by its name, and the other way round.
        self._numbers: dict[str, int] = {}
        self._names: dict[int, str] = {}
        # The answers the run has, and those without a name.
        self._answered: dict[int, Any] = {}
        self._unnamed: set[int] = set()
        self._saved: set[str] = set()
        # What was asked under each name, as a hash, and after it what else got
        # that answer in this attempt.
        self._asked: dict[str, list[str]] = {}
        # The steps with retries that each question was asked in a step without a
        # key of, or None when an earlier version saved it and didn't say.
        self._asked_in: dict[int, list[str] | None] = {}
        self._places = _Places(self._printed)
        self._inside = _Inside()
        # The questions this attempt reached.
        self._used: set[int] = set()
        # The work each question was asked in, from the inside out, and the
        # questions whose answer came before a try of such work failed.
        self._within: dict[int, list[str]] = {}
        self._failed: set[int] = set()
        # Where the last pause saved each step and each answer. A resume saves
        # its answer last.
        self._steps: dict[str, int] = {}
        self._answers: dict[int, int] = {}
        # Numbers no question can have any more.
        self._unused: set[int] = set()
        # Answers without a name that work this attempt didn't run may have used.
        self._doubtful: set[int] = set()

    @property
    def task(self) -> asyncio.Task[Any] | None:
        """The one that runs the workflow's own code."""
        return self._own.task

    @property
    def _here(self) -> Work:
        return current_work(self._own)

    @property
    def position(self) -> int:
        """How many questions were asked before this point, in the same work."""
        return self._here.asked

    def called(self, kind: str) -> str:
        return self._here.called(kind)

    def came_to(self, call: str, key: str | None = None) -> None:
        """Note a call that other calls come after, by its name and number or its key."""
        _came_to(self._own, _call_name(self._here, call, key))

    def pass_over(self) -> None:
        """Count a question that isn't asked, so the next ones keep their places."""
        self._here.next_question()
        self._entity._pause_index += 1

    async def next(
        self, question: str, input_type: str, options: Any, settle: Callable[[], Awaitable[None]]
    ) -> int:
        """The number of the question asked now.

        ``settle`` waits until what runs beside it can't go on."""
        self._stops.raise_if_stopped()
        self._load()
        now = new = None
        if self._here.retried:
            name = self._name_here(_question_hash(question, input_type, options))
        else:
            now = _Asked.now(self._own, question, input_type, options)
            name, new = await self._name_in_place(now, options, settle)
        if self._numbers.get(name) not in self._answered:
            self._stop_if_asked_again()
        number = self._number_of(name, question, input_type, new)
        answered = number in self._answered
        if now is not None and not answered:
            self._printed.later(now, question, input_type)
        changed = now is not None and self._places.use(number, now, answered)
        if self._inside.asked(number, self._own, answered) or changed:
            self._save(number, name)
        self._used.add(number)
        self._within[number] = self._work_around()
        self._asked_in[number] = self._steps_around()
        # By its answer: the text can be another one now.
        _came_to(self._own, f"question {number}")
        return number

    def failed(self) -> None:
        """Note that the try that is running failed. The answers given in this work
        so far were for that try or one before it, whether it read them or not. The
        next pause says so: a resumed run can't tell that it goes on in a later try."""
        self._load()
        for name, number in self._numbers.items():
            if _hash(self._here.name) in self._within[number] and number in self._answered:
                self._failed.add(number)
                self._save(number, name)

    def _work_around(self) -> list[str]:
        return [_hash(work.name) for work in _around(self._here)]

    def _steps_around(self) -> list[str]:
        return [_hash(step.name) for step in self._here.again_in]

    def _stop_if_asked_again(self) -> None:
        """Stop the run before a later try asks in a step that a resumed run
        could skip, or answer from the try before."""
        work = self._here
        if work.shifted:
            self._stops.stop_because(_CALLED_AGAIN)
        if self._durable or not work.again:
            return
        asked_in = {name for number in self._answered for name in self._asked_in.get(number) or ()}
        for step in work.again_in:
            finished = step.finished_before.intersection(work.unkeyed)
            if step.again and (finished or _hash(step.name) in asked_in):
                self._stops.stop_because(_ASKED_AGAIN)

    async def _name_in_place(
        self, now: _Asked, options: Any, settle: Callable[[], Awaitable[None]]
    ) -> tuple[str, int | None]:
        """The name of the question asked now, and its number if it is a new one."""
        name, new = now.place, None
        self._check_latest(now)
        if self._entity._pause_index not in self._unnamed or name in self._saved:
            number = self._places.find(now, self._answered)
            if number is None:
                if len(self._places.left(now, self._answered)) > 1:
                    # They can be for questions that branches are about to ask.
                    await settle()
                    self._stops.raise_if_stopped()
                try:
                    number = self._places.find_changed(now, self._answered, options)
                except _UnclearAnswerError as unclear:
                    self._stops.stop_because(str(unclear))
            if number is not None:
                name = self._names[number]
            else:
                new = self._places.new_number(now, self._taken())
                if name in self._numbers:
                    name = f"{name}~{new}"
        self._asked.setdefault(name, [str(now.question)])
        return name, new

    def _check_latest(self, now: _Asked) -> None:
        """Correct what version 0.21.0 asked in the pause this run goes on from.

        It kept the hash of the first text it saw in a place, also when it then
        asked another one there. The pause has the text it asked.
        """
        latest = self._latest
        if latest is None or latest not in self._places.known or "question" not in self._metadata:
            return
        known = self._places.known[latest]
        if known.words is not None or _work_of(known) != _work_of(now):
            return
        text, input_type = self._metadata["question"], self._metadata.get("input_type", "text")
        # A question without options leaves those of an earlier pause there.
        saved = json.loads(self._metadata.get("options") or "null")
        asked = {_question_hash(text, input_type, given): given for given in (None, [], saved)}
        if known.question not in asked:
            known.question = [*asked][0 if input_type == "text" else -1]
        loosely = _loosely(text, input_type, asked[known.question])
        self._places.add(latest, replace(known, **loosely))
        name = self._names[latest]
        self._asked[name] = [known.question]
        self._save(latest, name)

    def _taken(self) -> set[int]:
        return set(self._answered) | set(self._numbers.values()) | self._unused

    def text_before(self, number: int) -> str | None:
        """What was asked, when a model asks for the same answer in other words."""
        return self._places.text_before(number)

    def _number_of(self, name: str, question: str, input_type: str, new: int | None = None) -> int:
        # The number an earlier version gave it, when nothing was skipped.
        reached = self._entity._pause_index
        self._entity._pause_index += 1
        number = self._numbers.get(name)
        unnamed = self._unnamed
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
            self._unnamed = set()
        if new is None:
            taken = (number for number in self._taken() if number < _ASKED_THERE_AGAIN)
            new = max(taken, default=-1) + 1
        return self._name(name, new)

    def _name_here(self, asked: str) -> str:
        """The name of the question asked now in a step with retries.

        A later try can plan something else and ask about that. The answer to
        the try before isn't for it.
        """
        work = self._here
        name = place = work.next_question()
        # What the tries asked in this place, the latest one last.
        here = [
            known
            for known in sorted(self._numbers, key=self._numbers.__getitem__)
            if known in (place, work.name_if_other(self._asked[known][0]))
        ]
        same = [known for known in here if asked in self._asked[known]]
        if same:
            name = same[-1]
        elif here and (work.again or self._numbers[here[-1]] in self._failed):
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
        answered = self._answered
        latest = max(answered, default=0)
        if latest in self._used or (number is not None and number >= latest):
            return
        names = {known: name for name, known in self._numbers.items()}
        name, noted = names.get(latest), self._asked_in.get(latest) is not None
        if name is not None and (self._durable or noted or ":" not in name):
            return
        finished, came = self._steps.get(step), self._answers.get(latest)
        if finished is not None and came is not None and finished > came:
            return
        # A step that asked nothing hides no answer. What was asked outside steps,
        # or by the step around it, wasn't asked in it.
        around = f"{_hash(work.name)}:"
        if number is not None or any(
            ":" in names.get(earlier, ":") and not names.get(earlier, "").startswith(around)
            for earlier in answered.keys() - {latest}
        ):
            self._stops.stop_because(_UNKNOWN_QUESTION)

    def skipped(
        self,
        step: str | None = None,
        *,
        attempt: int | None = None,
        unkeyed: str = "",
        work: str = "",
    ) -> None:
        """Note work whose body this attempt doesn't run.

        Args:
            step: The key a pause saved it under, if it did.
            attempt: The attempt it finished as, for work that begins on record.
                A question releases such work, so it then runs again as another.
            unkeyed: What it is called, if it has no key.
            work: The name of its questions' work, if only its number says which
                call it is.
        """
        self._here.note_finished(unkeyed)
        self._load()
        if work and self._inside.of_another_branch(work):
            self._stops.stop_because(_OF_ANOTHER_BRANCH)
        self._in_branches()
        if attempt == 1:
            return
        self._stop_if_a_later_try_asked(step=step or "")
        for number in self._unnamed:
            if self._may_have_used(step, number):
                self._doubtful.add(number)

    def ended(self, name: str) -> None:
        """Note the end of a durable body that ran in this attempt.

        It hadn't finished when the run paused, so the last question was asked
        inside it. An answer it didn't use now was for an earlier try of it.
        """
        if any(known.startswith(f"{_hash(name)}:") for known in self._numbers):
            self._doubtful |= self._unnamed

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
        self._answered = _answers(self._entity._completed_steps, self._answer_prefix)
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
                self._names.setdefault(number, name)
                self._saved.add(name)
                self._asked[name] = [str(event.get("asked"))]
                self._places.add(number, _Asked.load(name, event.get("asked"), event))
                self._inside.load(number, event)
                self._asked_in[number] = event.get("asked_in")
                # Without the list, the name says which work asked it.
                self._within[number] = event.get("within") or [name.partition(":")[0]]
                if event.get("failed"):
                    self._failed.add(number)
            else:
                self._unused.add(number)
        self._unnamed = self._answered.keys() - self._names.keys() - self._unused

    @property
    def _answer_prefix(self) -> str:
        return f"user_response:{self._entity.run_id}:"

    def _name(self, name: str, number: int) -> int:
        self._numbers[name] = number
        self._names.setdefault(number, name)
        self._unnamed.discard(number)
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
                "asked_in": self._asked_in.get(number, self._steps_around()),
                "within": self._within.get(number, self._work_around()),
                "failed": number in self._failed,
                **self._inside.saved(number),
                **(self._places.known[number].saved() if number in self._places.known else {}),
            }
        )


class CheckpointedQuestions:
    """The questions of a serverless run, whose names and answers are kept in
    its checkpoint. A dispatch brings the latest answer only."""

    def __init__(self, checkpoints: dict[str, Any], answers: Mapping[int, Any]) -> None:
        self._checkpoints = checkpoints
        self._printed = _Printed(lambda: checkpoints, as_json)
        self._own = Work()
        self._reached = 0
        self._task = _current_task()
        self._places = _Places(self._printed)
        self._inside = _Inside()
        for key, name in checkpoints.items():
            number = _number(key, _NAME)
            if number is not None:
                saved = checkpoints.get(f"{_PLACE}{number}") or {}
                self._places.add(number, _Asked.load(str(name), saved.get("asked"), saved))
                self._inside.load(number, saved)
        # An answer to a question that an earlier version asked.
        self._unnamed: dict[int, Any] = {}
        for number, answer in answers.items():
            if number in self._places.known:
                checkpoints[f"{_ANSWER}{number}"] = answer
            else:
                self._unnamed[number] = answer
        self._answered = _answers(checkpoints, _ANSWER)

    @property
    def task(self) -> asyncio.Task[Any] | None:
        """The one that runs the workflow's own code."""
        return self._own.task

    def came_to(self, call: str, key: str | None = None) -> None:
        """Note a call that other calls come after, by its name and number or its key."""
        _came_to(self._own, _call_name(current_work(self._own), call, key))

    def skipped(self, work: str) -> None:
        """Note a finished step that is found by its name and number."""
        if self._inside.of_another_branch(work):
            raise ActivationError(ActivationErrorCode.NON_DETERMINISTIC_REPLAY, _OF_ANOTHER_BRANCH)

    async def next(
        self, question: str, input_type: str, options: Any = None
    ) -> tuple[int, bool, Any]:
        """The number of the question asked now, whether it has an answer, and
        the answer."""
        now = _Asked.now(self._own, question, input_type, options)
        reached = self._reached
        self._reached += 1
        places = self._places
        number = places.find(now, self._answered)
        if number is None:
            # An earlier version found an answer by how many questions came
            # before, and asked again when none was there. Branches can come in
            # another order, so they ask again too.
            if (
                reached in self._unnamed
                and _current_task() is self._task
                and all(known.place != now.place for known in places.known.values())
            ):
                number = reached
                answer = self._unnamed.pop(reached)
                self._checkpoints[f"{_ANSWER}{number}"] = self._answered[number] = answer
            else:
                number = await self._changed_or_new(now, options)
        answered = number in self._answered
        if not answered:
            self._printed.later(now, question, input_type)
        changed = places.use(number, now, answered)
        work = current_work(self._own)
        if self._inside.asked(number, self._own, answered) or changed:
            known = places.known[number]
            self._checkpoints.setdefault(
                f"{_NAME}{number}",
                now.place if number < _ASKED_THERE_AGAIN else f"{now.place}~{number}",
            )
            self._checkpoints[f"{_PLACE}{number}"] = {
                "asked": known.question,
                "within": [_hash(around.name) for around in _around(work)],
                **self._inside.saved(number),
                **known.saved(),
            }
        _came_to(self._own, f"question {number}")
        return number, answered, self._answered.get(number)

    async def _changed_or_new(self, now: _Asked, options: Any) -> int:
        places = self._places
        if len(places.left(now, self._answered)) > 1:
            await asyncio.sleep(TURN_SECONDS)
        try:
            number = places.find_changed(now, self._answered, options)
        except _UnclearAnswerError as unclear:
            raise ActivationError(
                ActivationErrorCode.NON_DETERMINISTIC_REPLAY, str(unclear)
            ) from None
        if number is not None:
            return number
        return places.new_number(now, {*places.known, *self._unnamed})


def as_json(value: Any) -> Any:
    """What a value is after a pause."""
    return deserialize(serialize(value))


def _answers(values: Mapping[str, Any], prefix: str) -> dict[int, Any]:
    numbers = ((_number(key, prefix), key) for key in values)
    return {number: values[key] for number, key in numbers if number is not None}


def _call_name(work: Work, call: str, key: str | None) -> str:
    # Counted also when the call has a key, and in the workflow's own code.
    number = work.called(f"came to {call}")
    return number if key is None else f"{call} with key {key}"


def _question_hash(question: str, input_type: str, options: Any) -> str:
    return _hash(json.dumps([question, input_type, options], default=str))


def _loosely(text: str, input_type: str, options: Any) -> dict[str, Any]:
    """Hashes that are equal for two ways to ask the same."""
    return {
        "unordered": _unordered_hash(text, input_type, options),
        "words": _words_hash(text, input_type),
        "options": sorted(_short_hash(option) for option in _texts_of(options)),
    }


def _unordered_hash(text: str, input_type: str, options: Any) -> str:
    return _short_hash(json.dumps([text, input_type, sorted(_texts_of(options))]))


def _words_hash(text: str, input_type: str) -> str:
    return _short_hash(json.dumps([text, input_type]))


def _texts_of(options: Any) -> list[str]:
    if options is None:
        return []
    options = options if isinstance(options, (list, tuple)) else [options]
    return [_option_text(option) for option in options]


def _option_text(option: Any) -> str:
    try:
        return json.dumps(option, default=str, sort_keys=True)
    except TypeError:
        # Keys of several types have no order.
        return json.dumps(option, default=str)


def _offers(options: Any, answer: Any, offered_before: list[str]) -> bool:
    """Whether every option that the answer chose is offered now as it was then."""
    chosen = [answer]
    if isinstance(answer, str) and answer.startswith("["):
        try:
            chosen = json.loads(answer)
        except ValueError:
            pass
    now = {
        str(option["id"]): _short_hash(_option_text(option))
        for option in (options if isinstance(options, (list, tuple)) else ())
        if isinstance(option, dict) and "id" in option
    }
    return bool(chosen) and all(now.get(str(one)) in offered_before for one in chosen)


def _hash(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def _short_hash(text: str) -> str:
    return _hash(text)[:24]


def _number(key: str, prefix: str) -> int | None:
    number = key.removeprefix(prefix)
    return int(number) if number != key and number.isascii() and number.isdigit() else None


def _current_task() -> asyncio.Task[Any] | None:
    try:
        return asyncio.current_task()
    except RuntimeError:
        return None
