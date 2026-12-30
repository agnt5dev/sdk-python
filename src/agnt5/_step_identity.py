"""Which saved result belongs to which call, where steps are saved by name.

Durable activations have keys of their own. This is for the places without
them: serverless workflows, and workers of a runtime that offers no durable
activations.
"""

from __future__ import annotations

import logging
import math
import re
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, Literal
from urllib.error import URLError
from urllib.parse import unquote_plus

from .exceptions import (
    ActivationError,
    ActivationErrorCode,
    CredentialBrokerError,
    ToolPolicyError,
    _ModelInputError,
    _RecordedError,
)

logger = logging.getLogger(__name__)

# Starts every key of ours, so a step of any other name can't be taken for one.
_OURS = "__agnt5__/"
_CALL_NOTE = f"{_OURS}step@"
_LATER_STEP = f"{_OURS}step#"
_FAILED_STEP = f"{_OURS}fail#"
_OLD_ANSWER_NOTED = f"{_OURS}step!"
# A read of the time inside a step, or a question asked there.
READ_IN_STEP = f"{_OURS}read@"


# These join the parts of a key. Names are escaped there, so two different calls
# never have the same key.
_ESCAPES = str.maketrans({"%": "%25", "/": "%2F", "#": "%23", ":": "%3A"})

# The step whose body is running, and the ones around it.
_inside: ContextVar[str] = ContextVar("agnt5_inside_step", default="")


# The most of an error's text that is saved, in bytes.
_MAX_MESSAGE = 4096
_MAX_FIELD_TEXT = 1024
_SECRET = re.compile(
    "token|secret|password|authorization|cookie|credential|signature|apikey", re.IGNORECASE
)
# The words of a name: "APIKey" is "API" and "Key", and "monkey" is one word.
_WORDS = re.compile("[A-Z]+(?![a-z])|[A-Z]?[a-z]+")
# A name starts where no other one is running, so a long word is read only once.
_HEADER = re.compile(r"""(?<![A-Za-z0-9_-])([A-Za-z0-9_-]+)["']?:[ \t]*""")
_HEADER_NAME = re.compile("(proxy-)?authorization|(set-)?cookie", re.IGNORECASE)
# All that is between the quotes or brackets, and the rest of the line without
# them.
_HEADER_VALUE = re.compile(
    r""""[^"\\]*(?:\\[\s\S][^"\\]*)*"?"""
    r"""|'[^'\\]*(?:\\[\s\S][^'\\]*)*'?|\[[^\]]*\]?|[^ \t\r\n][^\r\n]*"""
)
_QUERY = re.compile(r"[?&;#]([^ \t\r\n=&?;#]+)=")
_QUERY_VALUE = re.compile(r'[^ \t\r\n&;#"<>]+')
_ENCLOSED = {'"': '"', "'": "'", "[": "]"}
_URL_USER_INFO = re.compile(r'://[^ \t\r\n/?#"]*@')
_AUTH_SCHEME = re.compile(r"(bearer|basic)([ \t\r\n]+)([a-z0-9._~+/=-]+)", re.ASCII | re.IGNORECASE)
# An ordinary word can follow the scheme, as in "missing bearer token".
_CREDENTIAL = re.compile("[0-9_~+/=]|[a-z][A-Z]|.{20}")


def _names_secret(name: str) -> bool:
    return bool(_SECRET.search(name)) or any(
        word.lower() in ("key", "sig") for word in _WORDS.findall(name)
    )


def _header_names_secret(name: str) -> bool:
    """A hyphen tells a header from a word before a colon, as in "invalid api
    key: check the settings"."""
    return bool(_HEADER_NAME.fullmatch(name)) or ("-" in name and _names_secret(name))


def _redact_named(
    text: str, start: re.Pattern[str], value: re.Pattern[str], secret: Callable[[str], bool]
) -> str:
    """Redact the value after each name that is secret. What follows another
    name is searched too, as in "request failed: X-Api-Key: ..."."""
    parts = []
    at = 0
    while name := start.search(text, at):
        parts.append(text[at : name.end()])
        at = name.end()
        if secret(name[1]) and (found := value.match(text, at)):
            parts.append(_redacted_value(found[0]))
            at = found.end()
    return "".join((*parts, text[at:]))


def _redacted_value(value: str) -> str:
    """Keep the quotes or brackets around the value."""
    end = _ENCLOSED.get(value[0])
    if end is None:
        return "REDACTED"
    inner = value[1:].removesuffix(end)
    if not inner:
        return value
    return f"{value[0]}REDACTED{end if len(inner) < len(value) - 1 else ''}"


def redact_text(text: str) -> str:
    """Hide the secrets that error texts commonly show: the user info in a URL,
    a query parameter or a header whose name suggests a secret, and the token
    after "Bearer" or "Basic". It doesn't know every secret. The rules are the
    same in every AGNT5 SDK.
    """
    text = _redact_named(text, _HEADER, _HEADER_VALUE, _header_names_secret)
    text = _AUTH_SCHEME.sub(
        lambda m: f"{m[1]}{m[2]}REDACTED" if _CREDENTIAL.search(m[3]) else m[0], text
    )
    text = _URL_USER_INFO.sub("://REDACTED@", text)
    return _redact_named(text, _QUERY, _QUERY_VALUE, lambda name: _names_secret(unquote_plus(name)))


def _saved_text(text: str, limit: int) -> str:
    """The text without the secrets it shows, cut on a whole character."""
    return redact_text(text).encode("utf-8", "replace")[:limit].decode("utf-8", "ignore")


def error_record(error: Exception) -> dict[str, Any]:
    """What a resumed run needs to raise ``error`` again: its message, where its
    class is, and its simple public fields, such as a status code."""
    from .activation import _class_data, failure_error_data

    try:
        named = failure_error_data(error)
    except Exception:
        # The error can't be shown as text, and that isn't the step's failure.
        named = {"message": "", "type": type(error).__name__}
    named.update(_class_data(error))
    record = {name: named[name] for name in ("message", "type", "class") if name in named}
    record["message"] = _saved_text(record["message"], _MAX_MESSAGE)
    if isinstance(error, (CredentialBrokerError, ToolPolicyError, _ModelInputError)):
        # These are made again by their constructors, from the fields they name.
        given = {name: value for name, value in named.items() if name not in record}
        record["fields"] = _simple_fields({**given, **given.get("fields", {})})
        return record
    attributes = dict(vars(error))
    if isinstance(error, URLError) and "reason" in attributes:
        reason = _wrapped_reason(attributes.pop("reason"))
        if reason is None:
            return {"message": record["message"], "type": record["type"], "lost": True}
        record["reason"] = reason
    elif isinstance(error, OSError):
        args = _os_error_args(error)
        if args:
            record["args"] = args
    record["attributes"] = _simple_fields(attributes)
    return record


def _os_error_args(error: OSError) -> list[Any]:
    """What sets the fields of an OSError, which its ``vars`` don't show."""
    if error.errno is None:
        # Some show their arguments as a tuple, so the message isn't enough.
        if str(error) != str(error.args):
            return []
        shown = _simple_fields({f"arg{n}": value for n, value in enumerate(error.args)})
        return list(shown.values()) if len(shown) == len(error.args) else []
    fields = _simple_fields(
        {
            "errno": error.errno,
            "text": error.strerror,
            "file": error.filename,
            "file2": error.filename2,
        }
    )
    if "errno" not in fields:
        return []
    args = [fields["errno"], fields.get("text")]
    if "file2" in fields:
        return [*args, fields.get("file"), None, fields["file2"]]
    return [*args, fields["file"]] if "file" in fields else args


def _wrapped_reason(reason: Any) -> str | dict[str, Any] | None:
    """What a URLError wraps, or None when it can't come back as it was.

    A retry loop often looks at the network error inside, so this is the one
    nested value that is saved: a standard library OSError, only by its class,
    its errno and its text.
    """
    if isinstance(reason, str):
        return _saved_text(reason, _MAX_FIELD_TEXT)
    module = type(reason).__module__.partition(".")[0]
    if not isinstance(reason, OSError) or module not in sys.stdlib_module_names:
        return None
    if vars(reason) or reason.filename is not None:
        return None
    record = error_record(reason)
    del record["attributes"]
    restored = restored_error(record)
    same = type(restored) is type(reason) and restored.args == reason.args
    return record if same and str(restored) == str(reason) else None


def _simple_fields(fields: Mapping[str, Any]) -> dict[str, Any]:
    """The public fields that hold text, a number or a boolean.

    An error can carry a whole request with its headers, and the checkpoint is
    part of the run's record, so nothing else is saved, nor is a field whose name
    suggests a secret.
    """
    simple: dict[str, Any] = {}
    for name, value in fields.items():
        if name.startswith("_") or _names_secret(name):
            continue
        if isinstance(value, str):
            simple[name] = _saved_text(value, _MAX_FIELD_TEXT)
        elif isinstance(value, int) or (isinstance(value, float) and math.isfinite(value)):
            simple[name] = value
    return simple


def restored_error(record: dict[str, Any]) -> Exception | None:
    """The error a record holds, as the class it first was, or None when that
    class isn't loaded or what the error wrapped wasn't saved. A record never
    makes the process import one."""
    from .activation import _error_as_first_raised, _recorded_class

    cls = None if record.get("lost") else _recorded_class(record)
    if cls is None:
        return None
    message = str(record.get("message", ""))
    recorded = _RecordedError(message)
    if issubclass(cls, OSError):
        error = _restored_os_error(cls, record, recorded)
    else:
        error = _error_as_first_raised(record, recorded)
    if error is not recorded:
        if isinstance(error, ActivationError) and "code" in vars(error):
            error.code = ActivationErrorCode(error.code)
        return error
    # The class is here, but its text needs a field that wasn't saved as it was,
    # such as a response, or a URL with a key in it. A check on the type or the
    # status must still match, so only the text is replaced.
    same = {"__module__": cls.__module__, "__qualname__": cls.__qualname__}
    try:
        shown = type(cls.__name__, (cls,), {**same, "__str__": lambda _: message})
        if issubclass(cls, OSError):
            error = _restored_os_error(shown, record, recorded)
            return None if error is recorded else error
        error = shown.__new__(shown)
        error.args = (message,)
        error.__dict__.update(record.get("attributes") or record.get("fields") or {})
    except Exception:
        return None
    return error


def _restored_os_error(
    cls: type[OSError], record: dict[str, Any], recorded: _RecordedError
) -> Exception:
    """The error, or ``recorded`` when its text would be another one."""
    args = record.get("args") or [str(recorded)]
    try:
        if "reason" in record:
            reason = record["reason"]
            if isinstance(reason, dict):
                reason = restored_error(reason)
            if reason is None:
                return recorded
            args = [reason]
        # Whichever of the two the class uses sets the errno. Its own constructor
        # isn't called, because its arguments aren't known.
        error = OSError.__new__(cls, *args)
        OSError.__init__(error, *args)
        if "reason" in record:
            error.reason = reason
        error.__dict__.update(record.get("attributes") or {})
        return error if str(error) == str(recorded) else recorded
    except Exception:
        return recorded


@dataclass(frozen=True)
class StepCall:
    """One call of a step or a pause: which name, and which call of that name."""

    # With an explicit key, ``<name>:<key>``.
    name: str
    # A call with an explicit key isn't counted: the key says which step it is,
    # wherever it is called from.
    number: int | Literal["key"]
    # The step whose body made the call. Calls inside it are counted apart: a
    # replay skips the body of a finished step, and the workflow's next call of
    # that name would otherwise get the result of the one inside.
    inside: str = ""
    # A later try of the step around it called it with another input.
    other_input: bool = False

    @property
    def label(self) -> str:
        name = self.name.translate(_ESCAPES)
        label = name if self.number == 0 else f"{name}#{self.number}"
        return f"{self.inside}/{label}" if self.inside else label

    @property
    def position(self) -> int | str:
        """What the note says: which call of the name this is."""
        return f"{self.inside}/{self.number}" if self.inside else self.number

    def key(self, prefix: str) -> str:
        # A position holds no ":", so the first one is where the name begins.
        return f"{prefix}{self.position}:{self.name}"

    @contextmanager
    def running(self) -> Iterator[None]:
        """Run the step's body, so the calls it makes are known as inside it."""
        token = _inside.set(self.label)
        try:
            yield
        finally:
            _inside.reset(token)


def _call_at(position: int | str, name: str) -> StepCall:
    """The call of the name with this position."""
    inside, _, number = str(position).rpartition("/")
    if number == "key":
        return StepCall(name, number)
    return StepCall(name, int(number) if number.isdigit() else 0, inside)


class SavedSteps:
    """Finds and saves the results of a run's steps and pauses.

    Each call is its own step: the first call of a name, the second, and so on.
    The versions before knew a step by its name alone, and answered every later
    call from the first result. A run can move between the two, because a
    deployment can change its code under the same address. So:

    - The first result of a name is saved where the versions before look for
      it, and ``__agnt5__/step@<name>`` beside it says which call it is of.
      They find the finished step and ignore the note.
    - Later results are saved under ``__agnt5__/step#<call>:<name>``.
    - A result with no note was saved by a version before. The run may have
      passed its second call already, on the first one's answer, so that name
      keeps the old rule until the run ends.
    """

    def __init__(
        self,
        values: Callable[[], Mapping[str, Any]],
        save: Callable[[str, Any], None],
        prefix: str = "",
    ) -> None:
        self._values = values
        self._save = save
        self._prefix = prefix
        self._calls: dict[tuple[str, str], int] = {}
        # What was saved when the invocation began. Results saved since don't
        # change it, so every replay decides the same way.
        self._old: set[str] = set()
        self._answered: set[str] = set()
        # The calls with a key whose bodies ran in this invocation.
        self._begun: set[str] = set()
        # The last call of each name that finished or saved something inside it,
        # by the label of the name's first call. Going through the values for
        # each failure would make a long retry loop slow to replay.
        self._furthest: dict[str, int] = {}
        loaded = values()
        for key in loaded:
            if key.startswith(prefix) and not key.startswith(_OURS):
                name = key.removeprefix(prefix)
                if _CALL_NOTE + name not in loaded:
                    self._old.add(name)
            elif key.startswith(READ_IN_STEP):
                self.reached(key.removeprefix(READ_IN_STEP).rpartition("/")[0])
            elif key.startswith(_CALL_NOTE):
                self.reached(_call_at(loaded[key], key.removeprefix(_CALL_NOTE)).label)
            elif key.startswith((_LATER_STEP, _FAILED_STEP)):
                position, _, name = key.partition("#")[2].partition(":")
                call = _call_at(position, name)
                self.reached(call.label if key.startswith(_LATER_STEP) else call.inside)

    def reached(self, label: str) -> None:
        """Note that the labelled call got further: it finished, or something
        inside it was saved. So did the calls it is inside."""
        while label:
            inside, _, last = label.rpartition("/")
            _, _, number = last.partition("#")
            first = label.removesuffix(f"#{number}")
            if number != "key":
                self._furthest[first] = max(int(number or 0), self._furthest.get(first, 0))
            label = inside

    def asked(self) -> None:
        """Note that the step that is running asks a question. The run went on to
        it from the calls before it that failed, and mustn't try those again."""
        label = _inside.get()
        if label:
            self._save(f"{READ_IN_STEP}{label}/question", True)
            self.reached(label)

    def next(self, name: str, key: str | None = None) -> StepCall:
        # The versions before ignored the key and saved the step by its name.
        if key is not None and name not in self._old:
            return self.with_key(name, key)
        inside = _inside.get()
        number = self._calls.get((inside, name), 0)
        self._calls[inside, name] = number + 1
        return StepCall(name, number, inside)

    def is_old(self, name: str) -> bool:
        return name in self._old

    def result(self, call: StepCall) -> tuple[bool, Any]:
        """Whether the call has a saved result, and the result.

        Raises the failure the call ended with, when the workflow went on from
        it to a later call that got further. Trying again could succeed now, and
        the workflow would then do that later call's work twice, as in a retry
        loop. A failure with no such call after it is tried again.
        """
        values = self._values()
        bare = self._prefix + call.name
        if call.number != "key" and call.name in self._old:
            if call.name in self._answered:
                self.note_old_answer(call.name)
            self._answered.add(call.name)
            return True, values[bare]
        key = self._saved_under(call)
        if key is not None:
            return True, values[key]
        if call.number == "key":
            # Trying it again is the same step, so the steps inside it are too.
            if call.name in self._begun:
                self._restart(call)
            self._begun.add(call.name)
            return False, None
        failed = values.get(call.key(_FAILED_STEP))
        if failed is not None and self._passed(call):
            error = restored_error(failed)
            if error is None:
                error = RuntimeError(str(failed.get("message", "")))
                logger.warning(
                    "Step '%s' failed with a %s before this run was resumed. That class can't be "
                    "found, so the error is a RuntimeError now, and a check on its type may not match.",
                    call.name,
                    failed.get("type"),
                )
            raise error
        return False, None

    def key_of(self, call: StepCall) -> str:
        """Where the finished call's result is saved."""
        if call.number != "key" and call.name in self._old:
            return self._prefix + call.name
        return self._saved_under(call) or ""

    @staticmethod
    def with_key(name: str, key: str) -> StepCall:
        return StepCall(f"{name.translate(_ESCAPES)}:{key}", "key")

    @classmethod
    def saved_with_key(cls, name: str, key: str) -> str:
        """Where the result of the step with this explicit key is."""
        return cls.with_key(name, key).key(_LATER_STEP)

    def _restart(self, call: StepCall) -> None:
        """Count the calls inside this one from the start, as its body runs."""
        inside = (call.label, f"{call.label}/")
        for place, name in list(self._calls):
            if place == inside[0] or place.startswith(inside[1]):
                del self._calls[place, name]

    def _saved_under(self, call: StepCall) -> str | None:
        values = self._values()
        bare = self._prefix + call.name
        noted = values.get(_CALL_NOTE + call.name) == call.position
        if noted and bare in values and call.number != "key":
            return bare
        later = call.key(_LATER_STEP)
        return later if later in values else None

    def _passed(self, call: StepCall) -> bool:
        """Whether a later call of the name, from the same place, finished or
        saved something inside it. Such a call may have paused in its body, and
        the run then has to go on with it."""
        return self._furthest.get(replace(call, number=0).label, 0) > int(call.number)

    def save(self, call: StepCall, value: Any) -> None:
        self.reached(call.label)
        if call.number == "key":
            self._save(call.key(_LATER_STEP), value)
            return
        values = self._values()
        bare = self._prefix + call.name
        if call.name not in self._old:
            # A name like one of our keys would take that key's place.
            taken = bare in values and values.get(_CALL_NOTE + call.name) != call.position
            if taken or bare.startswith(_OURS):
                self._save(call.key(_LATER_STEP), value)
                return
            self.note_first(call)
        self._save(bare, value)

    def note_first(self, call: StepCall) -> None:
        """Mark the result saved under the bare name as this call's."""
        self._save(_CALL_NOTE + call.name, call.position)

    def has_note(self, name: str) -> bool:
        return _CALL_NOTE + name in self._values()

    def fail(self, call: StepCall, error: Exception) -> None:
        if call.number == "key":
            return
        self.reached(call.inside)
        self._save(call.key(_FAILED_STEP), error_record(error))

    def note_old_answer(self, name: str) -> None:
        """Say once per run that a later call got the first one's result."""
        noted = _OLD_ANSWER_NOTED + name
        if noted in self._values():
            return
        self._save(noted, True)
        logger.warning(
            "This run began on an SDK version that treats steps and pauses of one name as one, "
            "so a later call of '%s' got the first one's result. "
            "New runs treat each call as its own.",
            name,
        )
