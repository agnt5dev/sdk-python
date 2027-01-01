"""
Simple state management API for coordination and control flow.

State API provides scoped key-value storage for:
- Run-scoped state (ephemeral, cleared when run completes)
- Session-scoped state (multi-turn conversation state)
- User-scoped state (long-term user preferences)

In a keyed agent's instance run, ``ctx.state`` is the instance's durable
state instead: values kept across the instance's runs, each change a new
version, and values set with ``ephemeral=True`` kept for the run only.

Example:
    # Run-scoped state (coordination within single workflow)
    ctx.state.set("phase", "research")
    phase = ctx.state.get("phase")

    # Session-scoped state (multi-turn conversation)
    ctx.session.state.set("context", {"topic": "travel"})

    # User-scoped state (long-term preferences)
    ctx.user.state.set("theme", "dark")
"""

import asyncio
import hashlib
import json
import logging
import re
import threading
import weakref
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Literal, NoReturn, Optional, Tuple, Union

from ._state_adapter import StateAdapter as EntityStateAdapter
from ._state_adapter import StateLock
from .exceptions import (
    AgentInstanceError,
    AgentInstancesUnavailableError,
    AgentStateError,
    StateConflictError,
    StateRefusedError,
)
from .progress import Execution, current_execution

logger = logging.getLogger(__name__)

__all__ = [
    "Label",
    "SessionContext",
    "StateChange",
    "StateEntry",
    "StateKeyInfo",
    "StateManager",
    "StateVersion",
    "StateWrite",
    "UserContext",
]

#: A value's taint label: who could have written its content. Public because
#: ``StateEntry.label`` and ``StateKeyInfo.label`` are typed with it; ``agnt5``
#: exports it too, so its import path stays when other features label content.
Label = Literal["trusted", "untrusted", "unknown"]


@dataclass(frozen=True)
class StateEntry:
    """A value with its value version and label."""

    key: str
    value: Any
    version: Optional[int]
    """The value version; ``None`` for an ephemeral value."""
    label: Label
    ephemeral: bool
    named_key: Optional[str]
    """For a value stored under ``outside/``, the key the run asked for."""


@dataclass(frozen=True)
class StateKeyInfo:
    """A key with its value's size, version and label, without the value."""

    key: str
    size: int
    """Bytes of the value's JSON encoding."""
    version: Optional[int]
    """``None`` for an ephemeral value."""
    label: Label
    ephemeral: bool


@dataclass(frozen=True)
class StateWrite:
    """Where a ``set``, ``edit`` or ``append`` landed."""

    key: str
    version: Optional[int]
    """The new value version; ``None`` for an ephemeral write or outside an
    instance run."""


@dataclass(frozen=True)
class StateVersion:
    """One entry in an instance's change log."""

    number: int
    """The state version the change made."""
    keys: Tuple[str, ...]
    actor: str
    """A run and step id, or an API caller."""
    cause: str
    """Why: an API edit's cause, or the events a run took. Empty when none
    was recorded."""
    created_at: datetime
    edit_id: Optional[str]
    """Set for an API edit."""
    model_proposed: bool
    """Made inside a tool call the model proposed."""


@dataclass(frozen=True)
class StateChange:
    """What a change from the customer's backend did."""

    state_version: int
    value_version: Optional[int]
    """``None`` after a delete."""
    changed: bool
    """``False`` when the value was already equal."""


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)

# The runtime's limits, checked here too so a change that can't pass is
# refused with a clear error before anything is sent.
_MAX_KEY_BYTES = 200
_MAX_VALUE_BYTES = 64 * 1024
# The batch limit for kept reads: the value of sdk-core's
# instance_state::MAX_KEPT_READS_BYTES, which the native module doesn't
# expose, mirrored here. The runtime counts read ids and answers as sent, but
# the journal record holds each answer in base64, and a change carries its
# own value beside its reads, so the SDK counts what the record will hold
# (see _kept_size) and stays under the limit either way.
_MAX_KEPT_READS_BYTES = 1024 * 1024
# The JSON around one kept read in the record: its field names, quotes and
# separators. Counted so many small reads can't add up past the limit.
_KEPT_READ_OVERHEAD = 32
_KEY_CHARACTERS = re.compile(r"^[A-Za-z0-9_./-]+$")

# The dispatch fields that carry the run's lease to the runtime, which checks
# them before it changes anything for the run.
_AUTHORITY_KEYS = (
    "project_id",
    "tenant_id",
    "deployment_id",
    "dispatch_mode",
    "worker_id",
    "worker_session_id",
    "lease_id",
    "lease_attempt",
    "assignment_commit_offset",
    "attempt",
)

_VERSIONS_NEED_AN_INSTANCE = (
    "Versions and the change log of ctx.state need a keyed agent's instance run: a run "
    "of an agent declared with per=..., started by an event to one of its instances. "
    "In this run ctx.state is run state, which has no versions."
)


def _not_an_instance() -> AgentInstancesUnavailableError:
    return AgentInstancesUnavailableError("not_an_instance", _VERSIONS_NEED_AN_INSTANCE)


def _versions_not_readable() -> AgentInstancesUnavailableError:
    # Old values aren't kept in a readable form yet, so no version but the
    # current one can be read, even in an instance run.
    return AgentInstancesUnavailableError(
        "not_an_instance",
        "Reading ctx.state at an earlier version isn't available yet: only the current "
        "versions can be read. Pass no version to read the current value.",
    )


def is_durable_run(metadata: Optional[Dict[str, str]]) -> bool:
    """Whether the runtime stamped this run's ``ctx.state`` durable.

    The runtime's leader stamps an instance run when it starts it with
    durable state on; the stamp stays for the run's life. Every other run's
    ``ctx.state`` is run state.
    """
    return (metadata or {}).get("instance_state") == "durable"


def _encode(key: str, value: Any) -> bytes:
    try:
        text = json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise StateRefusedError(
            f"The value for {key!r} can't be stored: JSON can't carry it ({error}).",
            reason="not_json",
            key=key,
        ) from error
    return text.encode("utf-8")


def _check_key(key: str) -> None:
    if not isinstance(key, str):
        raise TypeError(f"key must be a string, not {type(key).__name__}")
    problem = None
    if not key:
        problem = "it is empty"
    elif len(key.encode("utf-8")) > _MAX_KEY_BYTES:
        problem = f"it is over {_MAX_KEY_BYTES} bytes"
    elif not _KEY_CHARACTERS.match(key):
        problem = "it may hold only letters, digits, '-', '_', '.' and '/'"
    elif any(segment in ("", ".", "..") for segment in key.split("/")):
        problem = "it has an empty, '.' or '..' segment between slashes"
    if problem is not None:
        raise StateRefusedError(
            f"The key {key!r} can't be used: {problem}.", reason="key_rule", key=key
        )


def _text(name: str, value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, not {type(value).__name__}")
    return value


def _args_hash(*parts: Any) -> str:
    digest = hashlib.sha256(
        json.dumps(parts, separators=(",", ":"), sort_keys=True, default=repr).encode("utf-8")
    )
    return digest.hexdigest()[:16]


def _refused_edit(key: str, reason: str, message: str) -> StateRefusedError:
    return StateRefusedError(message, reason=reason, key=key)


class _RunState:
    """
    Simple key-value state manager for coordination and control flow.

    Run state: ``ctx.state`` in every run that isn't a durable instance run,
    one JSON blob per scope, as it has always been.
    """

    def __init__(
        self,
        state_adapter: EntityStateAdapter,
        scope: str,
        scope_id: str,
    ):
        """
        Initialize state manager.

        Args:
            state_adapter: Entity state adapter for platform communication
            scope: State scope ("run", "session", "user", "global")
            scope_id: Scope identifier (run_id, session_id, user_id)
        """
        self._state_adapter = state_adapter
        self._scope = scope
        self._scope_id = scope_id

        # In-memory cache of state (loaded lazily)
        self._cache: Optional[Dict[str, Any]] = None
        self._cache_loaded = False
        # Version of the stored state the cache was read at. Saves are
        # checked against it, so a write made by someone else after our read
        # is refused rather than overwritten.
        self._version: Optional[int] = None
        self._lock = StateLock()

    async def _ensure_loaded(self) -> None:
        """Lazy-load state from platform on first access."""
        if self._cache_loaded:
            return

        # Use entity_type="state", entity_key="kv" for all state
        # A failed read raises StateLoadError. Carrying on with an empty map
        # here would erase every stored key on the next save.
        state, version = await self._state_adapter.load_with_version(
            entity_type="state",
            entity_key="kv",
            scope=self._scope,
            scope_id=self._scope_id,
        )

        self._cache = state if state else {}
        self._version = version
        self._cache_loaded = True

    async def get(self, key: str, default: Any = None) -> Any:
        """
        Get state value by key.

        Args:
            key: State key
            default: Default value if key doesn't exist

        Returns:
            State value or default

        Example:
            phase = await ctx.state.get("phase", "init")
            count = await ctx.state.get("iteration_count", 0)
        """
        async with self._lock:
            await self._ensure_loaded()
            return self._cache.get(key, default)  # type: ignore

    async def set(self, key: str, value: Any) -> None:
        """
        Set state value by key.

        Args:
            key: State key
            value: State value (must be JSON-serializable)

        Example:
            await ctx.state.set("phase", "research")
            await ctx.state.set("agents_completed", ["researcher", "writer"])
        """
        async with self._lock:
            await self._ensure_loaded()
            await self._put(key, value)

    async def _put(self, key: str, value: Any) -> None:
        # Update in-memory cache
        self._cache[key] = value  # type: ignore

        # Save to platform
        await self._save()

        logger.debug(f"Set state key '{key}' in {self._scope}:{self._scope_id[:8]}...")

    async def delete(self, key: str) -> None:
        """
        Delete state key.

        Args:
            key: State key to delete

        Example:
            await ctx.state.delete("temp_data")
        """
        async with self._lock:
            await self._ensure_loaded()

            if key in self._cache:  # type: ignore
                del self._cache[key]  # type: ignore
                await self._save()
                logger.debug(f"Deleted state key '{key}' from {self._scope}:{self._scope_id[:8]}...")

    async def clear(self) -> None:
        """
        Clear all state keys.

        Example:
            await ctx.state.clear()
        """
        async with self._lock:
            await self._ensure_loaded()
            self._cache = {}  # type: ignore
            await self._save()
        logger.debug(f"Cleared all state for {self._scope}:{self._scope_id[:8]}...")

    async def keys(self) -> list:
        """
        Get list of all state keys.

        Returns:
            List of state keys

        Example:
            all_keys = await ctx.state.keys()
        """
        async with self._lock:
            await self._ensure_loaded()
            return list(self._cache.keys())  # type: ignore

    async def edit(self, key: str, old_text: str, new_text: str) -> None:
        """Replace the one exact occurrence of ``old_text`` in a text value."""
        async with self._lock:
            await self._ensure_loaded()
            if key not in self._cache:  # type: ignore
                raise _refused_edit(key, "no_value", f"There is no value for {key!r} to edit.")
            current = self._cache[key]  # type: ignore
            if not isinstance(current, str):
                raise _refused_edit(key, "not_text", f"The value for {key!r} isn't text.")
            found = current.count(old_text)
            if found != 1:
                reason = "text_not_found" if found == 0 else "text_ambiguous"
                raise _refused_edit(
                    key,
                    reason,
                    f"The text to replace occurs {found} times in {key!r}; it must occur once.",
                )
            await self._put(key, current.replace(old_text, new_text, 1))

    async def append(self, key: str, text: str) -> None:
        """Add ``text`` to the end of a text value, creating it if there is none."""
        async with self._lock:
            await self._ensure_loaded()
            current = self._cache.get(key, "")  # type: ignore
            if not isinstance(current, str):
                raise _refused_edit(key, "not_text", f"The value for {key!r} isn't text.")
            await self._put(key, current + text)

    async def _save(self) -> None:
        """Save state to platform with optimistic locking."""
        expected_version = self._version
        if expected_version is None:
            # Nothing was read before this write (a whole-document replace),
            # so there is no earlier read for another writer to invalidate.
            _, expected_version = await self._state_adapter.load_with_version(
                entity_type="state",
                entity_key="kv",
                scope=self._scope,
                scope_id=self._scope_id,
            )

        # Raises StateConflictError if another writer saved since our read.
        try:
            self._version = await self._state_adapter.save_state(
                entity_type="state",
                entity_key="kv",
                state=self._cache,  # type: ignore
                expected_version=expected_version,
                scope=self._scope,
                scope_id=self._scope_id,
            )
        except Exception as e:
            # Drop the copy whatever the failure. After a conflict it is stale;
            # after any other failure it holds a change the caller was told
            # was not saved, which a later write must not persist. The next
            # access reloads what is stored.
            self._cache = None
            self._cache_loaded = False
            self._version = None
            if isinstance(e, StateConflictError):
                raise
            logger.error(f"Failed to save state for {self._scope}:{self._scope_id[:8]}...: {e}")
            raise


def _native_error_class() -> Optional[type]:
    try:
        from ._core import InstanceStateError
    except ImportError:  # pragma: no cover - the extension is always built in a worker
        return None
    return InstanceStateError


# sdk-core's codes for a request the runtime refused as malformed. Sending it
# again can't help, so these stay in the state errors' family. Every other
# code is a runtime that couldn't answer (unavailable, timed out, or failed
# inside), which says nothing about the state itself.
_REFUSAL_CODES = frozenset({"INVALID_INPUT", "INVALID_MESSAGE", "INVALID_STATE"})


def _kept_size(read_id: str, result: bytes) -> int:
    """The bytes one kept read takes in the journal record: its id, its
    answer in base64, and the JSON around them."""
    return len(read_id.encode("utf-8")) + 4 * ((len(result) + 2) // 3) + _KEPT_READ_OVERHEAD


def _raise_native(error: BaseException) -> NoReturn:
    """Raise the typed error for a request the native client failed, or
    ``error`` as it is when it isn't one.

    The native error carries sdk-core's ``(code, message, retryable)``. A
    refusal raises ``AgentStateError``, as the runtime's other refusals do;
    an outage raises ``AgentInstanceError`` with the code and ``retryable``,
    as the instance timers and the backend store do, so a caller retrying on
    ``retryable`` doesn't mistake it for a refusal of the change.
    """
    native = _native_error_class()
    if native is None or not isinstance(error, native) or not error.args:
        raise error
    code = str(error.args[0])
    message = str(error.args[1]) if len(error.args) > 1 else str(error)
    retryable = bool(error.args[2]) if len(error.args) > 2 else False
    if code == "INSTANCE_STATE_NOT_ENABLED":
        raise AgentInstancesUnavailableError(
            "unsupported_runtime",
            "The runtime this worker is connected to doesn't serve durable state for this "
            "run: it is turned off there, or the runtime is older than this SDK.",
        ) from error
    if code == "STALE_AUTHORITY":
        from .exceptions import ActivationError, ActivationErrorCode

        raise ActivationError(ActivationErrorCode.STALE_AUTHORITY, message) from error
    if code in _REFUSAL_CODES:
        raise AgentStateError(message, reason=code.lower(), code=code) from error
    raise AgentInstanceError(message, code=code, retryable=retryable) from error


class _InstanceSession:
    """What one attempt of an instance run carries between its state calls.

    Every ``ctx.state`` of the attempt shares it: the newest offset its own
    changes returned, which each read waits for; the starting version, from
    the first read; and the reads not yet kept. A read's answer must reach
    the journal before anything durable follows it, so a later attempt reads
    what this one did: the next change carries the pending reads, and
    otherwise they are kept in one call before the run's next activation or
    its end.

    Reads taken off the queue stay owed until the keep or change carrying
    them returns, so a gathered task reaching its own activation meanwhile
    waits for that call, and keeps the reads itself if the call failed.
    """

    def __init__(self, worker: Any, run_id: str, metadata: Dict[str, str]) -> None:
        self.worker = worker
        self.run_id = run_id
        self.metadata = metadata
        self.min_offset = 0
        self.starting_version: Optional[int] = None
        self._pending: List[Tuple[str, bytes]] = []
        self._pending_bytes = 0
        # Calls carrying reads that haven't returned yet. A plain ``def`` tool
        # runs in a thread and can bring an event loop of its own, so these
        # belong to no loop, and the lock keeps a read from falling between
        # taking the queue and marking the call that carries it.
        self._in_flight: "set[Future[None]]" = set()
        self._lock = threading.Lock()

    def note_offset(self, offset: Any) -> None:
        self.min_offset = max(self.min_offset, int(offset or 0))

    def take_reads(self) -> "Tuple[List[Tuple[str, bytes]], Future[None]]":
        """The pending reads, and the mark that a call carries them: pass it to
        ``landed`` once the call returned."""
        call: "Future[None]" = Future()
        with self._lock:
            reads, self._pending, self._pending_bytes = self._pending, [], 0
            self._in_flight.add(call)
        return reads, call

    async def reads_for_change(
        self, change_bytes: int
    ) -> "Tuple[List[Tuple[str, bytes]], Future[None]]":
        """The pending reads a change of ``change_bytes`` can carry.

        The change's record holds its value and its reads together, so when
        both would pass the limit the reads are kept on their own first, and
        the change carries none.
        """
        if self._pending and self._pending_bytes + change_bytes > _MAX_KEPT_READS_BYTES:
            await self.flush()
        return self.take_reads()

    def landed(self, call: "Future[None]") -> None:
        """The call returned: its reads are kept, or were put back."""
        with self._lock:
            self._in_flight.discard(call)
        if not call.done():
            call.set_result(None)

    def put_back(self, reads: List[Tuple[str, bytes]]) -> None:
        # Not known to be kept: keeping a read twice is harmless, losing one
        # isn't.
        with self._lock:
            self._pending = list(reads) + self._pending
            self._pending_bytes = sum(_kept_size(i, r) for i, r in self._pending)

    async def pend(self, read_id: str, result: bytes) -> None:
        # A read past the limit on its own can't be split, so it goes alone.
        size = _kept_size(read_id, result)
        if self._pending and self._pending_bytes + size > _MAX_KEPT_READS_BYTES:
            await self.flush()
        with self._lock:
            self._pending.append((read_id, result))
            self._pending_bytes += size

    async def flush(self) -> None:
        """Return once every read this attempt made is in the journal."""
        while True:
            if self._pending:
                reads, call = self.take_reads()
                if not reads:
                    # Another thread took them first, and its call is waited for.
                    self.landed(call)
                    continue
                try:
                    offset = await self.worker.keep_instance_state_reads_async(
                        self.run_id, self.metadata, reads
                    )
                except Exception as error:
                    self.put_back(reads)
                    _raise_native(error)
                finally:
                    self.landed(call)
                self.note_offset(offset)
                continue
            with self._lock:
                in_flight = list(self._in_flight)
                # A call in another thread can have put its reads back just now.
                put_back = bool(self._pending)
            if put_back:
                continue
            if not in_flight:
                return
            # Another task's keep or change holds reads; a failed one puts
            # them back, and the next pass keeps them.
            await asyncio.wait([asyncio.wrap_future(call) for call in in_flight])


# The live session of each attempt on this worker, so the activation and
# run-end paths can keep its reads without holding a context. Two attempts of
# a run can be here at once, each with its own lease, so the run ID alone
# doesn't say whose reads these are.
_sessions: "weakref.WeakValueDictionary[tuple[str, Optional[Execution]], _InstanceSession]" = (
    weakref.WeakValueDictionary()
)


def _session_of(run_id: str) -> "Optional[_InstanceSession]":
    execution = current_execution()
    if execution is not None:
        return _sessions.get((run_id, execution))
    # Called from a thread the handler started itself, which has no context to
    # say which attempt it belongs to: take the newest.
    sessions = [session for key, session in list(_sessions.items()) if key[0] == run_id]
    return sessions[-1] if sessions else None


async def keep_pending_reads(run_id: str) -> None:
    """Keep the reads ``run_id`` made that no change carried.

    Called just before the run's next activation begins and before its end,
    so nothing durable follows a read that a later attempt couldn't get back.
    """
    session = _session_of(run_id)
    if session is not None:
        await session.flush()


def forget_instance_state(run_id: str) -> None:
    """Drop the calling attempt's session once its dispatch is over."""
    _sessions.pop((run_id, current_execution()), None)


def _expect(expect_version: Any, *, allow_new: bool) -> Dict[str, Any]:
    if expect_version is None:
        return {}
    if allow_new and expect_version == "new":
        return {"expect_new": True}
    if isinstance(expect_version, bool) or not isinstance(expect_version, int):
        allowed = 'an int or "new"' if allow_new else "an int"
        raise TypeError(f"expect_version must be {allowed}, not {expect_version!r}")
    if expect_version < 0:
        raise ValueError(f"expect_version must not be negative, got {expect_version}")
    return {"expect_version": expect_version}


def _from_ns(ns: int) -> datetime:
    # datetime holds microseconds, so the runtime's nanoseconds are truncated.
    return _EPOCH + timedelta(microseconds=int(ns) // 1000)


def _value(native: Any) -> Any:
    raw = bytes(native.value or b"")
    return json.loads(raw) if raw else None


class _InstanceState:
    """The instance's durable state, as ``ctx.state`` in an instance run.

    Every call goes to the runtime: a read is never answered from a copy, so
    an API edit made since the run started is seen. A change's step key
    holds a hash of its arguments and counts only the earlier identical
    calls under the same parent activation, so a later attempt makes the
    same keys whatever order its concurrent tasks reach them in, and the
    runtime answers each with its first result.
    """

    def __init__(self, ctx: Any) -> None:
        self._ctx = ctx
        trace = getattr(ctx, "_trace_metadata", None) or {}
        metadata = {key: str(trace[key]) for key in _AUTHORITY_KEYS if key in trace}
        self._session = _InstanceSession(getattr(ctx, "_worker", None), ctx.run_id, metadata)
        _sessions[(ctx.run_id, getattr(ctx, "_progress_execution", None))] = self._session

    # -- naming and calling ---------------------------------------------------

    def _named(self, kind: str, name: str) -> str:
        step = self._ctx.allocate_activation_key(kind, name)
        # The ordinal counts within the parent activation only, so the key
        # names the parent too, as a timer's step key does.
        active = self._ctx.activation
        parent = (
            active.activation_id
            if active is not None
            else (self._ctx._trace_metadata or {}).get("parent_activation_id", "")
        )
        return f"{parent}/{step}" if parent else step

    def _worker(self) -> Any:
        worker = self._session.worker
        if worker is None:
            raise AgentInstancesUnavailableError(
                "unsupported_runtime", "Durable state needs the run's worker; none is attached."
            )
        return worker

    async def _change(
        self, op: str, key: str, hash_args: tuple, *, size: int = 0, **fields: Any
    ) -> Any:
        """Send one change. ``size`` is the bytes of its own value or text,
        counted with the reads it carries against the batch limit."""
        from .activation import enclosing_model_tool_step

        worker = self._worker()
        step_key = self._named(f"state:{op}", f"{key}:{_args_hash(*hash_args)}")
        model_proposed, tool_step = enclosing_model_tool_step()
        session = self._session
        reads, call = await session.reads_for_change(len(key.encode("utf-8")) + size)
        try:
            try:
                answer = await worker.change_instance_state_async(
                    session.run_id,
                    session.metadata,
                    op,
                    key,
                    step_key,
                    tool_step=tool_step,
                    model_proposed=model_proposed,
                    reads=reads,
                    **fields,
                )
            except Exception as error:
                session.put_back(reads)
                _raise_native(error)
            offset = int(answer.offset or 0)
            if not offset:
                # Refused before it reached the journal, so its reads didn't either.
                session.put_back(reads)
        finally:
            session.landed(call)
        session.note_offset(offset)
        outcome = answer.outcome
        if outcome in ("applied", "unchanged"):
            return answer
        if outcome == "conflict":
            reason = answer.reason or "stale_version"
            raise StateConflictError(
                answer.message
                or (
                    f"{key!r} already has a value."
                    if reason == "exists"
                    else f"{key!r} changed since the version this change expected."
                ),
                reason=reason,
                key=key,
                current_version=answer.current_version,
            )
        if outcome == "refused":
            raise StateRefusedError(
                answer.message or f"The change to {key!r} was refused ({answer.reason}).",
                reason=answer.reason or "refused",
                key=key,
                limit=answer.limit or None,
            )
        raise AgentStateError(
            f"The runtime answered a change to {key!r} with an outcome this SDK doesn't know "
            f"({outcome!r}); upgrade the SDK.",
            reason="unknown_outcome",
        )

    async def _read(
        self,
        kind: str,
        *,
        key: Optional[str] = None,
        prefix: Optional[str] = None,
        with_values: bool,
    ) -> Any:
        worker = self._worker()
        read_id = self._named(f"state:{kind}", key if key is not None else prefix or "")
        session = self._session
        try:
            answer = await worker.read_instance_state_async(
                session.run_id,
                session.metadata,
                key=key,
                prefix=prefix,
                with_values=with_values,
                read_id=read_id,
                min_offset=session.min_offset,
            )
        except Exception as error:
            _raise_native(error)
        if session.starting_version is None and answer.starting_version is not None:
            session.starting_version = int(answer.starting_version)
        if not answer.kept:
            await session.pend(read_id, bytes(answer.encoded))
        return answer

    # -- the surface ----------------------------------------------------------

    async def get_entry(self, key: str) -> Optional[StateEntry]:
        answer = await self._read("get", key=key, with_values=True)
        for native in answer.entries:
            if native.key == key:
                return StateEntry(
                    key=native.key,
                    value=_value(native),
                    version=native.version,
                    label=native.label,
                    ephemeral=bool(native.ephemeral),
                    named_key=native.named_key or None,
                )
        return None

    async def keys(self, prefix: str) -> List[str]:
        answer = await self._read("keys", prefix=prefix, with_values=False)
        return list(dict.fromkeys(native.key for native in answer.entries))

    async def entries(self, prefix: str) -> List[StateKeyInfo]:
        answer = await self._read("entries", prefix=prefix, with_values=False)
        return [
            StateKeyInfo(
                key=native.key,
                size=int(native.size),
                version=native.version,
                label=native.label,
                ephemeral=bool(native.ephemeral),
            )
            for native in answer.entries
        ]

    async def set(
        self, key: str, value: Any, *, ephemeral: bool, expect_version: Any
    ) -> StateWrite:
        _check_key(key)
        encoded = _encode(key, value)
        if len(encoded) > _MAX_VALUE_BYTES:
            raise StateRefusedError(
                f"The value for {key!r} is {len(encoded)} bytes as JSON; a value is at most "
                f"{_MAX_VALUE_BYTES} bytes.",
                reason="value_limit",
                key=key,
                limit="value_limit",
            )
        expect = _expect(expect_version, allow_new=True)
        answer = await self._change(
            "set",
            key,
            # The parsed value, not its encoding, so a retry that builds the
            # same object with its keys in another order keeps its step key.
            (json.loads(encoded), bool(ephemeral), expect_version),
            size=len(encoded),
            value=encoded,
            ephemeral=bool(ephemeral),
            **expect,
        )
        return StateWrite(key=answer.key or key, version=answer.value_version)

    async def delete(self, key: str, *, expect_version: Any) -> None:
        _check_key(key)
        expect = _expect(expect_version, allow_new=False)
        await self._change("delete", key, (expect_version,), **expect)

    async def edit(
        self, key: str, old_text: str, new_text: str, *, expect_version: Any
    ) -> StateWrite:
        _check_key(key)
        expect = _expect(expect_version, allow_new=False)
        answer = await self._change(
            "edit",
            key,
            (old_text, new_text, expect_version),
            size=len(old_text.encode("utf-8")) + len(new_text.encode("utf-8")),
            old_text=old_text,
            new_text=new_text,
            **expect,
        )
        return StateWrite(key=answer.key or key, version=answer.value_version)

    async def append(self, key: str, text: str) -> StateWrite:
        _check_key(key)
        answer = await self._change(
            "append", key, (text,), size=len(text.encode("utf-8")), text=text
        )
        return StateWrite(key=answer.key or key, version=answer.value_version)

    async def clear(self) -> None:
        await self._change("clear_ephemeral", "", ())

    async def history(
        self, key: Optional[str], run: Optional[str], limit: int, before: Optional[int]
    ) -> List[StateVersion]:
        worker = self._worker()
        session = self._session
        try:
            answer = await worker.instance_state_history_async(
                session.run_id,
                session.metadata,
                key=key,
                by_run_id=run,
                limit=limit,
                before=before,
            )
        except Exception as error:
            _raise_native(error)
        return [
            StateVersion(
                number=int(version.number),
                keys=tuple(version.keys),
                actor=version.actor,
                cause=version.cause or "",
                created_at=_from_ns(version.created_at_ns),
                edit_id=version.edit_id or None,
                model_proposed=bool(version.model_proposed),
            )
            for version in answer.versions
        ]

    @property
    def starting_version(self) -> int:
        version = self._session.starting_version
        if version is None:
            raise AgentStateError(
                "The run's starting version comes with its first read of ctx.state; "
                "call get, keys or entries first.",
                reason="starting_version_unread",
            )
        return version


class StateManager:
    """
    Simple key-value state manager for coordination and control flow.

    In a keyed agent's instance run it is the instance's durable state; in
    every other run it is run state, as it has always been. Calls only an
    instance run has (``get_entry``, ``entries``, ``history``,
    ``starting_version``, ``version=`` and ``expect_version=``) raise
    ``AgentInstancesUnavailableError(reason="not_an_instance")`` elsewhere.
    """

    def __init__(
        self,
        state_adapter: EntityStateAdapter,
        scope: str,
        scope_id: str,
        *,
        _durable_context: Any = None,
    ):
        """
        Initialize state manager.

        Args:
            state_adapter: Entity state adapter for platform communication
            scope: State scope ("run", "session", "user", "global")
            scope_id: Scope identifier (run_id, session_id, user_id)
            _durable_context: The context of a run the runtime stamped
                durable, whose ``ctx.state`` is the instance's durable state.
                Set only by the agent context.
        """
        self._scope = scope
        self._scope_id = scope_id
        self._run: Optional[_RunState] = None
        self._instance: Optional[_InstanceState] = None
        if _durable_context is not None:
            self._instance = _InstanceState(_durable_context)
        else:
            self._run = _RunState(state_adapter, scope, scope_id)

    def _run_only(self, **instance_only: Any) -> _RunState:
        if any(value is not None for value in instance_only.values()):
            raise _not_an_instance()
        assert self._run is not None
        return self._run

    async def get(self, key: str, default: Any = None, *, version: Optional[int] = None) -> Any:
        """
        Get state value by key.

        Args:
            key: State key
            default: Default value if key doesn't exist
            version: A state version to read at. Not available yet: only the
                current value can be read.

        Returns:
            State value or default

        Example:
            phase = await ctx.state.get("phase", "init")
            count = await ctx.state.get("iteration_count", 0)
        """
        if self._instance is None:
            return await self._run_only(version=version).get(key, default)
        if version is not None:
            raise _versions_not_readable()
        entry = await self._instance.get_entry(key)
        return default if entry is None else entry.value

    async def get_entry(self, key: str, *, version: Optional[int] = None) -> Optional[StateEntry]:
        """The value with its value version and label, or ``None`` when the
        key has no value. Instance runs only."""
        if self._instance is None:
            raise _not_an_instance()
        if version is not None:
            raise _versions_not_readable()
        return await self._instance.get_entry(key)

    async def set(
        self,
        key: str,
        value: Any,
        *,
        ephemeral: bool = False,
        expect_version: Union[int, Literal["new"], None] = None,
    ) -> StateWrite:
        """
        Set state value by key.

        Args:
            key: State key
            value: State value (must be JSON-serializable)
            ephemeral: Keep the value for the current run only. Outside an
                instance run every value is run state, so it changes nothing.
            expect_version: The value version you read, or ``"new"`` to
                create the key only if it has no value. Instance runs only.

        Returns:
            Where the value landed, with its new value version (``None`` for
            an ephemeral value or outside an instance run).

        Example:
            await ctx.state.set("phase", "research")
            await ctx.state.set("agents_completed", ["researcher", "writer"])
        """
        if self._instance is None:
            await self._run_only(expect_version=expect_version).set(key, value)
            return StateWrite(key=key, version=None)
        return await self._instance.set(
            key, value, ephemeral=ephemeral, expect_version=expect_version
        )

    async def delete(self, key: str, *, expect_version: Optional[int] = None) -> None:
        """
        Delete state key.

        Args:
            key: State key to delete
            expect_version: The value version you read. Instance runs only.

        Example:
            await ctx.state.delete("temp_data")
        """
        if self._instance is None:
            await self._run_only(expect_version=expect_version).delete(key)
            return
        await self._instance.delete(key, expect_version=expect_version)

    async def edit(
        self, key: str, old_text: str, new_text: str, *, expect_version: Optional[int] = None
    ) -> StateWrite:
        """Replace the one exact occurrence of ``old_text`` in a text value.

        Raises ``StateRefusedError`` when it occurs zero times or more than
        once, when the key has no value, or when the value isn't text.
        """
        _text("old_text", old_text)
        _text("new_text", new_text)
        if self._instance is None:
            await self._run_only(expect_version=expect_version).edit(key, old_text, new_text)
            return StateWrite(key=key, version=None)
        return await self._instance.edit(key, old_text, new_text, expect_version=expect_version)

    async def append(self, key: str, text: str) -> StateWrite:
        """Add ``text`` to the end of a text value, creating it if it has none."""
        _text("text", text)
        if self._instance is None:
            await self._run_only().append(key, text)
            return StateWrite(key=key, version=None)
        return await self._instance.append(key, text)

    async def clear(self) -> None:
        """
        Clear all state keys. In an instance run, only the run's ephemeral
        values: durable values are removed only by ``delete``.

        Example:
            await ctx.state.clear()
        """
        if self._instance is None:
            await self._run_only().clear()
            return
        await self._instance.clear()

    async def keys(self, prefix: str = "", *, version: Optional[int] = None) -> list:
        """
        Get list of all state keys, or those under ``prefix``.

        Returns:
            List of state keys

        Example:
            all_keys = await ctx.state.keys()
        """
        _text("prefix", prefix)
        if self._instance is None:
            keys = await self._run_only(version=version).keys()
            return [key for key in keys if key.startswith(prefix)]
        if version is not None:
            raise _versions_not_readable()
        return await self._instance.keys(prefix)

    async def entries(
        self, prefix: str = "", *, version: Optional[int] = None
    ) -> List[StateKeyInfo]:
        """Every key under ``prefix`` with its size, value version and label.
        Instance runs only."""
        _text("prefix", prefix)
        if self._instance is None:
            raise _not_an_instance()
        if version is not None:
            raise _versions_not_readable()
        return await self._instance.entries(prefix)

    async def history(
        self,
        key: Optional[str] = None,
        *,
        run: Optional[str] = None,
        limit: int = 50,
        before: Optional[int] = None,
    ) -> List[StateVersion]:
        """The instance's change log, newest first: every committed durable
        change, or only those to ``key``, or only those run ``run`` made.
        Instance runs only."""
        if self._instance is None:
            raise _not_an_instance()
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be a positive int, got {limit!r}")
        return await self._instance.history(key, run, limit, before)

    @property
    def starting_version(self) -> int:
        """The state version in the run's starting point, the same on every
        attempt. Known once the run has read ``ctx.state``. Instance runs
        only."""
        if self._instance is None:
            raise _not_an_instance()
        return self._instance.starting_version


class SessionContext:
    """
    Session context with state property.

    Provides access to session-scoped state that persists across
    multiple turns in a conversation.

    Example:
        await ctx.session.state.set("context", {"topic": "AI"})
        context = await ctx.session.state.get("context")
    """

    def __init__(self, state_adapter: EntityStateAdapter, session_id: str):
        """
        Initialize session context.

        Args:
            state_adapter: Entity state adapter
            session_id: Session identifier
        """
        self._state_adapter = state_adapter
        self._session_id = session_id
        self._state_manager: Optional[StateManager] = None

    @property
    def state(self) -> StateManager:
        """Get session-scoped state manager."""
        if not self._state_manager:
            self._state_manager = StateManager(
                state_adapter=self._state_adapter,
                scope="session",
                scope_id=self._session_id,
            )
        return self._state_manager


class UserContext:
    """
    User context with state property.

    Provides access to user-scoped state that persists across
    all sessions for a specific user.

    Example:
        await ctx.user.state.set("theme", "dark")
        theme = await ctx.user.state.get("theme", "light")
    """

    def __init__(self, state_adapter: EntityStateAdapter, user_id: str):
        """
        Initialize user context.

        Args:
            state_adapter: Entity state adapter
            user_id: User identifier
        """
        self._state_adapter = state_adapter
        self._user_id = user_id
        self._state_manager: Optional[StateManager] = None

    @property
    def state(self) -> StateManager:
        """Get user-scoped state manager."""
        if not self._state_manager:
            self._state_manager = StateManager(
                state_adapter=self._state_adapter,
                scope="user",
                scope_id=self._user_id,
            )
        return self._state_manager
