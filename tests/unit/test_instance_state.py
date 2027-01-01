"""ctx.state in a keyed agent's instance run: the instance's durable state.

The runtime behind the native worker is ``FakeStateEngine`` (conftest),
which decides each change as the runtime's fold does. A new context with
the same run id is a later attempt of the run.
"""

import asyncio
import base64
import inspect
import json
import threading
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from agnt5._core import InstanceStateError

from agnt5 import Agent, Context, tool
from agnt5.activation import (
    ActivationClient,
    ActivationCompletionReceipt,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationKind,
    ActivationRecoveryPolicy,
    activation_id,
    activation_request_from_context,
)
from agnt5.agent import AgentRegistry
from agnt5.agent.instance_tools import current_instance_turn, enter_instance_turn
from agnt5.events import Completed, ComponentType
from agnt5.exceptions import (
    ActivationError,
    ActivationErrorCode,
    AgentInstanceError,
    AgentInstancesUnavailableError,
    AgentStateError,
    StateConflictError,
    StateError,
    StateExpiredError,
    StateRefusedError,
    TimerNotFoundError,
)
from agnt5.lm import GenerateRequest, GenerateResponse, LanguageModel, TokenUsage
from agnt5.state import StateEntry, StateKeyInfo, StateManager, StateVersion, StateWrite
from agnt5.tool import ToolRegistry

RUN_ID = "61676e35-0100-8000-8000-0000000000a1"


@pytest.fixture(autouse=True)
def _clear_registries():
    ToolRegistry.clear()
    AgentRegistry.clear()
    yield
    ToolRegistry.clear()
    AgentRegistry.clear()


class ScriptedModel(LanguageModel):
    """Answers each call from a script of tool calls, then with text."""

    def __init__(self, tool_calls=None):
        self.tool_calls = list(tool_calls or [])
        self.requests: list[GenerateRequest] = []

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        self.requests.append(request)
        calls = self.tool_calls.pop(0) if self.tool_calls else None
        return GenerateResponse(
            text="done" if calls is None else "",
            tool_calls=calls,
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )

    async def stream(self, request: GenerateRequest):  # pragma: no cover - generate is used
        raise NotImplementedError
        yield


def call(call_id: str, name: str, **arguments) -> dict:
    return {"id": call_id, "name": name, "arguments": json.dumps(arguments)}


# -- Outside an instance run ---------------------------------------------------


async def test_instance_only_calls_raise_not_an_instance_outside_one(instance_context):
    ctx = instance_context(stamped=False)
    await ctx.state.set("notes", "kept as run state")

    calls = [
        lambda: ctx.state.get_entry("notes"),
        lambda: ctx.state.entries(),
        lambda: ctx.state.history(),
        lambda: ctx.state.get("notes", version=1),
        lambda: ctx.state.keys(version=1),
        lambda: ctx.state.set("notes", "x", expect_version=1),
        lambda: ctx.state.delete("notes", expect_version=1),
        lambda: ctx.state.edit("notes", "run", "RUN", expect_version=1),
    ]
    for make in calls:
        with pytest.raises(AgentInstancesUnavailableError) as raised:
            await make()
        assert raised.value.reason == "not_an_instance"
        assert "version" in str(raised.value)
    with pytest.raises(AgentInstancesUnavailableError) as raised:
        ctx.state.starting_version
    assert raised.value.reason == "not_an_instance"

    # Run state is unchanged by the refused calls.
    assert await ctx.state.get("notes") == "kept as run state"


async def test_a_version_to_read_at_is_refused_in_an_instance_run_too(instance_context):
    # Readable versions aren't shipped: no old value can be read yet.
    ctx = instance_context()
    with pytest.raises(AgentInstancesUnavailableError) as raised:
        await ctx.state.get("notes", version=0)
    assert raised.value.reason == "not_an_instance"


async def test_ephemeral_outside_an_instance_run_changes_nothing(instance_context, state_engine):
    ctx = instance_context(stamped=False)

    written = await ctx.state.set("scratch", {"step": 1}, ephemeral=True)
    await ctx.state.set("plain", {"step": 1})

    assert written == StateWrite(key="scratch", version=None)
    assert await ctx.state.get("scratch") == {"step": 1}
    assert sorted(await ctx.state.keys()) == ["plain", "scratch"]
    # Run state never reaches the instance.
    assert state_engine.changes == []


async def test_edit_and_append_change_run_state_outside_an_instance_run(instance_context):
    ctx = instance_context(stamped=False)

    assert await ctx.state.append("threads/T1/notes", "one\n") == StateWrite(
        key="threads/T1/notes", version=None
    )
    await ctx.state.append("threads/T1/notes", "two\n")
    await ctx.state.edit("threads/T1/notes", "one", "first")

    assert await ctx.state.get("threads/T1/notes") == "first\ntwo\n"
    assert await ctx.state.keys("threads/") == ["threads/T1/notes"]
    with pytest.raises(StateRefusedError) as raised:
        await ctx.state.edit("threads/T1/notes", "missing", "x")
    assert raised.value.reason == "text_not_found"


# -- Reading and writing in an instance run ------------------------------------


async def test_durable_state_adds_nothing_to_the_model_request(instance_context):
    async def run(stamped: bool) -> GenerateRequest:
        ToolRegistry.clear()
        AgentRegistry.clear()

        @tool
        async def lookup(ctx: Context, order_id: str) -> str:
            """Look up an order."""
            return order_id

        model = ScriptedModel()
        agent = Agent(name="support", model=model, instructions="Help.", tools=[lookup])
        await agent.run("hello", context=instance_context(stamped=stamped))
        return model.requests[0]

    durable, plain = await run(True), await run(False)

    assert [t.name for t in durable.tools] == [t.name for t in plain.tools] == ["lookup"]
    assert durable.system_prompt == plain.system_prompt
    assert [m.content for m in durable.messages] == [m.content for m in plain.messages]
    assert durable.config == plain.config


async def test_ctx_state_names_no_instance():
    instance_words = {"instance", "instance_key", "agent", "agent_name", "user", "user_id"}
    for name, member in inspect.getmembers(StateManager, inspect.isfunction):
        if name.startswith("_"):
            continue
        parameters = set(inspect.signature(member).parameters)
        assert not parameters & instance_words, name


async def test_a_state_change_leaves_memory_unchanged(instance_context, state_engine):
    class Untouched:
        """The entity-state adapter that backs ctx.memory and run state."""

        def __getattr__(self, name):
            raise AssertionError(f"durable state used the entity-state adapter: {name}")

    ctx = instance_context()
    ctx._state_adapter = Untouched()

    await ctx.state.set("notes", "durable")
    await ctx.state.append("log", "a")
    await ctx.state.delete("notes")

    assert state_engine.value("log") == "a"


# -- Conflicts, refusals and values JSON can't carry ---------------------------


async def test_get_entry_returns_value_version_and_label(instance_context, state_engine):
    state_engine.api_set("preferences", "short answers")
    ctx = instance_context()
    await ctx.state.set("notes", ["a"])
    await ctx.state.set("scratch", 1, ephemeral=True)

    assert await ctx.state.get_entry("preferences") == StateEntry(
        key="preferences",
        value="short answers",
        version=1,
        label="trusted",
        ephemeral=False,
        named_key=None,
    )
    notes = await ctx.state.get_entry("notes")
    assert (notes.value, notes.version, notes.label, notes.ephemeral) == (
        ["a"],
        2,
        "unknown",
        False,
    )
    scratch = await ctx.state.get_entry("scratch")
    assert (scratch.version, scratch.ephemeral) == (None, True)
    assert await ctx.state.entries() == [
        StateKeyInfo(key="notes", size=5, version=2, label="unknown", ephemeral=False),
        StateKeyInfo(key="preferences", size=15, version=1, label="trusted", ephemeral=False),
        StateKeyInfo(key="scratch", size=1, version=None, label="unknown", ephemeral=True),
    ]


async def test_a_missing_key_returns_the_default(instance_context):
    ctx = instance_context()

    assert await ctx.state.get("missing") is None
    assert await ctx.state.get("missing", {"empty": True}) == {"empty": True}
    assert await ctx.state.get_entry("missing") is None


async def test_values_round_trip_as_json(instance_context):
    ctx = instance_context()
    values = {
        "text": "héllo ✓",
        "number": 3,
        "real": 2.5,
        "flag": False,
        "nothing": None,
        "list": [1, "two", {"three": 3}],
        "tuple": (1, 2),
    }
    for key, value in values.items():
        await ctx.state.set(key, value)

    later = instance_context()  # read fresh, as a later attempt would
    for key, value in values.items():
        expected = list(value) if isinstance(value, tuple) else value
        assert await later.state.get(key) == expected


async def test_a_write_returns_its_key_and_value_version(instance_context):
    ctx = instance_context()

    assert await ctx.state.set("notes", "one") == StateWrite(key="notes", version=1)
    assert await ctx.state.set("notes", "two") == StateWrite(key="notes", version=2)
    assert await ctx.state.append("notes", "!") == StateWrite(key="notes", version=3)
    assert await ctx.state.edit("notes", "two", "2") == StateWrite(key="notes", version=4)
    assert await ctx.state.set("scratch", 1, ephemeral=True) == StateWrite(
        key="scratch", version=None
    )
    assert await ctx.state.get("notes") == "2!"


# -- Keys under a prefix -------------------------------------------------------


async def test_conflict_and_refusal_raise_their_own_types_with_reasons(
    instance_context, state_engine
):
    ctx = instance_context()
    await ctx.state.set("notes", "draft")

    with pytest.raises(StateConflictError) as stale:
        await ctx.state.set("notes", "x", expect_version=7)
    assert (stale.value.reason, stale.value.key, stale.value.current_version) == (
        "stale_version",
        "notes",
        1,
    )
    with pytest.raises(StateConflictError) as exists:
        await ctx.state.set("notes", "x", expect_version="new")
    assert exists.value.reason == "exists"

    with pytest.raises(StateRefusedError) as not_found:
        await ctx.state.edit("notes", "final", "x")
    assert (not_found.value.reason, not_found.value.key, not_found.value.limit) == (
        "text_not_found",
        "notes",
        None,
    )
    with pytest.raises(StateRefusedError) as too_big:
        await ctx.state.set("big", "x" * (64 * 1024))
    assert (too_big.value.reason, too_big.value.limit) == ("value_limit", "value_limit")
    with pytest.raises(StateRefusedError) as bad_key:
        await ctx.state.set("not a key!", 1)
    assert bad_key.value.reason == "key_rule"
    with pytest.raises(StateRefusedError) as kind:
        await ctx.state.set("notes", "x", ephemeral=True)
    assert kind.value.reason == "kind_durable"

    for error in (stale.value, exists.value, not_found.value, too_big.value, bad_key.value):
        assert isinstance(error, AgentStateError)
        assert isinstance(error, StateError)
    # Only the first set committed; the refused ones changed nothing.
    assert state_engine.state_version == 1


async def test_state_conflict_error_is_still_caught_as_before(instance_context):
    ctx = instance_context()
    await ctx.state.set("notes", "draft")

    caught = None
    try:
        await ctx.state.set("notes", "x", expect_version=9)
    except RuntimeError as error:  # how earlier releases' callers catch it
        caught = error
    assert isinstance(caught, StateConflictError)

    assert issubclass(StateConflictError, AgentStateError)
    assert issubclass(StateConflictError, StateError)
    assert issubclass(StateConflictError, RuntimeError)
    # The run-state path still builds it as it always has.
    legacy = StateConflictError("stale", entity_type="state", entity_key="kv", expected_version=3)
    assert legacy.expected_version == 3
    assert legacy.reason == "stale_version"


async def test_a_value_json_cant_carry_is_refused(instance_context, state_engine):
    ctx = instance_context()

    for value in (object(), float("nan"), {1j: "complex key"}):
        with pytest.raises(StateRefusedError) as raised:
            await ctx.state.set("notes", value)
        assert (raised.value.reason, raised.value.key) == ("not_json", "notes")
    assert state_engine.changes == []


async def test_clear_removes_only_ephemeral(instance_context, state_engine):
    ctx = instance_context()
    await ctx.state.set("notes", "kept")
    await ctx.state.set("scratch", "gone", ephemeral=True)
    version = state_engine.state_version

    await ctx.state.clear()

    assert await ctx.state.get("scratch") is None
    assert await ctx.state.get("notes") == "kept"
    assert state_engine.state_version == version
    assert state_engine.changes[-1]["op"] == "clear_ephemeral"


async def test_keys_under_a_prefix_once(instance_context):
    ctx = instance_context()
    await ctx.state.set("threads/T1/notes", "a")
    await ctx.state.set("threads/T2/notes", "b")
    await ctx.state.set("threads/T3/scratch", "c", ephemeral=True)
    await ctx.state.set("orders/1", {"refund": "r1"})

    assert await ctx.state.keys("threads/") == [
        "threads/T1/notes",
        "threads/T2/notes",
        "threads/T3/scratch",
    ]
    assert len(await ctx.state.keys()) == 4


# -- Changes the model proposed ------------------------------------------------


async def test_a_change_inside_a_model_tool_call_is_model_proposed(instance_context, state_engine):
    @tool
    async def helper(ctx: Context) -> str:
        """Called by the note tool's own code."""
        await ctx.state.set("nested", True)
        return "ok"

    @tool
    async def note(ctx: Context, text: str) -> str:
        """Keep a note."""
        await ctx.state.set("notes", text)
        # A task the tool starts, and a tool its code calls, are inside it too.
        await asyncio.gather(asyncio.create_task(ctx.state.append("log", text)))
        await helper.invoke(ctx)
        return "noted"

    model = ScriptedModel([[call("call_1", "note", text="hi")]])
    agent = Agent(name="support", model=model, instructions="Help.", tools=[note, helper])
    await agent.run("remember hi", context=instance_context())

    changes = state_engine.changes
    assert [change["key"] for change in changes] == ["notes", "log", "nested"]
    assert all(change["model_proposed"] is True for change in changes)
    assert all(change["tool_step"].endswith("tool:note:call_1") for change in changes)
    assert all(entry["model_proposed"] for entry in state_engine.log)


async def test_handler_code_is_not(instance_context, state_engine):
    @tool
    async def note(ctx: Context, text: str) -> str:
        """Keep a note."""
        await ctx.state.set("notes", text)
        return "noted"

    ctx = instance_context()
    await ctx.state.set("handler", 1)
    await note.invoke(ctx, text="from code")

    assert [change["model_proposed"] for change in state_engine.changes] == [False, False]
    assert [change["tool_step"] for change in state_engine.changes] == [None, None]
    history = await ctx.state.history()
    assert [version.model_proposed for version in history] == [False, False]


# -- Step keys that don't depend on scheduling ---------------------------------


async def test_a_loop_of_sets_makes_one_version_each_and_history_lists_them(
    instance_context, state_engine
):
    ctx = instance_context()
    for count in range(3):
        await ctx.state.set("counter", count)

    history = await ctx.state.history("counter")
    assert [version.number for version in history] == [3, 2, 1]
    assert all(version.keys == ("counter",) for version in history)
    assert all(isinstance(version, StateVersion) for version in history)
    assert history[0].created_at.tzinfo == timezone.utc
    assert isinstance(history[0].created_at, datetime)
    assert history[0].actor.startswith(f"run:{RUN_ID}/")

    # A later attempt of the run that makes the same calls creates nothing.
    later = instance_context()
    for count in range(3):
        await later.state.set("counter", count)
    assert state_engine.state_version == 3
    steps = [change["step_key"] for change in state_engine.changes]
    assert steps[:3] == steps[3:]
    assert len(set(steps[:3])) == 3


async def test_gathered_writes_replay_in_any_order_with_no_new_change(
    instance_context, state_engine
):
    async def attempt(first: str) -> list[tuple[str, str]]:
        ctx = instance_context()
        turn = {"a": asyncio.Event(), "b": asyncio.Event()}

        async def task(name: str, other: str) -> None:
            await turn[name].wait()
            await ctx.state.set(name, name.upper())
            await ctx.state.set("shared", f"from {name}")
            turn[other].set()

        turn[first].set()
        start = len(state_engine.changes)
        await asyncio.gather(task("a", "b"), task("b", "a"))
        return [(c["key"], c["step_key"]) for c in state_engine.changes[start:]]

    first = await attempt("a")
    version = state_engine.state_version
    second = await attempt("b")

    assert [key for key, _ in first] == ["a", "shared", "b", "shared"]
    assert [key for key, _ in second] == ["b", "shared", "a", "shared"]
    assert sorted(first) == sorted(second)
    assert state_engine.state_version == version == 4


# -- Kept reads ----------------------------------------------------------------


def durable_activation_metadata() -> dict:
    return {
        "durable_activation_v1": "true",
        "activation_artifact_sha256": base64.b64encode(b"a" * 32).decode(),
        "activation_definition_version": "v1",
    }


class RecordingTransport:
    """Executes every activation, and notes each begin in ``order``."""

    def __init__(self, order: list):
        self.order = order

    async def begin(self, request):
        self.order.append(("begin", request.stable_key))
        return ActivationDecision(
            kind=ActivationDecisionKind.EXECUTE,
            activation_id=activation_id(
                request.project_id,
                request.run_id,
                request.parent_activation_id,
                request.kind,
                request.stable_key,
            ),
            attempt=1,
            accepted_journal_offset=1,
            fence_token=b"fence",
        )

    async def complete(self, **request):
        return ActivationCompletionReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=2,
        )


async def test_reads_are_kept_with_the_next_change_or_before_the_next_activation(
    instance_context, state_engine
):
    order: list = []
    ctx = instance_context(**durable_activation_metadata())
    ctx._activation_client = ActivationClient(RecordingTransport(order))
    original_keep = state_engine.keep_instance_state_reads_async

    async def keep(run_id, metadata, reads):
        order.append(("keep", [read_id for read_id, _ in reads]))
        return await original_keep(run_id, metadata, reads)

    ctx._worker.keep_instance_state_reads_async = keep

    # A read is carried by the change that follows it.
    await ctx.state.get("notes")
    await ctx.state.set("notes", "one")
    assert state_engine.reads[0]["read_id"] == "state:get:notes:0"
    assert state_engine.changes[0]["reads"] == ["state:get:notes:0"]
    assert state_engine.keeps == []

    # Reads followed by an activation are kept, in one call, before it begins.
    await ctx.state.get("notes")
    await ctx.state.keys("threads/")
    await ctx.state.entries()
    request = activation_request_from_context(
        ctx,
        kind=ActivationKind.STEP,
        stable_key="step:lookup:0",
        input_value={},
        recovery_policy=ActivationRecoveryPolicy.IDEMPOTENT_RETRY,
        display_name="lookup",
        input_data={},
    )

    async def step():
        return "looked up"

    await ctx._activation_client.run(
        request,
        step,
        encode_output=lambda value: json.dumps(value).encode(),
        decode_output=json.loads,
        latency_ms=lambda: 0,
    )
    assert order == [
        ("keep", ["state:get:notes:1", "state:keys:threads/:0", "state:entries::0"]),
        ("begin", "step:lookup:0"),
    ]
    # Each read waits for the run's own change.
    assert state_engine.reads[1]["min_offset"] == 1

    # Reads followed by the run's end are kept before its terminal record.
    await ctx.state.get("notes")
    await ctx.emit_async(
        Completed(
            name="support",
            correlation_id="run",
            parent_correlation_id="",
            component_type=ComponentType.RUN,
            output_data={},
        )
    )
    assert order[-1] == ("keep", ["state:get:notes:2"])


async def test_a_read_not_yet_kept_is_read_afresh(instance_context, state_engine):
    state_engine.api_set("notes", "v1")

    first = instance_context()
    assert await first.state.get("notes") == "v1"
    # The attempt ends before anything durable follows the read.
    state_engine.api_set("notes", "v2")
    assert await instance_context().state.get("notes") == "v2"

    # A read kept with a change answers every later attempt the same.
    kept = instance_context()
    assert await kept.state.get("notes") == "v2"
    await kept.state.set("seen", True)
    state_engine.api_set("notes", "v3")
    later = instance_context()
    assert await later.state.get("notes") == "v2"
    assert state_engine.reads[-1]["read_id"] == "state:get:notes:0"


async def test_starting_version_is_the_same_on_every_attempt(instance_context, state_engine):
    state_engine.api_set("notes", "before the run")
    state_engine.api_set("orders/1", {"refund": "r1"})
    state_engine.run(RUN_ID)  # the run starts at version 2

    first = instance_context()
    await first.state.get("notes")
    assert first.state.starting_version == 2
    await first.state.set("notes", "changed by the run")
    state_engine.api_set("preferences", "terse")

    retry = instance_context()
    await retry.state.keys()
    assert retry.state.starting_version == 2
    assert state_engine.state_version == 4


async def test_a_timer_call_keeps_the_runs_reads_before_it(instance_context, state_engine):
    order: list = []
    ctx = instance_context()
    original_keep = state_engine.keep_instance_state_reads_async

    async def keep(run_id, metadata, reads):
        order.append(("keep", [read_id for read_id, _ in reads]))
        return await original_keep(run_id, metadata, reads)

    async def set_timer(run_id, metadata, key, delay_ms, content, step_key, thread_id):
        order.append(("set_timer", key))
        return SimpleNamespace(
            timer_id="timer-1",
            key=key,
            state="pending",
            due_at_ns=0,
            thread_id=thread_id,
            content=content,
            set_at_ns=0,
            set_by_run_id=run_id,
            event_id=None,
            taken_by_run_id=None,
        )

    async def cancel_timer(run_id, metadata, key, step_key):
        order.append(("cancel_timer", key))
        return SimpleNamespace(outcome="not_found", timer=None)

    ctx._worker.keep_instance_state_reads_async = keep
    ctx._worker.set_instance_timer_async = set_timer
    ctx._worker.cancel_instance_timer_async = cancel_timer
    token = enter_instance_turn(RUN_ID, "thread-1")
    try:
        await ctx.state.get("notes")
        await ctx.timers.set(timedelta(minutes=5), "check in", key="check-in")
        await ctx.state.keys()
        with pytest.raises(TimerNotFoundError):
            await ctx.timers.cancel("check-in")
    finally:
        current_instance_turn.reset(token)

    assert order == [
        ("keep", ["state:get:notes:0"]),
        ("set_timer", "check-in"),
        ("keep", ["state:keys::0"]),
        ("cancel_timer", "check-in"),
    ]


async def test_a_timer_isnt_set_when_the_reads_before_it_cant_be_kept(
    instance_context, state_engine
):
    ctx = instance_context()
    set_calls: list = []

    async def keep(run_id, metadata, reads):
        raise InstanceStateError("SERVICE_UNAVAILABLE", "the engine is unavailable", True)

    async def set_timer(*args):  # pragma: no cover - must not be reached
        set_calls.append(args)

    ctx._worker.keep_instance_state_reads_async = keep
    ctx._worker.set_instance_timer_async = set_timer
    token = enter_instance_turn(RUN_ID, "thread-1")
    try:
        await ctx.state.get("notes")
        with pytest.raises(AgentInstanceError) as raised:
            await ctx.timers.set(timedelta(minutes=5), "check in", key="check-in")
    finally:
        current_instance_turn.reset(token)

    assert raised.value.retryable is True
    assert set_calls == []
    # The read is still pending, so the next change carries it.
    await ctx.state.set("seen", True)
    assert state_engine.changes[-1]["reads"] == ["state:get:notes:0"]


async def test_agents_run_together_keep_their_reads_together(instance_context, state_engine):
    """Each works on a copy of the context, made before any of them reads."""
    from agnt5.state import keep_pending_reads

    ctx = instance_context()
    copies = [ctx._for_nested_agent() for _ in range(2)]
    for copy, key in zip(copies, ("notes", "plan"), strict=True):
        await copy.state.get(key)

    kept = []

    async def keep(run_id, metadata, reads):
        kept.extend(read_id for read_id, _ in reads)
        return 0

    ctx._worker.keep_instance_state_reads_async = keep
    await keep_pending_reads(RUN_ID)
    assert kept == ["state:get:notes:0", "state:get:plan:0"]


async def test_a_keep_waits_for_another_tasks_keep_still_in_flight(instance_context, state_engine):
    # Two gathered tasks: one keeps the run's reads and is still waiting for
    # the runtime when the other reaches its own activation. The second must
    # not go on until the first keep is in the journal.
    from agnt5.state import keep_pending_reads

    ctx = instance_context()
    original_keep = state_engine.keep_instance_state_reads_async
    release = asyncio.Event()
    entered = asyncio.Event()
    order: list = []

    async def keep(run_id, metadata, reads):
        entered.set()
        await release.wait()
        order.append(("kept", [read_id for read_id, _ in reads]))
        return await original_keep(run_id, metadata, reads)

    ctx._worker.keep_instance_state_reads_async = keep
    await ctx.state.get("notes")

    first = asyncio.ensure_future(keep_pending_reads(RUN_ID))
    await entered.wait()

    async def second_activation() -> None:
        await keep_pending_reads(RUN_ID)
        order.append(("second activation", None))

    second = asyncio.ensure_future(second_activation())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert order == []
    release.set()
    await asyncio.gather(first, second)
    assert order == [("kept", ["state:get:notes:0"]), ("second activation", None)]


async def test_a_keep_waits_for_a_change_still_carrying_the_reads(instance_context, state_engine):
    from agnt5.state import keep_pending_reads

    ctx = instance_context()
    original_change = state_engine.change_instance_state_async
    release = asyncio.Event()
    entered = asyncio.Event()
    order: list = []

    async def change(*args, **kwargs):
        entered.set()
        await release.wait()
        order.append(("change", kwargs.get("reads") and [i for i, _ in kwargs["reads"]]))
        return await original_change(*args, **kwargs)

    ctx._worker.change_instance_state_async = change
    await ctx.state.get("notes")
    setting = asyncio.ensure_future(ctx.state.set("notes", "one"))
    await entered.wait()

    async def activation() -> None:
        await keep_pending_reads(RUN_ID)
        order.append(("activation", None))

    other = asyncio.ensure_future(activation())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert order == []
    release.set()
    await asyncio.gather(setting, other)
    assert order == [("change", ["state:get:notes:0"]), ("activation", None)]


async def test_a_keep_waits_for_a_change_made_in_another_event_loop(instance_context, state_engine):
    """A plain ``def`` tool runs in a thread, where it can start its own loop."""
    from agnt5.state import keep_pending_reads

    ctx = instance_context()
    original_change = state_engine.change_instance_state_async
    entered, release = threading.Event(), threading.Event()
    order: list = []

    async def change(*args, **kwargs):
        entered.set()
        while not release.is_set():
            await asyncio.sleep(0.01)
        order.append("change")
        return await original_change(*args, **kwargs)

    ctx._worker.change_instance_state_async = change
    await ctx.state.get("notes")

    def in_a_loop_of_its_own():
        asyncio.run(ctx.state.set("notes", "one"))

    thread = threading.Thread(target=in_a_loop_of_its_own)
    thread.start()
    while not entered.is_set():
        await asyncio.sleep(0.01)
    threading.Timer(0.1, release.set).start()
    # Nothing else runs in this loop, so only the change itself can wake it.
    began = time.monotonic()
    async with asyncio.timeout(5):
        await keep_pending_reads(RUN_ID)
    order.append("kept")
    thread.join(5)
    assert order == ["change", "kept"]
    assert time.monotonic() - began < 4


async def test_reads_a_failed_keep_puts_back_are_kept_by_the_task_waiting_on_it(
    instance_context, state_engine
):
    from agnt5.state import keep_pending_reads

    ctx = instance_context()
    original_keep = state_engine.keep_instance_state_reads_async
    release = asyncio.Event()
    calls: list = []

    async def keep(run_id, metadata, reads):
        calls.append([read_id for read_id, _ in reads])
        if len(calls) == 1:
            await release.wait()
            raise InstanceStateError("SERVICE_UNAVAILABLE", "the engine is unavailable", True)
        return await original_keep(run_id, metadata, reads)

    ctx._worker.keep_instance_state_reads_async = keep
    await ctx.state.get("notes")
    first = asyncio.ensure_future(keep_pending_reads(RUN_ID))
    await asyncio.sleep(0)
    second = asyncio.ensure_future(keep_pending_reads(RUN_ID))
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(AgentInstanceError):
        await first
    await second
    assert calls == [["state:get:notes:0"], ["state:get:notes:0"]]


async def test_a_retried_set_of_the_same_object_in_another_key_order_keeps_its_step(
    instance_context, state_engine
):
    first = instance_context()
    await first.state.set("prefs", {"tone": "short", "lang": "en"})
    second = instance_context()
    await second.state.set("prefs", {"lang": "en", "tone": "short"})

    assert state_engine.changes[0]["step_key"] == state_engine.changes[1]["step_key"]
    assert state_engine.state_version == 1


# -- Native failures -----------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "retryable"),
    [
        ("SERVICE_UNAVAILABLE", True),
        ("CONNECTION_FAILED", True),
        ("EXECUTION_TIMEOUT", True),
        ("INTERNAL_ERROR", False),
        ("RESOURCE_EXHAUSTED", False),
    ],
)
async def test_an_outage_raises_agent_instance_error_with_its_retryable_flag(
    instance_context, code, retryable
):
    ctx = instance_context()

    async def failing(*_args, **_kwargs):
        raise InstanceStateError(code, "the runtime didn't answer", retryable)

    ctx._worker.read_instance_state_async = failing
    ctx._worker.change_instance_state_async = failing
    for attempt in (ctx.state.get("notes"), ctx.state.set("notes", "x")):
        with pytest.raises(AgentInstanceError) as raised:
            await attempt
        assert not isinstance(raised.value, StateError)
        assert (raised.value.code, raised.value.retryable) == (code, retryable)
        assert isinstance(raised.value.__cause__, InstanceStateError)


async def test_a_malformed_request_is_a_refusal_in_the_state_family(instance_context):
    ctx = instance_context()

    async def refused(*_args, **_kwargs):
        raise InstanceStateError("INVALID_INPUT", "kept reads are past the limit", False)

    ctx._worker.change_instance_state_async = refused
    with pytest.raises(AgentStateError) as raised:
        await ctx.state.set("notes", "x")
    assert (raised.value.reason, raised.value.code, raised.value.retryable) == (
        "invalid_input",
        "INVALID_INPUT",
        False,
    )


async def test_stale_authority_and_a_runtime_without_state_keep_their_errors(instance_context):
    ctx = instance_context()

    async def stale(*_args, **_kwargs):
        raise InstanceStateError("STALE_AUTHORITY", "the lease moved on", False)

    async def off(*_args, **_kwargs):
        raise InstanceStateError("INSTANCE_STATE_NOT_ENABLED", "off", False)

    ctx._worker.read_instance_state_async = stale
    with pytest.raises(ActivationError) as raised:
        await ctx.state.get("notes")
    assert raised.value.code is ActivationErrorCode.STALE_AUTHORITY

    ctx._worker.read_instance_state_async = off
    with pytest.raises(AgentInstancesUnavailableError) as unavailable:
        await ctx.state.get("notes")
    assert unavailable.value.reason == "unsupported_runtime"


def test_state_errors_carry_a_stable_code_and_are_not_retryable():
    errors = {
        AgentStateError("refused", reason="starting_version_unread"): "AGENT_STATE_ERROR",
        StateConflictError("stale", key="notes", current_version=2): "STATE_CONFLICT",
        StateRefusedError("refused", reason="key_rule", key="a b"): "STATE_REFUSED",
        StateExpiredError("expired", version=3): "STATE_EXPIRED",
    }
    for error, code in errors.items():
        assert (error.code, error.retryable) == (code, False)
    # The run-state path's old keyword arguments still build a conflict.
    legacy = StateConflictError("stale", entity_type="state", scope="run", expected_version=4)
    assert (legacy.code, legacy.expected_version, legacy.scope) == ("STATE_CONFLICT", 4, "run")


# -- The kept-reads batch limit ------------------------------------------------


async def test_kept_reads_are_counted_as_the_record_holds_them(instance_context, state_engine):
    # 12 reads of a 60 KiB value: about 720 KiB as sent, about 960 KiB in
    # base64, so a 13th would take the record past 1 MiB.
    state_engine.api_set("big", "x" * (60 * 1024))
    ctx = instance_context()

    for _ in range(13):
        await ctx.state.get("big")

    assert [len(batch) for batch in state_engine.keeps] == [12]


async def test_a_change_with_a_large_value_doesnt_carry_reads_past_the_limit(
    instance_context, state_engine
):
    # 12 reads take about 964 KiB in the record, so they fit on their own,
    # but not beside a 63 KiB value.
    state_engine.api_set("big", "x" * (60 * 1024))
    ctx = instance_context()
    for _ in range(12):
        await ctx.state.get("big")
    assert state_engine.keeps == []

    await ctx.state.set("other", "y" * (63 * 1024))

    # The reads were kept on their own, and the change carried none.
    assert [len(batch) for batch in state_engine.keeps] == [12]
    assert state_engine.changes[-1]["reads"] == []
