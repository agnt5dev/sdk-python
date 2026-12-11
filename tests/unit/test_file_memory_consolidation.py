"""Consolidation: the weekly cron, the near-limit timer, and the run they
start. The consolidation instructions' exact text is in the fixtures."""

import json
import logging

import pytest

from agnt5 import Agent, Context, tool
from agnt5.agent import AgentRegistry
from agnt5.agent.file_memory import FileMemory
from agnt5.agent.file_memory.config import Consolidation
from agnt5.agent.file_memory.consolidation import (
    BOOKKEEPING_KEY,
    CRON_KEY,
    NEAR_LIMIT_BYTES,
    REARM_GROWTH_BYTES,
    TIMER_KEY,
)
from agnt5.tool import ToolRegistry

CONTENT_CRON = {"message": "Consolidate memory.", "key": CRON_KEY}
CONTENT_TIMER = {"message": "Consolidate memory.", "key": TIMER_KEY}


@pytest.fixture(autouse=True)
def _clear_registries():
    ToolRegistry.clear()
    AgentRegistry.clear()
    yield
    ToolRegistry.clear()
    AgentRegistry.clear()


def support(model, **memory_options) -> Agent:
    @tool
    async def lookup(ctx: Context, order_id: str) -> str:
        """Look up an order."""
        return order_id

    return Agent(
        name="support",
        model=model,
        instructions="You help Acme's customers.",
        tools=[lookup],
        per="user",
        memory=FileMemory(**memory_options),
    )


def cron_item(occurrence="2026-12-13T03:00:00Z"):
    return {
        "item_id": f"cron-{occurrence}",
        "conversation_id": f"cron:{CRON_KEY}:{occurrence}",
        "channel": "cron",
        "content": dict(CONTENT_CRON),
    }


def timer_item():
    return {
        "item_id": "timer-1",
        "conversation_id": "thread-1",
        "channel": "followup",
        "content": dict(CONTENT_TIMER),
    }


def fill(state_engine, total_bytes: int) -> None:
    """Durable values of about ``total_bytes`` in all, as JSON."""
    chunk = 60_000
    count = 0
    while total_bytes > 0:
        size = min(chunk, total_bytes)
        state_engine.api_set(f"orders/bulk-{count}", "x" * max(size - 2, 0))
        total_bytes -= size
        count += 1


def run_number(n: int) -> str:
    return f"61676e35-0100-8000-8000-0000000001{n:02d}"


# -- the cron ------------------------------------------------------------------


async def test_a_run_sets_the_cron_once(scripted_model, instance_turn, schedules):
    with instance_turn(run_id=run_number(1)) as ctx:
        await support(scripted_model()).run("hello", context=ctx)
    assert [call for call in schedules.calls if call[0] == "cron_set"] == [
        ("cron_set", CRON_KEY, "0 3 * * 0", "UTC", CONTENT_CRON, None, "fire_once")
    ]

    AgentRegistry.clear()
    with instance_turn(run_id=run_number(2)) as ctx:
        await support(scripted_model()).run("hello again", context=ctx)
    assert len([call for call in schedules.calls if call[0] == "cron_set"]) == 1


async def test_a_changed_schedule_replaces_it(scripted_model, instance_turn, schedules):
    with instance_turn(run_id=run_number(1)) as ctx:
        await support(scripted_model()).run("hello", context=ctx)
    AgentRegistry.clear()
    with instance_turn(run_id=run_number(2)) as ctx:
        agent = support(
            scripted_model(),
            consolidation=Consolidation(cron="0 4 * * 1", timezone="Europe/Berlin"),
        )
        await agent.run("hello", context=ctx)

    cron = schedules.crons[CRON_KEY]
    assert (cron.cron, cron.timezone, cron.version) == ("0 4 * * 1", "Europe/Berlin", 2)


async def test_consolidation_none_cancels_it(scripted_model, instance_turn, schedules):
    with instance_turn(run_id=run_number(1)) as ctx:
        await support(scripted_model()).run("hello", context=ctx)
    AgentRegistry.clear()
    with instance_turn(run_id=run_number(2)) as ctx:
        await support(scripted_model(), consolidation=None).run("hello", context=ctx)

    assert CRON_KEY not in schedules.crons
    AgentRegistry.clear()
    with instance_turn(run_id=run_number(3)) as ctx:
        await support(scripted_model(), consolidation=None).run("hello", context=ctx)
    assert [call for call in schedules.calls if call[0] == "cron_cancel"] == [
        ("cron_cancel", CRON_KEY)
    ]


async def test_at_the_cron_limit_the_run_goes_on_and_logs(
    scripted_model, instance_turn, schedules, caplog
):
    from types import SimpleNamespace

    schedules.cron_answer = SimpleNamespace(
        outcome="limit_reached",
        cron=None,
        reason=None,
        limit=20,
        size_bytes=None,
        limit_bytes=None,
    )
    with caplog.at_level(logging.WARNING), instance_turn() as ctx:
        result = await support(scripted_model()).run("hello", context=ctx)

    assert result.output == "done"
    assert "consolidation couldn't be scheduled" in caplog.text
    assert "cron limit" in caplog.text


async def test_a_runtime_without_crons_goes_on(scripted_model, instance_turn):
    # The default fake worker offers no crons or timers.
    with instance_turn() as ctx:
        result = await support(scripted_model()).run("hello", context=ctx)
    assert result.output == "done"


# -- the near-limit timer --------------------------------------------------------


def timer_sets(schedules):
    return [call for call in schedules.calls if call[0] == "timer_set"]


async def test_past_the_mark_sets_the_timer(scripted_model, instance_turn, schedules, state_engine):
    fill(state_engine, NEAR_LIMIT_BYTES + 1_000)
    with instance_turn(thread_id="thread-7") as ctx:
        await support(scripted_model()).run("hello", context=ctx)

    assert timer_sets(schedules) == [("timer_set", TIMER_KEY, 0, CONTENT_TIMER, "thread-7")]


async def test_a_run_without_an_explicit_context_still_checks_the_mark(
    scripted_model, instance_turn, schedules, state_engine
):
    # The run finds its context as the current one, as code inside a worker
    # turn does when it calls run() with no context.
    from agnt5.context import _current_context, set_current_context

    fill(state_engine, NEAR_LIMIT_BYTES + 1_000)
    with instance_turn(thread_id="thread-7") as ctx:
        token = set_current_context(ctx)
        try:
            await support(scripted_model()).run("hello")
        finally:
            _current_context.reset(token)

    assert timer_sets(schedules) == [("timer_set", TIMER_KEY, 0, CONTENT_TIMER, "thread-7")]


async def test_a_child_agent_called_as_a_tool_leaves_the_parents_check(
    scripted_model, instance_turn, schedules, state_engine
):
    # A plain agent called through to_tool() shares the parent's context.
    # Its end mustn't take the parent's end-of-run check: here the parent
    # crosses the mark only after the child has answered.
    @tool
    async def note(ctx: Context, text: str) -> str:
        """Note something."""
        return text

    # A tool keeps the helper on the model's generate path, as the parent is.
    helper = Agent(name="helper", model=scripted_model(), instructions="Help.", tools=[note])

    @tool
    async def grow(ctx: Context) -> str:
        """Save a large note."""
        await ctx.state.set("memory/notes.md", "x" * 60_000)
        return "saved"

    calls = [
        [{"id": "c1", "name": "ask_helper", "arguments": json.dumps({"message": "hi"})}],
        [{"id": "c2", "name": "grow", "arguments": "{}"}],
    ]
    parent = Agent(
        name="support",
        model=scripted_model(calls),
        instructions="You help Acme's customers.",
        tools=[helper.to_tool(), grow],
        per="user",
        memory=FileMemory(),
    )
    fill(state_engine, NEAR_LIMIT_BYTES - 30_000)
    with instance_turn(thread_id="thread-7") as ctx:
        await parent.run("hello", context=ctx)

    assert timer_sets(schedules) == [("timer_set", TIMER_KEY, 0, CONTENT_TIMER, "thread-7")]


async def test_under_the_mark_sets_no_timer(scripted_model, instance_turn, schedules, state_engine):
    fill(state_engine, NEAR_LIMIT_BYTES - 1_000)
    with instance_turn() as ctx:
        await support(scripted_model()).run("hello", context=ctx)

    assert timer_sets(schedules) == []


async def test_a_core_file_left_out_sets_the_timer(
    scripted_model, instance_turn, schedules, state_engine
):
    state_engine.api_set("memory/notes.md", "x" * 50_000)
    with instance_turn() as ctx:
        await support(scripted_model()).run("hello", context=ctx)

    assert [call[1] for call in timer_sets(schedules)] == [TIMER_KEY]


async def test_a_run_that_waits_checks_nothing(
    scripted_model, instance_turn, schedules, state_engine
):
    from agnt5.exceptions import WaitingForUserInputException

    fill(state_engine, NEAR_LIMIT_BYTES + 1_000)

    @tool
    async def ask(ctx: Context) -> str:
        """Ask a person."""
        raise WaitingForUserInputException(
            question="Which order?", input_type="text", options=None, checkpoint_state={}
        )

    agent = Agent(
        name="support",
        model=scripted_model([[{"id": "c1", "name": "ask", "arguments": "{}"}]]),
        instructions="Help.",
        tools=[ask],
        per="user",
        memory=FileMemory(),
    )
    with instance_turn() as ctx, pytest.raises(WaitingForUserInputException):
        await agent.run("hello", context=ctx)

    assert timer_sets(schedules) == []


async def test_after_consolidation_no_timer_until_the_rearm_growth(
    scripted_model, instance_turn, schedules, state_engine
):
    fill(state_engine, NEAR_LIMIT_BYTES + 1_000)
    with instance_turn(
        run_id=run_number(1), thread_id=cron_item()["conversation_id"], items=[cron_item()]
    ) as ctx:
        await support(scripted_model()).run("Consolidate memory.", context=ctx)
    total = state_engine.value(BOOKKEEPING_KEY)["rearm_bytes"]
    assert total > NEAR_LIMIT_BYTES
    # The consolidation run itself sets no timer.
    assert timer_sets(schedules) == []

    AgentRegistry.clear()
    with instance_turn(run_id=run_number(2)) as ctx:
        await support(scripted_model()).run("hello", context=ctx)
    assert timer_sets(schedules) == []

    state_engine.api_set("orders/more", "x" * REARM_GROWTH_BYTES)
    AgentRegistry.clear()
    with instance_turn(run_id=run_number(3)) as ctx:
        await support(scripted_model()).run("hello", context=ctx)
    assert [call[1] for call in timer_sets(schedules)] == [TIMER_KEY]


async def test_a_consolidation_run_under_the_mark_clears_the_rearm(
    scripted_model, instance_turn, schedules, state_engine
):
    state_engine.api_set(BOOKKEEPING_KEY, {"rearm_bytes": 900_000})
    with instance_turn(thread_id="thread-1", items=[timer_item()]) as ctx:
        await support(scripted_model()).run("Consolidate memory.", context=ctx)

    assert BOOKKEEPING_KEY not in state_engine.values


async def test_at_the_pending_limit_the_run_goes_on_and_logs(
    scripted_model, instance_turn, schedules, state_engine, caplog
):
    from agnt5.exceptions import AgentEventError

    fill(state_engine, NEAR_LIMIT_BYTES + 1_000)
    schedules.timer_error = AgentEventError("too many pending timers", retryable=False)
    with caplog.at_level(logging.WARNING), instance_turn() as ctx:
        result = await support(scripted_model()).run("hello", context=ctx)

    assert result.output == "done"
    assert "consolidation couldn't be scheduled" in caplog.text


# -- the consolidation run -------------------------------------------------------


@pytest.mark.parametrize("item", [cron_item(), timer_item()], ids=["cron", "timer"])
async def test_a_consolidation_run_gets_the_memory_tools_and_instructions_only(
    item, scripted_model, instance_turn, schedules
):
    from agnt5.agent.file_memory.consolidation import consolidation_instructions

    model = scripted_model()
    with instance_turn(thread_id=item["conversation_id"], items=[item]) as ctx:
        await support(model).run("Consolidate memory.", context=ctx)

    request = model.requests[0]
    assert [t.name for t in request.tools] == [
        "memory_read",
        "memory_edit",
        "memory_append",
        "memory_write",
        "memory_list",
        "memory_delete",
    ]
    assert "You help Acme's customers." not in request.system_prompt
    assert request.system_prompt.startswith("# Memory\n")
    assert request.system_prompt.endswith("\n\n" + consolidation_instructions(FileMemory()))
    assert "(consolidation)" in request.system_prompt
    assert not request.config.built_in_tools


async def test_a_run_with_any_other_item_is_an_ordinary_run(
    scripted_model, instance_turn, schedules
):
    model = scripted_model()
    other = {
        "item_id": "i",
        "conversation_id": "thread-1",
        "channel": "api",
        "content": {"message": "hi"},
    }
    with instance_turn(thread_id="thread-1", items=[timer_item(), other]) as ctx:
        await support(model).run("Consolidate memory.\n\nhi", context=ctx)

    assert "lookup" in [t.name for t in model.requests[0].tools]


async def test_a_timer_some_code_set_with_other_content_isnt_consolidation(
    scripted_model, instance_turn, schedules
):
    model = scripted_model()
    item = {**timer_item(), "content": {"message": "Consolidate memory."}}
    with instance_turn(thread_id="thread-1", items=[item]) as ctx:
        await support(model).run("Consolidate memory.", context=ctx)

    assert "lookup" in [t.name for t in model.requests[0].tools]


async def test_a_consolidation_run_uses_the_consolidation_model(
    scripted_model, instance_turn, schedules
):
    agents_model = scripted_model()
    consolidation_model = scripted_model()
    agent = support(agents_model, consolidation=Consolidation(model=consolidation_model))
    with instance_turn(thread_id="thread-1", items=[timer_item()]) as ctx:
        await agent.run("Consolidate memory.", context=ctx)

    assert len(consolidation_model.requests) == 1
    assert agents_model.requests == []

    # The next ordinary run is back on the agent's model.
    with instance_turn(run_id=run_number(5)) as ctx:
        await agent.run("hello", context=ctx)
    assert len(agents_model.requests) == 1


async def test_every_tool_call_is_one_ctx_state_call(instance_context, state_engine, monkeypatch):
    """Memory is built on ctx.state alone: each tool call makes at most one
    change, and every call it makes is one of ctx.state's own."""
    from agnt5.agent.file_memory.tools import build_tools

    ctx = instance_context()
    state_engine.api_set("memory/notes.md", "- one\n")
    calls = []
    state = ctx.state
    for name in ("get_entry", "entries", "set", "edit", "append", "delete"):
        original = getattr(state, name)

        def recorder(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(state, name, recorder)

    tools = {t.name: t for t in build_tools(FileMemory().memory_roots)}
    for name, arguments, expected in [
        ("memory_read", {"path": "memory/notes.md"}, ["get_entry"]),
        ("memory_edit", {"path": "memory/notes.md", "old_text": "one", "new_text": "1"}, ["edit"]),
        ("memory_append", {"path": "memory/notes.md", "text": "- two\n"}, ["append"]),
        ("memory_write", {"path": "memory/a.md", "content": "a"}, ["set"]),
        ("memory_list", {"prefix": "memory/"}, ["entries"]),
        # Delete lists first, to tell "deleted" from "didn't exist" without
        # reading the value.
        ("memory_delete", {"path": "memory/a.md"}, ["entries", "delete"]),
    ]:
        calls.clear()
        changes = len(state_engine.changes)
        await tools[name].handler(ctx, **arguments)
        assert calls == expected, name
        assert len(state_engine.changes) - changes <= 1, name


def test_the_schedule_is_checked_when_the_agent_is_declared(scripted_model):
    for consolidation, field in [
        (Consolidation(cron="0 3 * *"), "cron"),
        (Consolidation(cron="0 25 * * *"), "cron"),
        (Consolidation(cron="0 3 * * MON"), "cron"),
        (Consolidation(cron="*/0 * * * *"), "cron"),
        (Consolidation(timezone="Mars/Olympus"), "timezone"),
        (Consolidation(timezone=""), "timezone"),
        (Consolidation(model=3), "model"),
    ]:
        with pytest.raises(ValueError, match=field):
            support(scripted_model(), consolidation=consolidation)
        assert AgentRegistry.get("support") is None
    support(scripted_model(), consolidation=Consolidation(cron="*/15 9-17 1,15 * 1-5"))


def test_the_bookkeeping_value_is_outside_the_roots():
    assert not any(BOOKKEEPING_KEY.startswith(root) for root in FileMemory().memory_roots)
    assert json.loads(json.dumps({"rearm_bytes": 1}))


# -- a full instance -------------------------------------------------------------

FULL_BYTES = 1024 * 1024 - 20


@pytest.fixture
def run_log(caplog):
    """The run's log: ctx.logger writes to the execution logger, which
    doesn't pass records up to the root logger caplog watches."""
    from agnt5._telemetry import _EXECUTION_LOGGER_NAME

    execution = logging.getLogger(_EXECUTION_LOGGER_NAME)
    execution.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING)
    yield caplog
    execution.removeHandler(caplog.handler)


async def test_a_full_instance_run_completes_and_logs_why(
    scripted_model, instance_turn, schedules, state_engine, run_log
):
    # No room for a starter file: memory skips it, and the run goes on.
    fill(state_engine, FULL_BYTES)
    with instance_turn() as ctx:
        result = await support(scripted_model()).run("hello", context=ctx)

    assert result.output == "done"
    assert state_engine.value("memory/profile.md") is None
    assert "Memory couldn't save memory/index.md" in run_log.text
    assert "the instance's state is full" in run_log.text


async def test_a_consolidation_run_on_a_full_instance_frees_space(
    scripted_model, instance_turn, schedules, state_engine
):
    fill(state_engine, FULL_BYTES - 50_000)
    state_engine.api_set("memory/old.md", "x" * 49_998)
    model = scripted_model(
        [
            [
                {
                    "id": "c1",
                    "name": "memory_delete",
                    "arguments": json.dumps({"path": "memory/old.md"}),
                }
            ]
        ]
    )
    with instance_turn(thread_id=cron_item()["conversation_id"], items=[cron_item()]) as ctx:
        result = await support(model).run("Consolidate memory.", context=ctx)

    assert result.output == "done"
    assert "memory/old.md" not in state_engine.values
    # With space freed, the re-arm total is saved.
    assert state_engine.value(BOOKKEEPING_KEY)["rearm_bytes"] > NEAR_LIMIT_BYTES


async def test_an_unsaved_rearm_is_checked_again_next_run(
    scripted_model, instance_turn, schedules, state_engine, run_log
):
    fill(state_engine, FULL_BYTES)
    with instance_turn(
        run_id=run_number(1), thread_id=cron_item()["conversation_id"], items=[cron_item()]
    ) as ctx:
        result = await support(scripted_model()).run("Consolidate memory.", context=ctx)
    assert result.output == "done"
    assert BOOKKEEPING_KEY not in state_engine.values
    assert f"Memory couldn't save {BOOKKEEPING_KEY}" in run_log.text

    # With no re-arm saved, the next run past the mark asks again.
    AgentRegistry.clear()
    with instance_turn(run_id=run_number(2), thread_id="thread-7") as ctx:
        await support(scripted_model()).run("hello", context=ctx)
    assert timer_sets(schedules) == [("timer_set", TIMER_KEY, 0, CONTENT_TIMER, "thread-7")]


def test_only_the_state_limits_are_skipped():
    from agnt5.agent.file_memory.limits import skip_at_limit
    from agnt5.exceptions import StateRefusedError

    refused = StateRefusedError("no", reason="reserved_prefix", key="agnt5-x", limit=None)
    with pytest.raises(StateRefusedError):
        skip_at_limit(None, "agnt5-x", refused)
