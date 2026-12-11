"""Offloading: a tool result or event too large for the prompt reaches the
model as a pointer to a value under ``offload/``. The exact pointer texts
are in the pointer fixtures."""

import json

import pytest

from agnt5 import Agent, Context, tool
from agnt5.agent import AgentRegistry
from agnt5.agent.file_memory import FileMemory
from agnt5.agent.file_memory.config import Offload
from agnt5.agent.file_memory.offload import Offloader, split_parts
from agnt5.tool import ToolRegistry

RUN = "61676e35-0100-8000-8000-0000000000a1"


@pytest.fixture(autouse=True)
def _clear_registries():
    ToolRegistry.clear()
    AgentRegistry.clear()
    yield
    ToolRegistry.clear()
    AgentRegistry.clear()


def call(call_id: str, name: str, **arguments) -> dict:
    return {"id": call_id, "name": name, "arguments": json.dumps(arguments)}


def agent_with_lookup(model, size: int, **memory_options) -> Agent:
    @tool
    async def lookup(ctx: Context, order_id: str) -> str:
        """Look up an order."""
        return "x" * size

    return Agent(
        name="support",
        model=model,
        instructions="Help.",
        tools=[lookup],
        per="user",
        memory=FileMemory(**memory_options),
    )


def tool_message(request, call_id: str) -> str:
    """The tool result the model read, sent as a tool message."""
    for message in request.messages:
        if message.tool_call_id == call_id:
            return message.content
    raise AssertionError(f"no tool result for {call_id}")


async def resume_paused_run(agent, ctx):
    """Continue a run that paused on its first tool call, as the deprecated
    resume_from_hitl does, through the same loop run() uses."""
    with pytest.warns(DeprecationWarning, match="resume_from_hitl"):
        await agent.resume_from_hitl(
            context=ctx,
            agent_context={
                "messages": [{"role": "user", "content": "hello"}],
                "iteration": 0,
                "all_tool_calls": [],
                "tool_results": [],
                "pending_tool_call": {"name": "ask", "arguments": "{}", "tool_call_index": 0},
            },
            user_response="yes",
        )


async def run_path(path: str, agent: Agent, ctx) -> None:
    if path == "run_core":
        await agent.run("hello", context=ctx)
    else:
        await resume_paused_run(agent, ctx)


@pytest.mark.parametrize("path", ["run_core", "resume"])
async def test_a_large_tool_result_reaches_the_model_as_a_pointer(
    path, scripted_model, instance_turn, state_engine
):
    model = scripted_model([[call("c1", "lookup", order_id="4412")]])
    with instance_turn() as ctx:
        await run_path(path, agent_with_lookup(model, 50_000), ctx)
        offloaded = [key for key in state_engine.run(ctx.run_id)["ephemeral"]]

    message = tool_message(model.requests[1], "c1")
    assert "The result of lookup was 50,000 bytes, too large to show here" in message
    assert len(message) < 2_000
    # The whole result is saved; a string result as its own text.
    assert len(offloaded) == 1 and offloaded[0].startswith("offload/lookup-")
    saved = state_engine.run(ctx.run_id)["ephemeral"][offloaded[0]]
    assert saved == "x" * 50_000


async def test_the_tool_event_keeps_the_whole_result(scripted_model, instance_turn):
    from agnt5.agent.events import ToolCallCompleted

    model = scripted_model([[call("c1", "lookup", order_id="4412")]])
    completed = []
    with instance_turn() as ctx:
        async for event in agent_with_lookup(model, 50_000).stream("hello", context=ctx):
            if isinstance(event, ToolCallCompleted):
                completed.append(event)

    assert completed[0].output_data["result"] == json.dumps("x" * 50_000)


async def test_a_memory_tools_large_result_is_never_offloaded(
    scripted_model, instance_turn, state_engine, schedules
):
    big = "- a note\n" * 5_000
    state_engine.api_set("memory/notes.md", big)
    model = scripted_model([[call("c1", "memory_read", path="memory/notes.md")]])
    with instance_turn() as ctx:
        await agent_with_lookup(model, 10).run("hello", context=ctx)

    assert tool_message(model.requests[1], "c1") == big
    assert not any(key.startswith("offload/") for key in state_engine.values)


async def test_offload_none_passes_results_whole(scripted_model, instance_turn, state_engine):
    model = scripted_model([[call("c1", "lookup", order_id="4412")]])
    with instance_turn() as ctx:
        await agent_with_lookup(model, 50_000, offload=None).run("hello", context=ctx)
        assert state_engine.run(ctx.run_id)["ephemeral"] == {}

    assert tool_message(model.requests[1], "c1") == json.dumps("x" * 50_000)


async def test_the_threshold_is_the_offloads(scripted_model, instance_turn):
    model = scripted_model([[call("c1", "lookup", order_id="4412")]])
    with instance_turn() as ctx:
        agent = agent_with_lookup(model, 2_000, offload=Offload(threshold_bytes=1024))
        await agent.run("hello", context=ctx)

    assert tool_message(model.requests[1], "c1").startswith("The result of lookup was 2,000 bytes")


async def test_an_event_past_the_threshold_becomes_a_pointer(scripted_model, instance_turn):
    from agnt5.worker._executors import _inbox_items_message

    agent = agent_with_lookup(scripted_model(), 10)
    items = [
        {
            "item_id": "item-1",
            "conversation_id": "thread-1",
            "channel": "api",
            "content": {"message": "short"},
        },
        {
            "item_id": "item-2",
            "conversation_id": "thread-1",
            "channel": "api",
            "content": {"message": "y" * 30_000},
        },
    ]
    with instance_turn() as ctx:
        given = await agent._offload_items(ctx, items)

    message = _inbox_items_message(given)
    assert message.startswith("short\n\nAn event's content was 30,000 bytes")
    assert "offload/event-" in message
    # The items the run was given are left as they were.
    assert items[1]["content"]["message"] == "y" * 30_000


async def test_events_outside_an_instance_run_are_left_whole(scripted_model, instance_context):
    agent = agent_with_lookup(scripted_model(), 10)
    items = [{"item_id": "item-2", "content": "y" * 30_000}]

    assert await agent._offload_items(instance_context(), items) == items


def test_parts_cut_at_character_boundaries():
    text = ('é"\\\n' + "z" * 7) * 30_000  # letters that take 1 to 2 bytes as JSON
    parts, unsaved = split_parts(text, most=4)

    for part in parts:
        assert len(json.dumps(part, ensure_ascii=False).encode()) <= 65_536
    joined = "".join(parts)
    assert text.startswith(joined)
    assert unsaved == len(text.encode()) - len(joined.encode())
    assert len(parts) == 4 and unsaved > 0


async def test_a_retry_gets_the_same_pointer_and_saves_nothing(instance_context, state_engine):
    text = "line\n" * 10_000
    first = instance_context(run_id=RUN)
    pointer = await Offloader(Offload(), first, run_id=RUN).tool_result("lookup", "call_1", text)
    count = state_engine.run(RUN)["count"]

    retry = instance_context(run_id=RUN)
    again = await Offloader(Offload(), retry, run_id=RUN).tool_result("lookup", "call_1", text)

    assert again == pointer
    # The retry sends the same change, and gets the first one's answer.
    first_change, retried = state_engine.changes
    assert retried["step_key"] == first_change["step_key"]
    assert state_engine.run(RUN)["count"] == count


async def test_a_refused_save_cuts_the_result_and_the_run_goes_on(instance_context, state_engine):
    ctx = instance_context(run_id=RUN)
    state_engine.run(RUN)["count"] = state_engine.RUN_CHANGE_LIMIT
    text = "line\n" * 10_000

    result = await Offloader(Offload(), ctx, run_id=RUN).tool_result("lookup", "call_1", text)

    assert result == text[:16_384] + (
        "\n\n[Cut: this result was 50,000 bytes. Only the first 16,384 are shown, because "
        "this run has made its limit of changes.]"
    )


def test_an_items_text_is_what_the_first_message_holds_for_it():
    from agnt5.agent.file_memory.run import item_text
    from agnt5.worker._executors import _inbox_items_message

    items = [
        {"item_id": "1", "content": {"message": "Where is order 4412?"}},
        {"item_id": "2", "content": "It was a gift."},
        {"item_id": "3", "content": {"order": 4412}},
        {"item_id": "4", "content": None},
    ]
    assert _inbox_items_message(items) == "\n\n".join(
        text for text in map(item_text, items) if text
    )


async def test_a_string_result_is_saved_with_its_lines(state_engine, instance_context):
    lines = "".join(f"{n:05d} record {n}\n" for n in range(1, 2001))
    offloader = Offloader(Offload(), instance_context(run_id=RUN), run_id=RUN)
    pointer = await offloader.tool_result("lookup", "c1", json.dumps(lines))
    key = pointer.split("saved to ")[1].split(". ")[0]
    assert state_engine.run(RUN)["ephemeral"][key] == lines
    assert f"was {len(lines):,} bytes" in pointer
    # A result that isn't a string is saved as the JSON the model would read.
    rows = json.dumps([{"n": n} for n in range(3000)])
    pointer = await offloader.tool_result("lookup", "c2", rows)
    key = pointer.split("saved to ")[1].split(". ")[0]
    assert state_engine.run(RUN)["ephemeral"][key] == rows


async def test_custom_roots_still_reach_offloaded_results(scripted_model, instance_turn):
    # A layout whose roots leave out offload/ keeps offloading on, so the
    # model must be able to read what its pointers name.
    custom = {"roots": ("memory/", "threads/"), "starter_files": {}, "core_files": ()}
    assert FileMemory(**custom).memory_roots == ("memory/", "threads/", "outside/", "offload/")
    model = scripted_model([[call("c1", "lookup", order_id="4412")]])
    with instance_turn() as ctx:
        await agent_with_lookup(model, 50_000, **custom).run("hello", context=ctx)
        pointer = tool_message(model.requests[1], "c1")
        key = pointer.split("saved to ")[1].split(". ")[0]
        from agnt5.agent.file_memory.run import MemoryRun

        run = MemoryRun(FileMemory(**custom), ctx, who="the user", thread_id="thread-1")
        read = next(t for t in run.tools() if t.name == "memory_read")
        text = await read.handler(ctx, path=key, offset=1, limit=1)
    assert text.startswith(f"{key}, lines 1 to 1")


def test_with_offloading_off_custom_roots_stay_as_given():
    memory = FileMemory(
        roots=("memory/", "threads/"), starter_files={}, core_files=(), offload=None
    )
    assert memory.memory_roots == ("memory/", "threads/", "outside/")
