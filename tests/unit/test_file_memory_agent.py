"""Agent(memory=FileMemory()): declaring it, and what it adds to a run.

The runtime behind the native worker is ``FakeStateEngine`` (conftest). The
golden requests in ``tests/fixtures/file_memory/golden_requests.json`` were
recorded from the agent loop before memory existed, so an agent without
memory is held to the request it sent then.
"""

import json
import os
from pathlib import Path

import pytest

from agnt5 import Agent, Context, tool
from agnt5.agent import AgentRegistry
from agnt5.lm import Message
from agnt5.tool import ToolRegistry

GOLDEN = Path(__file__).parent.parent / "fixtures" / "file_memory" / "golden_requests.json"


@pytest.fixture(autouse=True)
def _clear_registries():
    ToolRegistry.clear()
    AgentRegistry.clear()
    yield
    ToolRegistry.clear()
    AgentRegistry.clear()


def call(call_id: str, name: str, **arguments) -> dict:
    return {"id": call_id, "name": name, "arguments": json.dumps(arguments)}


def request_shape(request) -> dict:
    return {
        "tools": [
            {"name": t.name, "description": t.description, "parameters": t.parameters}
            for t in request.tools
        ],
        "system_prompt": request.system_prompt,
        "messages": [[m.role.value, m.content] for m in request.messages],
    }


def plain_agent(model, **options) -> Agent:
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
        **options,
    )


async def _three_paths(scripted_model, enter, **options) -> dict:
    """The first request each of the agent loop's three paths sends."""
    shapes = {}
    with enter() as ctx:
        model = scripted_model()
        await plain_agent(model, **options).run("hello", context=ctx)
        shapes["run_core"] = request_shape(model.requests[0])
    AgentRegistry.clear()
    with enter() as ctx:
        model = scripted_model()
        await plain_agent(model, **options)._run_impl("hello", context=ctx)
        shapes["run_impl"] = request_shape(model.requests[0])
    AgentRegistry.clear()
    with enter() as ctx:
        model = scripted_model()
        await plain_agent(model, **options)._continue_execution_from_iteration(
            context=ctx, messages=[Message.user("hello")], iteration=0, all_tool_calls=[]
        )
        shapes["continue"] = request_shape(model.requests[0])
    return shapes


async def _golden_shapes(scripted_model, instance_turn) -> dict:
    return {
        "instance_run": await _three_paths(scripted_model, instance_turn),
        "plain_run": await _three_paths(scripted_model, lambda: instance_turn(stamped=False)),
    }


async def test_an_agent_without_memory_sends_the_same_request(scripted_model, instance_turn):
    shapes = await _golden_shapes(scripted_model, instance_turn)
    if os.environ.get("AGNT5_RECORD_GOLDEN") == "1":  # pragma: no cover - recording only
        GOLDEN.write_text(json.dumps(shapes, indent=2, sort_keys=True) + "\n")
    assert shapes == json.loads(GOLDEN.read_text())


async def test_memory_none_is_the_agent_without_memory(scripted_model, instance_turn):
    shapes = await _three_paths(scripted_model, instance_turn, memory=None)
    assert shapes == json.loads(GOLDEN.read_text())["instance_run"]


# -- Declaring memory ----------------------------------------------------------

MEMORY_TOOLS = [
    "memory_read",
    "memory_edit",
    "memory_append",
    "memory_write",
    "memory_list",
    "memory_delete",
]


def memory_agent(model, **options) -> Agent:
    from agnt5.agent.file_memory import FileMemory

    options.setdefault("memory", FileMemory())
    return plain_agent(model, **options)


def test_memory_without_per_raises_and_registers_nothing(scripted_model):
    from agnt5.agent.file_memory import FileMemory

    with pytest.raises(ValueError, match=r"per="):
        Agent(name="solo", model=scripted_model(), instructions="Help.", memory=FileMemory())
    assert AgentRegistry.get("solo") is None


@pytest.mark.parametrize("clash", ["tool", "handoff"])
def test_a_tool_or_handoff_named_memory_read_raises(scripted_model, clash):
    from agnt5.agent.file_memory import FileMemory
    from agnt5.agent.handoff import Handoff

    @tool(name="memory_read")
    async def memory_read(ctx: Context, path: str) -> str:
        """My own reader."""
        return path

    options = {}
    if clash == "tool":
        options["tools"] = [memory_read]
    else:
        target = Agent(name="reader", model=scripted_model(), instructions="Read.")
        options["handoffs"] = [Handoff(agent=target, tool_name="memory_read")]
    with pytest.raises(ValueError, match="memory_read"):
        Agent(
            name="clash",
            model=scripted_model(),
            instructions="Help.",
            per="user",
            memory=FileMemory(),
            **options,
        )
    assert AgentRegistry.get("clash") is None


def test_agent_tools_hold_no_memory_tool(scripted_model):
    agent = memory_agent(scripted_model())
    assert list(agent.tools) == ["lookup", "schedule_followup", "send"]
    assert agent.to_tool().name == "ask_support"


# -- What an instance run gets -------------------------------------------------


async def test_an_instance_runs_request_ends_with_the_six_tools_in_order(
    scripted_model, instance_turn
):
    model = scripted_model()
    with instance_turn() as ctx:
        await memory_agent(model).run("hello", context=ctx)
    names = [t.name for t in model.requests[0].tools]
    assert names == ["lookup", "schedule_followup", "send", *MEMORY_TOOLS]


async def test_the_prompt_holds_instructions_then_block(scripted_model, instance_turn):
    from agnt5.agent.file_memory.config import FileMemory
    from agnt5.agent.file_memory.text import memory_instructions

    model = scripted_model()
    with instance_turn(thread_id="thread-7") as ctx:
        await memory_agent(model).run("hello", context=ctx)
    prompt = model.requests[0].system_prompt
    instructions = memory_instructions(FileMemory(), who="the user")
    assert prompt.startswith("You help Acme's customers.\n\n" + instructions + "\n\n")
    block = prompt[len("You help Acme's customers.\n\n" + instructions + "\n\n") :]
    assert block.startswith("# Loaded memory\n\nConversation id: thread-7\n\n")
    assert '<file path="memory/index.md" bytes=' in block


async def test_a_plain_run_an_eval_and_an_unstamped_instance_run_get_no_tools_or_text(
    scripted_model, instance_turn, instance_context, state_engine
):
    golden = json.loads(GOLDEN.read_text())

    # A keyed agent's plain run: no instance turn, as while instances are off.
    model = scripted_model()
    await memory_agent(model).run("hello", context=instance_context(stamped=False))
    assert request_shape(model.requests[0]) == golden["plain_run"]["run_core"]

    # An eval runs the agent with no instance turn either.
    AgentRegistry.clear()
    model = scripted_model()
    await memory_agent(model).run("hello")
    shape = request_shape(model.requests[0])
    assert shape["system_prompt"] == golden["plain_run"]["run_core"]["system_prompt"]
    assert [t["name"] for t in shape["tools"]] == ["lookup", "schedule_followup", "send"]

    # An instance run whose state isn't durable keeps files for one run
    # only, so memory stays off.
    AgentRegistry.clear()
    model = scripted_model()
    with instance_turn(stamped=False) as ctx:
        await memory_agent(model).run("hello", context=ctx)
    assert request_shape(model.requests[0]) == golden["instance_run"]["run_core"]
    assert state_engine.changes == []


async def test_memory_acts_in_each_of_the_three_paths(scripted_model, instance_turn):
    for path in ("run_core", "run_impl", "continue"):
        AgentRegistry.clear()
        model = scripted_model()
        with instance_turn() as ctx:
            agent = memory_agent(model)
            if path == "run_core":
                await agent.run("hello", context=ctx)
            elif path == "run_impl":
                await agent._run_impl("hello", context=ctx)
            else:
                await agent._continue_execution_from_iteration(
                    context=ctx, messages=[Message.user("hello")], iteration=0, all_tool_calls=[]
                )
        request = model.requests[0]
        assert [t.name for t in request.tools][-6:] == MEMORY_TOOLS, path
        assert "# Loaded memory" in request.system_prompt, path


async def test_a_model_call_to_a_memory_tool_reaches_state(
    scripted_model, instance_turn, state_engine
):
    model = scripted_model(
        [[call("c1", "memory_append", path="memory/profile.md", text="- Invoices in EUR\n")]]
    )
    with instance_turn() as ctx:
        await memory_agent(model).run("Always send invoices in EUR", context=ctx)
    assert state_engine.value("memory/profile.md").endswith("- Invoices in EUR\n")
    results = [m.content for m in model.requests[1].messages if m.tool_call_id]
    assert results == ["Appended to memory/profile.md."]


async def test_the_next_runs_block_holds_what_the_model_wrote(
    scripted_model, instance_turn, state_engine
):
    model = scripted_model(
        [[call("c1", "memory_append", path="memory/profile.md", text="- Invoices in EUR\n")]]
    )
    with instance_turn(run_id="61676e35-0100-8000-8000-0000000000a1") as ctx:
        await memory_agent(model).run("Always send invoices in EUR", context=ctx)
    AgentRegistry.clear()
    later = scripted_model()
    with instance_turn(run_id="61676e35-0100-8000-8000-0000000000b2") as ctx:
        await memory_agent(later).run("Bill me", context=ctx)
    assert "- Invoices in EUR\n" in later.requests[0].system_prompt


async def test_the_start_step_is_replayed_on_retry_and_resume(
    scripted_model, durable_instance_turn, state_engine
):
    run_ids = {
        "run_core": "61676e35-0100-8000-8000-0000000000c1",
        "run_impl": "61676e35-0100-8000-8000-0000000000c2",
        "continue": "61676e35-0100-8000-8000-0000000000c3",
    }

    async def attempt(path: str) -> str:
        AgentRegistry.clear()
        model = scripted_model()
        with durable_instance_turn(run_id=run_ids[path]) as ctx:
            agent = memory_agent(model)
            if path == "run_core":
                await agent.run("hello", context=ctx)
            elif path == "run_impl":
                await agent._run_impl("hello", context=ctx)
            else:
                await agent._continue_execution_from_iteration(
                    context=ctx, messages=[Message.user("hello")], iteration=0, all_tool_calls=[]
                )
        return model.requests[0].system_prompt

    for path in run_ids:
        first = await attempt(path)
        # Memory changes after the run started, as an API edit or the run's
        # own tool call would make them, don't reach the retry's block.
        state_engine.api_set("memory/notes.md", f"# Notes\n- changed after {path} started\n")
        assert await attempt(path) == first, path

    # The starter files were made once, by the first run's start step.
    versions = {key: entry["version"] for key, entry in state_engine.values.items()}
    assert versions["memory/index.md"] == 1
    assert versions["memory/profile.md"] == 2


def test_the_workers_registration_says_the_agent_has_memory(scripted_model):
    from agnt5.agent.file_memory.config import Consolidation
    from agnt5.worker._core import _instance_metadata

    agent = plain_agent(scripted_model())
    assert "memory" not in _instance_metadata(agent)
    AgentRegistry.clear()

    from agnt5.agent.file_memory import FileMemory

    agent = plain_agent(
        scripted_model(),
        memory=FileMemory(
            roots=("notes/",),
            starter_files={},
            core_files=(),
            consolidation=Consolidation(cron="0 4 * * 1"),
        ),
    )
    metadata = _instance_metadata(agent)
    assert json.loads(metadata["memory"]) == {
        "roots": ["notes/", "outside/", "offload/"],
        "consolidation_cron": "0 4 * * 1",
    }
    AgentRegistry.clear()
    agent = plain_agent(scripted_model(), memory=FileMemory(consolidation=None))
    assert json.loads(_instance_metadata(agent)["memory"])["consolidation_cron"] is None
