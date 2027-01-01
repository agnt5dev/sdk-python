"""One reply's tool calls run together, except those that must keep their place."""

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from agnt5 import Agent, Context, tool
from agnt5._state_adapter import StateAdapter
from agnt5.activation import ActivationClient
from agnt5.agent import AgentContext, handoff
from agnt5.agent._tool_calls import group_tool_calls
from agnt5.agent.events import ToolCallCompleted
from agnt5.agent.skills import make_load_skill_tool
from agnt5.exceptions import ConfigurationError
from agnt5.lm import GenerateResponse, LanguageModel
from agnt5.sandbox_tools import sandbox_tools
from agnt5.tool import Tool


def reply_with(*calls):
    """A model reply that asks for ``(id, tool, arguments)`` calls."""
    return GenerateResponse(
        text="",
        tool_calls=[
            {"id": call_id, "name": name, "arguments": json.dumps(arguments)}
            for call_id, name, arguments in calls
        ],
    )


class Meeting:
    """Calls that finish only once ``size`` of them run at the same time."""

    def __init__(self, size):
        self.size = size
        self.arrived = 0
        self.all_here = asyncio.Event()

    async def join(self):
        self.arrived += 1
        if self.arrived >= self.size:
            self.all_here.set()
        await asyncio.wait_for(self.all_here.wait(), 10)


def overlap_recorder(log):
    async def record(name):
        log.append(f"{name} start")
        # Calls that run beside this one get to start before it ends.
        for _ in range(100):
            await asyncio.sleep(0)
        log.append(f"{name} end")

    return record


class ScriptedModel(LanguageModel):
    """Gives each reply in turn, and keeps the messages it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    async def generate(self, request):
        self.requests.append(list(request.messages))
        return self.replies.pop(0)

    async def stream(self, request):
        raise NotImplementedError
        yield


@pytest.fixture
def no_saved_results(monkeypatch):
    """Without a look for saved results, which takes as long as it takes."""
    monkeypatch.setattr("agnt5.memoization._BACKEND_DISABLED", True)


def results_sent(model):
    return [m.content for m in model.requests[-1] if m.tool_call_id]


def ordered_agent(log, model, *extra, **options):
    record = overlap_recorder(log)

    @tool(name="look")
    async def look(ctx: Context, x: str) -> str:
        """Look something up."""
        await record(x)
        return x

    return Agent(name="ordered", model=model, instructions="go", tools=[look, *extra], **options)


@pytest.mark.asyncio
async def test_a_tool_that_changes_the_sandbox_keeps_its_place_in_the_reply(no_saved_results):
    log = []
    record = overlap_recorder(log)

    class Files:
        async def write_file(self, path, content):
            await record(f"write {path}")
            return type("Written", (), {"path": path, "size": 1, "bytes": 1})()

    async def writing(ctx, path: str) -> str:
        await Files().write_file(path, "")
        return "written"

    write = next(t for t in sandbox_tools(Files()) if t.name == "sandbox_write_file")
    write.handler = writing
    model = ScriptedModel(
        reply_with(
            ("1", "look", {"x": "a"}),
            ("2", "look", {"x": "b"}),
            ("3", "sandbox_write_file", {"path": "f"}),
            ("4", "look", {"x": "c"}),
        ),
        GenerateResponse(text="done"),
    )
    await ordered_agent(log, model, write).run("go")

    assert sorted(log[:2]) == ["a start", "b start"]
    assert sorted(log[2:4]) == ["a end", "b end"]
    assert log[4:] == ["write f start", "write f end", "c start", "c end"]


def test_only_tools_that_change_a_shared_workspace_keep_their_place():
    ordered = {t.name for t in sandbox_tools(object()) if t._runs_in_order}
    assert ordered == {"sandbox_execute_code", "sandbox_write_file"}
    assert Tool._runs_in_order is False


@pytest.mark.asyncio
async def test_a_handoff_waits_for_the_calls_before_it_and_skips_those_after():
    log = []
    @tool(name="note")
    async def note(ctx: Context, x: str) -> str:
        """Take a note."""
        return x

    # An agent with no tools streams, which this model doesn't do.
    writer = Agent(
        name="writer",
        model=ScriptedModel(GenerateResponse(text="written")),
        instructions="write",
        tools=[note],
    )
    model = ScriptedModel(
        reply_with(
            ("1", "look", {"x": "a"}),
            ("2", "transfer_to_writer", {"message": "go"}),
            ("3", "look", {"x": "b"}),
        )
    )
    result = await ordered_agent(log, model, handoffs=[handoff(writer)]).run("go")

    assert result.handoff_to == "writer"
    assert result.output == "written"
    assert log == ["a start", "a end"]


@pytest.mark.asyncio
async def test_agents_running_together_keep_their_own_sandbox():
    meeting = Meeting(2)
    used = {}

    class Box:
        def __init__(self, name):
            self.name = name

        async def close(self):
            pass

    @tool(name="which")
    async def which(ctx: Context, me: str) -> str:
        """Name the sandbox."""
        await meeting.join()
        used[me] = ctx.sandbox.name
        return ctx.sandbox.name

    def child(name):
        return Agent(
            name=name,
            model=ScriptedModel(
                reply_with(("c", "which", {"me": name})), GenerateResponse(text=name)
            ),
            instructions="work",
            tools=[which],
            sandbox=Box(f"box-{name}"),
        )

    model = ScriptedModel(
        reply_with(
            ("1", "ask_left", {"message": "go"}), ("2", "ask_right", {"message": "go"})
        ),
        GenerateResponse(text="done"),
    )
    parent = Agent(
        name="parent", model=model, instructions="split", tools=[child("left"), child("right")]
    )
    result = await parent.run("go")

    assert result.output == "done"
    assert used == {"left": "box-left", "right": "box-right"}
    assert results_sent(model) == ['"left"', '"right"']


@pytest.mark.asyncio
@pytest.mark.parametrize("start", ["_run_core", "stream"])
async def test_stopping_a_stream_stops_the_calls_still_running(start):
    started = asyncio.Event()
    cancelled = []

    @tool(name="look")
    async def look(ctx: Context, x: str) -> str:
        """Look something up."""
        if x == "quick":
            await started.wait()
            return x
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.append(x)
            raise
        return x

    model = ScriptedModel(
        reply_with(("1", "look", {"x": "quick"}), ("2", "look", {"x": "slow"}))
    )
    agent = Agent(name="stopped", model=model, instructions="go", tools=[look])
    events = getattr(agent, start)("go")
    async with asyncio.timeout(2):
        async for event in events:
            if isinstance(event, ToolCallCompleted):
                break
    await asyncio.wait_for(events.aclose(), 2)

    assert cancelled == ["slow"]


async def _close_after_the_quick_tool(agent, started):
    """Closes the agent's stream once its quick tool is done and a thread runs."""
    events = agent.stream("go")
    async with asyncio.timeout(5):
        async for event in events:
            if isinstance(event, ToolCallCompleted):
                break
        assert started.is_set()
        await events.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True])
async def test_closing_a_stream_waits_for_a_tool_in_a_thread(nested):
    started = threading.Event()
    finished = []

    @tool(name="quick")
    async def quick(ctx: Context) -> str:
        """Return once the slow tool runs."""
        while not started.is_set():
            await asyncio.sleep(0.01)
        return "quick"

    @tool(name="slow")
    def slow(ctx: Context) -> str:
        """Take a while."""
        started.set()
        time.sleep(0.3)
        finished.append("slow")
        return "slow"

    call = ("2", "slow", {})
    beside = slow
    if nested:
        child = Agent(
            name="child",
            model=ScriptedModel(reply_with(("1", "slow", {}), ("2", "missing", {}))),
            instructions="go",
            tools=[slow],
        )
        call = ("2", "ask_child", {"message": "go"})
        beside = child.to_tool()
    model = ScriptedModel(reply_with(("1", "quick", {}), call))
    agent = Agent(name="closed", model=model, instructions="go", tools=[quick, beside])

    await _close_after_the_quick_tool(agent, started)

    assert finished == ["slow"]


@pytest.mark.asyncio
@pytest.mark.parametrize("calls", [1, 2])
async def test_a_child_keeps_its_sandbox_until_its_tool_in_a_thread_is_done(calls):
    started = threading.Event()
    log = []

    class Sandbox:
        async def close(self):
            log.append("sandbox closed")

    @tool(name="quick")
    async def quick(ctx: Context) -> str:
        """Return once the slow tool runs."""
        while not started.is_set():
            await asyncio.sleep(0.01)
        return "quick"

    @tool(name="slow")
    def slow(ctx: Context) -> str:
        """Work in the sandbox for a while."""
        started.set()
        time.sleep(0.3)
        log.append("slow done")
        return "slow"

    child = Agent(
        name="child",
        model=ScriptedModel(reply_with(*[("1", "slow", {}), ("2", "missing", {})][:calls])),
        instructions="go",
        tools=[slow],
    )
    child.sandbox = Sandbox()
    model = ScriptedModel(reply_with(("1", "quick", {}), ("2", "ask_child", {"message": "go"})))
    agent = Agent(name="closed", model=model, instructions="go", tools=[quick, child.to_tool()])

    await _close_after_the_quick_tool(agent, started)

    assert log == ["slow done", "sandbox closed"]


@pytest.mark.asyncio
async def test_closing_a_stream_waits_for_a_tool_with_an_event_loop_of_its_own():
    started = threading.Event()
    finished = []

    @tool(name="quick")
    async def quick(ctx: Context) -> str:
        """Return once the slow tool runs."""
        while not started.is_set():
            await asyncio.sleep(0.01)
        return "quick"

    @tool(name="inner")
    def inner(ctx: Context) -> str:
        """Take a while."""
        started.set()
        time.sleep(0.3)
        finished.append("inner")
        return "inner"

    @tool(name="slow")
    def slow(ctx: Context) -> str:
        """Run another plain tool in a loop of its own."""
        result = asyncio.run(inner.invoke(ctx))
        finished.append("slow")
        return result

    model = ScriptedModel(reply_with(("1", "quick", {}), ("2", "slow", {})))
    agent = Agent(name="closed", model=model, instructions="go", tools=[quick, slow])

    await _close_after_the_quick_tool(agent, started)

    assert finished == ["inner", "slow"]


@pytest.mark.asyncio
async def test_closing_a_stream_drops_a_tool_still_waiting_for_a_thread():
    """Closing waits for what runs, not for threads that others keep busy."""
    loop = asyncio.get_running_loop()
    pool = ThreadPoolExecutor(1)
    loop.set_default_executor(pool)
    release, started, ran = threading.Event(), threading.Event(), []

    def occupy():
        started.set()
        release.wait(10)

    busy = loop.run_in_executor(None, occupy)

    @tool(name="quick")
    async def quick(ctx: Context) -> str:
        """Return at once."""
        await asyncio.sleep(0.05)
        return "quick"

    @tool(name="queued")
    def queued(ctx: Context) -> str:
        """Never gets a thread in time."""
        ran.append("queued")
        return "queued"

    model = ScriptedModel(reply_with(("1", "quick", {}), ("2", "queued", {})))
    agent = Agent(name="closed", model=model, instructions="go", tools=[quick, queued])
    try:
        await _close_after_the_quick_tool(agent, started)
    finally:
        release.set()
    await busy
    await loop.run_in_executor(None, lambda: None)

    assert ran == []


@pytest.mark.asyncio
@pytest.mark.parametrize("recorded", [True, False])
async def test_calls_run_in_order_where_a_replay_counts_them(recorded):
    """A worker run without call records replays by position, so nothing overlaps."""
    log = []
    model = ScriptedModel(
        reply_with(("1", "look", {"x": "a"}), ("2", "look", {"x": "b"})),
        GenerateResponse(text="done"),
    )
    agent = ordered_agent(log, model)
    metadata = {"project_id": "p", "durable_activation_v1": "true" if recorded else "false"}
    context = AgentContext(run_id="run", agent_name="ordered", trace_metadata=metadata)
    context._worker = object()
    if recorded:
        context._activation_client = ActivationClient(object())
    groups = [
        [index for index, _ in group]
        for group in group_tool_calls(model.replies[0].tool_calls, agent.tools, context)
    ]
    assert groups == ([[0, 1]] if recorded else [[0], [1]])


def _plain(name, **options):
    async def run(ctx, x: str) -> str:
        return x

    return Tool(name, name, run, **options)


def _child(name, *tools, **options):
    model = ScriptedModel()
    return Agent(name=name, model=model, instructions="help", tools=list(tools), **options)


@pytest.mark.parametrize(
    "build, expected",
    [
        (lambda: [_plain("a"), _plain("b")], [["a", "b"]]),
        (lambda: [_plain("a"), _plain("b", confirmation=True)], [["a"], ["b"]]),
        (lambda: [_plain("a"), _plain("b", durable=False)], [["a"], ["b"]]),
        (lambda: [_child("a"), _child("b")], [["ask_a", "ask_b"]]),
        (
            lambda: [_child("a"), _child("b", _plain("c", confirmation=True))],
            [["ask_a"], ["ask_b"]],
        ),
        (
            lambda: [_child("a"), _child("b", _child("c", _plain("d", confirmation=True)))],
            [["ask_a"], ["ask_b"]],
        ),
        # It writes in whatever sandbox the agent calling it has.
        (lambda: [_child("a"), _child("b", *sandbox_tools())], [["ask_a"], ["ask_b"]]),
        (
            lambda: [_child("a"), _child("b", *sandbox_tools(), sandbox=object())],
            [["ask_a", "ask_b"]],
        ),
    ],
)
def test_calls_that_must_keep_their_place_run_alone(build, expected):
    agent = _child("caller", *build())
    context = AgentContext(run_id="run", agent_name="caller")
    calls = [{"id": name, "name": name, "arguments": "{}"} for name in agent.tools]
    groups = group_tool_calls(calls, agent.tools, context)
    assert [[call["name"] for _, call in group] for group in groups] == expected


@pytest.mark.parametrize("hosted, expected", [(True, [1, 1, 2]), (False, [4])])
def test_only_agents_in_a_hosted_run_keep_apart_for_both_callbacks(hosted, expected):
    """Around a tool, after_tool is part of the tool's record."""
    agent = _child("caller", _child("a"), _child("b"), _plain("c"), _plain("d"))
    calls = [{"id": name, "name": name, "arguments": "{}"} for name in agent.tools]
    context = AgentContext(
        run_id="run", agent_name="caller", trace_metadata={"durable_activation_v1": "true"}
    )
    if hosted:
        context._worker = object()
        context._activation_client = ActivationClient(object())
    groups = group_tool_calls(calls, agent.tools, context, both_callbacks=True)
    assert [len(group) for group in groups] == expected


def test_an_agents_own_sandbox_serves_one_call_at_a_time():
    """The sandbox closes when a run of its agent ends."""
    agent = _child("caller", _child("a", sandbox=object()))
    calls = [{"id": str(n), "name": "ask_a", "arguments": "{}"} for n in range(2)]
    context = AgentContext(run_id="run", agent_name="caller")
    assert [len(group) for group in group_tool_calls(calls, agent.tools, context)] == [1, 1]


@pytest.mark.asyncio
async def test_agents_running_together_start_from_the_same_history():
    def child(name):
        return _child(name, _plain("look")), ScriptedModel(GenerateResponse(text=name))

    children = []
    for name in ("left", "right"):
        agent, model = child(name)
        agent._language_model = model
        children.append((agent, model))
    parent = Agent(
        name="parent",
        model=ScriptedModel(
            reply_with(("1", "ask_left", {"message": "l"}), ("2", "ask_right", {"message": "r"})),
            GenerateResponse(text="done"),
        ),
        instructions="split",
        tools=[agent for agent, _ in children],
    )
    await parent.run("go")
    seen = [[m.content for m in model.requests[0]] for _, model in children]
    assert seen == [["go", "l"], ["go", "r"]]


def test_an_agent_that_brings_its_callers_sandbox_runs_alone():
    sandbox = object()
    agent = _child("caller", _child("a", sandbox=sandbox), _child("b"))
    calls = [{"id": name, "name": f"ask_{name}", "arguments": "{}"} for name in "ab"]
    context = AgentContext(run_id="run", agent_name="caller")
    assert [len(group) for group in group_tool_calls(calls, agent.tools, context)] == [2]
    context.sandbox = sandbox
    assert [len(group) for group in group_tool_calls(calls, agent.tools, context)] == [1, 1]


class SlowStore(StateAdapter):
    """A store that lets every other task run before it answers."""

    async def save_state(self, *args, **kwargs):
        for _ in range(10):
            await asyncio.sleep(0)
        return await super().save_state(*args, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True], ids=["tools", "child agents"])
async def test_calls_run_together_keep_each_others_state(nested):
    meeting = Meeting(2)

    @tool(name="remember")
    async def remember(ctx: Context, key: str) -> str:
        """Remember a key."""
        await meeting.join()
        await ctx.state.set(key, True)
        return "saved"

    calls = [("1", {"key": "a"}), ("2", {"key": "b"})]
    if nested:
        children = [
            Agent(
                name=arguments["key"],
                model=ScriptedModel(
                    reply_with(("c", "remember", arguments)), GenerateResponse(text="ok")
                ),
                instructions="work",
                tools=[remember],
            )
            for _, arguments in calls
        ]
        reply = reply_with(*((i, f"ask_{a['key']}", {"message": "go"}) for i, a in calls))
    else:
        children = [remember]
        reply = reply_with(*((i, "remember", a) for i, a in calls))
    model = ScriptedModel(reply, GenerateResponse(text="done"))
    context = AgentContext(run_id="run", agent_name="parent", state_manager=SlowStore())
    await Agent(name="parent", model=model, instructions="go", tools=children).run(
        "go", context=context
    )

    assert results_sent(model) == (['"ok"', '"ok"'] if nested else ['"saved"', '"saved"'])
    assert sorted(await context.state.keys()) == ["a", "b"]


class Page:
    """Calls to its tool say when they start, and end when they are let go."""

    def __init__(self, *names):
        self.log = []
        self.running = set()
        self.most = 0
        self.let_go = {name: asyncio.Event() for name in names}

    def tool(self):
        @tool(name="act")
        async def act(ctx: Context, x: str) -> str:
            """Do one thing."""
            self.log.append(x)
            self.running.add(x)
            self.most = max(self.most, len(self.running))
            await self.let_go[x].wait()
            self.running.discard(x)
            return x

        return act

    def agent(self, limit, **options):
        calls = [(x, "act", {"x": x}) for x in self.let_go]
        model = ScriptedModel(reply_with(*calls), GenerateResponse(text="done"))
        return Agent(
            name="limited",
            model=model,
            instructions="go",
            tools=[self.tool()],
            max_parallel_tools=limit,
            **options,
        )


async def all_that_can_run():
    """Let every task go as far as it can."""
    for _ in range(100):
        await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("limit, running", [(None, "abcd"), (1, "a"), (2, "ab"), (3, "abc")])
async def test_a_limit_on_the_calls_that_run_at_once(no_saved_results, limit, running):
    page = Page(*"abcd")
    agent = page.agent(limit)
    run = asyncio.create_task(agent.run("go"))
    await all_that_can_run()
    assert page.log == list(running), "they start in the order of the reply"

    page.let_go["a"].set()
    await all_that_can_run()
    assert page.log == list("abcd"[: len(running) + 1])

    for event in page.let_go.values():
        event.set()
    result = await run
    assert result.output == "done"
    assert page.log == list("abcd")
    assert page.most == len(running)
    assert results_sent(agent._language_model) == ['"a"', '"b"', '"c"', '"d"']


@pytest.mark.asyncio
async def test_with_a_limit_of_one_a_call_is_done_before_the_next_is_prepared():
    page = Page("click", "type")
    for event in page.let_go.values():
        event.set()

    def before(callback):
        page.log.append(f"before {callback.arguments['x']}")

    await page.agent(1, before_tool_callback=before).run("go")
    assert page.log == ["before click", "click", "before type", "type"]


@pytest.mark.asyncio
async def test_a_child_agent_has_its_own_limit(no_saved_results):
    page = Page("a", "b")
    child = page.agent(None)
    parent = Agent(
        name="parent",
        model=ScriptedModel(
            reply_with(("1", "ask_limited", {"message": "go"})), GenerateResponse(text="done")
        ),
        instructions="split",
        tools=[child],
        max_parallel_tools=1,
    )
    run = asyncio.create_task(parent.run("go"))
    await all_that_can_run()
    assert page.log == ["a", "b"]
    for event in page.let_go.values():
        event.set()
    assert (await run).output == "done"


@pytest.mark.parametrize("limit", [0, -1])
def test_a_limit_under_one_is_refused(limit):
    with pytest.raises(ConfigurationError, match="max_parallel_tools must be at least 1"):
        Page().agent(limit)


@pytest.mark.parametrize("limit", [True, 2.0, "2"])
def test_a_limit_that_isnt_an_int_is_refused(limit):
    with pytest.raises(TypeError, match="max_parallel_tools must be an int"):
        Page().agent(limit)


@pytest.mark.parametrize(
    "build, expected",
    [
        # Reading doesn't disturb a sandbox, but the end of an agent closes it.
        (
            lambda box: [*sandbox_tools(box)[2:], _child("a", sandbox=box)],
            [["sandbox_read_file", "sandbox_list_files"], ["ask_a"]],
        ),
        (
            lambda box: [_child("a", sandbox=box), sandbox_tools(box)[2]],
            [["ask_a"], ["sandbox_read_file"]],
        ),
        (
            lambda box: [_child("a", sandbox=object()), sandbox_tools(box)[2]],
            [["ask_a", "sandbox_read_file"]],
        ),
        # Each has a sandbox of its own, and tools that work in another.
        (
            lambda box: [_child(n, *sandbox_tools(box), sandbox=object()) for n in "ab"],
            [["ask_a"], ["ask_b"]],
        ),
        (
            lambda box: [
                sandbox_tools(box)[2],
                _child("a", _child("b", make_load_skill_tool({}, box)), sandbox=object()),
            ],
            [["sandbox_read_file"], ["ask_a"]],
        ),
    ],
    ids=["read, then agent", "agent, then read", "another sandbox", "two agents", "nested skill"],
)
def test_tools_made_with_a_sandbox_share_it_with_child_agents(build, expected):
    agent = _child("caller", *build(object()))
    context = AgentContext(run_id="run", agent_name="caller")
    calls = [{"id": name, "name": name, "arguments": "{}"} for name in agent.tools]
    groups = group_tool_calls(calls, agent.tools, context)
    assert [[call["name"] for _, call in group] for group in groups] == expected
