"""
Tests for Workflow component.

Tests cover:
- Workflow registration with @workflow decorator
- Workflow execution with context
- Sequential and parallel orchestration
- Step invocation (ctx.step)
- Signal coordination
- Workflow registry
"""

import asyncio
from unittest.mock import Mock

import pytest

from agnt5 import (
    AgentContext,
    FunctionContext,
    FunctionRegistry,
    WorkflowContext,
    WorkflowRegistry,
    event,
    function,
    workflow,
)
from agnt5._state_adapter import with_state_context as with_entity_context
from agnt5.exceptions import WaitingForUserInputException
from agnt5.lm import GenerateResponse, Message
from agnt5.workflow import WorkflowEntity


@pytest.fixture(autouse=True)
def clear_registries():
    """Clear registries before each test."""
    WorkflowRegistry.clear()
    FunctionRegistry.clear()
    yield
    WorkflowRegistry.clear()
    FunctionRegistry.clear()


# Test Workflow Registration


def test_workflow_decorator():
    """Test @workflow decorator registers workflow."""

    @workflow
    async def simple_workflow(ctx: WorkflowContext, name: str) -> str:
        """Simple workflow."""
        return f"Hello, {name}"

    assert "simple_workflow" in WorkflowRegistry.list_names()
    config = WorkflowRegistry.get("simple_workflow")
    assert config is not None
    assert config.name == "simple_workflow"


def test_workflow_custom_name():
    """Test @workflow with custom name."""

    @workflow(name="custom_name")
    async def my_workflow(ctx: WorkflowContext) -> None:
        pass

    assert "custom_name" in WorkflowRegistry.list_names()
    assert WorkflowRegistry.get("custom_name") is not None


def test_workflow_event_triggers_registered():
    """Test workflow event trigger declarations."""

    @workflow(triggers=[event("user.created")])
    async def user_created(ctx: WorkflowContext) -> None:
        pass

    config = WorkflowRegistry.get("user_created")
    assert config is not None
    assert config.triggers is not None
    assert len(config.triggers) == 1
    assert config.triggers[0].trigger_type == "event"
    assert config.triggers[0].event_name == "user.created"


@pytest.mark.parametrize("field,value", [
    ("filter_expression", "true"),
    ("input_mapping", "data"),
    ("batch_window_ms", 1),
    ("delay_expression", "1s"),
])
def test_workflow_rejects_unsupported_trigger_options(field, value):
    trigger = event("created")
    setattr(trigger, field, value)
    with pytest.raises(ValueError, match=rf"{field}.*not supported"):
        @workflow(triggers=[trigger])
        async def unsupported(ctx: WorkflowContext) -> None:
            pass
    assert WorkflowRegistry.get("unsupported") is None


def test_workflow_decorator_wrong_signature():
    """Test @workflow fails without ctx parameter."""
    with pytest.raises(ValueError, match="must have 'ctx"):

        @workflow
        def bad_workflow(name: str):
            pass


def test_workflow_sync_function_converted():
    """Test sync workflow is converted to async."""

    @workflow
    def sync_workflow(ctx: WorkflowContext) -> str:
        """Sync workflow."""
        return "sync"

    config = WorkflowRegistry.get("sync_workflow")
    assert config is not None
    assert asyncio.iscoroutinefunction(config.handler)


@pytest.mark.asyncio
async def test_workflow_sync_function_runs_outside_event_loop():
    """A blocking sync workflow must not stall unrelated coroutines."""
    import threading

    entered = threading.Event()
    release = threading.Event()

    @workflow(name="sync_workflow_off_event_loop")
    def sync_workflow(ctx: WorkflowContext) -> str:
        entered.set()
        release.wait(timeout=1)
        return "sync"

    config = WorkflowRegistry.get("sync_workflow_off_event_loop")
    assert config is not None

    task = asyncio.create_task(config.handler(object()))
    assert await asyncio.to_thread(entered.wait, 0.5)

    # This assertion executes while the synchronous handler is still blocked,
    # proving that it is not occupying the event-loop thread.
    assert not task.done()
    release.set()
    assert await task == "sync"


# Test Workflow Execution


@pytest.mark.asyncio
async def test_workflow_execution_with_context():
    """Test workflow execution with provided context."""

    @workflow
    async def echo_workflow(ctx: WorkflowContext, message: str) -> str:
        """Echo workflow."""
        return f"Echo: {message}"

    # Use with_entity_context to set up state manager
    @with_entity_context
    async def run_test():
        # Create WorkflowEntity and WorkflowContext
        workflow_entity = WorkflowEntity(run_id="test-123")
        ctx = WorkflowContext(workflow_entity=workflow_entity, run_id="test-123")
        result = await echo_workflow(ctx, "Hello")
        assert result == "Echo: Hello"

    await run_test()


@pytest.mark.asyncio
async def test_workflow_execution_auto_context():
    """Test workflow auto-creates context if not provided."""

    @workflow
    async def auto_ctx_workflow(ctx: WorkflowContext) -> str:
        """Workflow with auto context."""
        assert ctx.run_id.startswith("workflow-")
        # WorkflowContext doesn't have component_type anymore
        return "done"

    # Call without context - should auto-create
    # Need entity context for WorkflowEntity
    @with_entity_context
    async def run_test():
        result = await auto_ctx_workflow()
        assert result == "done"

    await run_test()


@pytest.mark.asyncio
async def test_wait_for_user_logs_question_once_on_initial_pause():
    """Initial HITL pause logs the question exactly once."""
    workflow_entity = WorkflowEntity(run_id="hitl-run")
    ctx = WorkflowContext(workflow_entity=workflow_entity, run_id="hitl-run")
    question = "Review this plan"
    ctx._logger.info = Mock()

    with pytest.raises(WaitingForUserInputException):
        await ctx.wait_for_user(question)

    pause_logs = [
        call.args[0]
        for call in ctx._logger.info.call_args_list
        if "Pausing workflow for user input" in call.args[0]
    ]
    assert pause_logs == [f"⏸️  Pausing workflow for user input: {question}"]


@pytest.mark.asyncio
async def test_wait_for_user_replay_does_not_emit_pause_logs():
    """Cached HITL responses return during replay without normal pause output."""
    workflow_entity = WorkflowEntity(run_id="hitl-run")
    workflow_entity._completed_steps["user_response:hitl-run:0"] = "approve"
    ctx = WorkflowContext(workflow_entity=workflow_entity, run_id="hitl-run")
    ctx._is_replay = True
    ctx._logger.info = Mock()

    response = await ctx.wait_for_user("Review this plan")

    assert response == "approve"
    ctx._logger.info.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("sentinel", ["__skip__", "__skipped__"])
async def test_wait_for_user_replay_decodes_skip_sentinels(sentinel):
    workflow_entity = WorkflowEntity(run_id="hitl-run")
    workflow_entity._completed_steps["user_response:hitl-run:0"] = sentinel
    ctx = WorkflowContext(workflow_entity=workflow_entity, run_id="hitl-run")
    ctx._is_replay = True

    response = await ctx.wait_for_user("Optional input", skippable=True)

    assert response is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # A typed answer on its own.
        ("__custom__:Rust", "Rust"),
        # Ticked options plus typed text, in one multiselect answer.
        ('["ai","__custom__:Rust"]', '["ai","Rust"]'),
        ('["__custom__:only typed text"]', '["only typed text"]'),
        ('["web","__custom__:café, \\"quoted\\""]', '["web","café, \\"quoted\\""]'),
        # Arrays without a typed entry come back exactly as sent.
        ('["ai","web"]', '["ai","web"]'),
        ('["ai", "web"]', '["ai", "web"]'),
        ('["ai","mentions __custom__: inside"]', '["ai","mentions __custom__: inside"]'),
        ("[not json __custom__:x", "[not json __custom__:x"),
    ],
)
async def test_wait_for_user_replay_decodes_custom_answers(raw, expected):
    workflow_entity = WorkflowEntity(run_id="hitl-run")
    workflow_entity._completed_steps["user_response:hitl-run:0"] = raw
    ctx = WorkflowContext(workflow_entity=workflow_entity, run_id="hitl-run")
    ctx._is_replay = True

    response = await ctx.wait_for_user(
        "Which topics?",
        input_type="multiselect",
        options=[{"id": "ai", "label": "AI"}, {"id": "web", "label": "Web"}],
        allow_custom=True,
    )

    assert response == expected


@pytest.mark.asyncio
async def test_wait_for_user_decodes_typed_text_for_the_deprecated_choice_type():
    workflow_entity = WorkflowEntity(run_id="hitl-run")
    workflow_entity._completed_steps["user_response:hitl-run:0"] = '["ai","__custom__:Rust"]'
    ctx = WorkflowContext(workflow_entity=workflow_entity, run_id="hitl-run")
    ctx._is_replay = True

    with pytest.warns(DeprecationWarning):
        response = await ctx.wait_for_user(
            "Which topics?",
            input_type="choice",
            options=[{"id": "ai", "label": "AI"}],
            allow_custom=True,
        )

    assert response == '["ai","Rust"]'


@pytest.mark.asyncio
@pytest.mark.parametrize("input_type", ["text", "approval", "select"])
async def test_wait_for_user_keeps_a_literal_array_for_other_question_types(input_type):
    # A JSON array typed as the answer to any other question is the person's
    # own text, not ticked options: it comes back exactly as they sent it.
    raw = '["ai","__custom__:Rust"]'
    workflow_entity = WorkflowEntity(run_id="hitl-run")
    workflow_entity._completed_steps["user_response:hitl-run:0"] = raw
    ctx = WorkflowContext(workflow_entity=workflow_entity, run_id="hitl-run")
    ctx._is_replay = True

    response = await ctx.wait_for_user(
        "Anything else?",
        input_type=input_type,
        options=None if input_type == "text" else [{"id": "ai", "label": "AI"}],
        allow_custom=True,
    )

    assert response == raw


@pytest.mark.asyncio
async def test_workflow_state_management():
    """Test workflow can use context state."""

    @with_entity_context
    async def run_test():
        @workflow
        async def stateful_workflow(ctx: WorkflowContext, value: int) -> int:
            """Workflow with state."""
            ctx.state.set("value", value)
            ctx.state.set("doubled", value * 2)
            return ctx.state.get("doubled")

        # Create WorkflowEntity and WorkflowContext
        workflow_entity = WorkflowEntity(run_id="test-123")
        ctx = WorkflowContext(workflow_entity=workflow_entity, run_id="test-123")
        result = await stateful_workflow(ctx, 21)
        assert result == 42
        assert ctx.state.get("value") == 21

    await run_test()


# Test Sequential Execution


@pytest.mark.asyncio
async def test_workflow_sequential_tasks():
    """Test workflow with sequential task execution."""

    @function
    async def step1(ctx: FunctionContext) -> int:
        """First step."""
        return 1

    @function
    async def step2(ctx: FunctionContext, input: int) -> int:
        """Second step."""
        return input + 1

    @workflow
    async def sequential_workflow(ctx: WorkflowContext) -> int:
        """Sequential workflow."""
        result1 = await ctx.step(step1)
        result2 = await ctx.step(step2, input=result1)
        return result2

    @with_entity_context
    async def run_test():
        result = await sequential_workflow()
        assert result == 2

    await run_test()


# Test Parallel Execution


@pytest.mark.asyncio
async def test_workflow_parallel_tasks():
    """Test workflow with parallel execution using ctx.parallel()."""
    # Each task waits until both have started. Run in sequence, the first
    # would wait forever, so this proves concurrency without timing it:
    # wall-clock bounds flake on shared CI runners.
    started = 0
    both_started = asyncio.Event()

    async def meet() -> None:
        nonlocal started
        started += 1
        if started == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=5)

    @function
    async def fast_task(ctx: FunctionContext) -> str:
        """Fast task."""
        await meet()
        return "fast"

    @function
    async def slow_task(ctx: FunctionContext) -> str:
        """Slow task."""
        await meet()
        await asyncio.sleep(0.01)
        return "slow"

    @workflow
    async def parallel_workflow(ctx: WorkflowContext) -> list:
        """Parallel workflow."""
        results = await ctx.parallel(
            ctx.step(fast_task), ctx.step(slow_task)
        )
        return results

    @with_entity_context
    async def run_test():
        results = await parallel_workflow()
        # Results keep argument order, whatever order the tasks finish in.
        assert results == ["fast", "slow"]
        assert both_started.is_set()

    await run_test()


@pytest.mark.asyncio
async def test_workflow_gather_named():
    """Test workflow with named parallel execution using ctx.gather()."""

    @function
    async def task_a(ctx: FunctionContext) -> str:
        """Task A."""
        await asyncio.sleep(0.01)
        return "A"

    @function
    async def task_b(ctx: FunctionContext) -> str:
        """Task B."""
        await asyncio.sleep(0.01)
        return "B"

    @workflow
    async def gather_workflow(ctx: WorkflowContext) -> dict:
        """Workflow with gather."""
        results = await ctx.gather(
            first=ctx.step(task_a), second=ctx.step(task_b)
        )
        return results

    @with_entity_context
    async def run_test():
        results = await gather_workflow()
        assert results == {"first": "A", "second": "B"}

    await run_test()


# Test Complex Workflows


@pytest.mark.asyncio
async def test_workflow_conditional_logic():
    """Test workflow with conditional logic."""

    @function
    async def check_value(ctx: FunctionContext, value: int) -> bool:
        """Check if value is positive."""
        return value > 0

    @function
    async def process_positive(ctx: FunctionContext) -> str:
        """Process positive value."""
        return "positive"

    @function
    async def process_negative(ctx: FunctionContext) -> str:
        """Process negative value."""
        return "negative"

    @workflow
    async def conditional_workflow(ctx: WorkflowContext, value: int) -> str:
        """Conditional workflow."""
        is_positive = await ctx.step(check_value, input=value)

        if is_positive:
            result = await ctx.step(process_positive)
        else:
            result = await ctx.step(process_negative)

        return result

    @with_entity_context
    async def run_test():
        assert await conditional_workflow(value=10) == "positive"
        assert await conditional_workflow(value=-5) == "negative"

    await run_test()


@pytest.mark.asyncio
async def test_workflow_with_loops():
    """Test workflow with loops."""

    @function
    async def increment(ctx: FunctionContext, value: int) -> int:
        """Increment value."""
        return value + 1

    @workflow
    async def loop_workflow(ctx: WorkflowContext, iterations: int) -> int:
        """Workflow with loop."""
        value = 0
        for i in range(iterations):
            value = await ctx.step(increment, input=value)
        return value

    @with_entity_context
    async def run_test():
        result = await loop_workflow(iterations=5)
        assert result == 5

    await run_test()


# Test Workflow Registry


def test_workflow_registry_list():
    """Test WorkflowRegistry.list_names()."""

    @workflow
    def wf1(ctx: WorkflowContext):
        pass

    @workflow
    def wf2(ctx: WorkflowContext):
        pass

    names = WorkflowRegistry.list_names()
    assert len(names) == 2
    assert "wf1" in names
    assert "wf2" in names


def test_workflow_registry_get():
    """Test WorkflowRegistry.get()."""

    @workflow
    def my_workflow(ctx: WorkflowContext):
        """My workflow."""
        pass

    config = WorkflowRegistry.get("my_workflow")
    assert config is not None
    assert config.name == "my_workflow"

    missing = WorkflowRegistry.get("nonexistent")
    assert missing is None


def test_workflow_registry_all():
    """Test WorkflowRegistry.all()."""

    @workflow
    def wf1(ctx: WorkflowContext):
        pass

    @workflow
    def wf2(ctx: WorkflowContext):
        pass

    all_workflows = WorkflowRegistry.all()
    assert len(all_workflows) == 2
    assert "wf1" in all_workflows
    assert "wf2" in all_workflows


def test_workflow_registry_clear():
    """Test WorkflowRegistry.clear()."""

    @workflow
    def temp_workflow(ctx: WorkflowContext):
        pass

    assert len(WorkflowRegistry.list_names()) > 0

    WorkflowRegistry.clear()
    assert len(WorkflowRegistry.list_names()) == 0


def test_workflow_name_collision_detection():
    """Test that workflow name collisions are detected and raise error."""

    @workflow
    def process_order(ctx: WorkflowContext) -> None:
        """First workflow."""
        pass

    # Attempt to register another workflow with same name should fail
    with pytest.raises(ValueError, match="already registered"):
        @workflow
        def process_order(ctx: WorkflowContext) -> None:
            """Second workflow - should fail."""
            pass


def test_workflow_name_collision_with_custom_name():
    """Test collision detection with custom names."""

    @workflow(name="my_custom_workflow")
    def workflow_a(ctx: WorkflowContext) -> None:
        pass

    # Different function name but same workflow name should fail
    with pytest.raises(ValueError, match="already registered"):
        @workflow(name="my_custom_workflow")
        def workflow_b(ctx: WorkflowContext) -> None:
            pass


# Test Type-Safe Task Execution


@pytest.mark.asyncio
async def test_workflow_type_safe_task_call():
    """Test type-safe task execution with function reference."""

    @function
    async def multiply(ctx: FunctionContext, numbers: list, factor: int = 2) -> list:
        """Multiply numbers by factor."""
        return [n * factor for n in numbers]

    @workflow
    async def type_safe_workflow(ctx: WorkflowContext) -> list:
        """Workflow using type-safe task calls."""
        # Call with positional and keyword arguments
        result = await ctx.step(multiply, [1, 2, 3], factor=3)
        return result

    @with_entity_context
    async def run_test():
        result = await type_safe_workflow()
        assert result == [3, 6, 9]

    await run_test()


@pytest.mark.asyncio
async def test_workflow_steps_call_functions_written_without_ctx():
    """A @function without a ctx parameter runs as a step, however it is called."""

    @function(retries=5, backoff="exponential")
    async def shout(data: str) -> str:
        return data.upper()

    @function
    def add(a: int, b: int) -> int:
        return a + b

    @function
    async def ping() -> str:
        return "pong"

    @workflow
    async def no_ctx_steps(ctx: WorkflowContext) -> list:
        return [
            await ctx.step(shout, "positional"),
            await ctx.step(shout, input="input"),
            await ctx.step(shout, data="keyword"),
            await ctx.step(add, a=2, b=3),
            await ctx.step(ping),
            await ctx.step("shout", input="by-name"),
        ]

    @with_entity_context
    async def run_test():
        assert await no_ctx_steps() == [
            "POSITIONAL",
            "INPUT",
            "KEYWORD",
            5,
            "pong",
            "BY-NAME",
        ]

    await run_test()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["batch", "map"])
async def test_removed_batch_and_map_point_to_step_with_gather(method: str):
    """ctx.batch() and ctx.map() are gone; calling them says what to use instead."""

    @function
    async def double(x: int) -> int:
        return x * 2

    @workflow
    async def fan_out(ctx: WorkflowContext) -> str:
        with pytest.raises(AttributeError) as caught:
            await getattr(ctx, method)(double, [{"x": 1}, {"x": 2}])
        assert not isinstance(caught.value, ImportError)
        return str(caught.value)

    @with_entity_context
    async def run_test():
        message = await fan_out()
        assert f"WorkflowContext.{method}() was removed" in message
        assert (
            'asyncio.gather(*(ctx.step(fn, **item, key=f"item-{i}") '
            "for i, item in enumerate(items)))"
        ) in message
        assert "ctx.parallel(" in message

    await run_test()


@pytest.mark.parametrize("method", ["batch", "map"])
def test_removed_batch_and_map_are_typed_methods(method: str):
    """Explicit methods keep type checkers and attribute suggestions working."""
    import typing

    assert "__getattr__" not in WorkflowContext.__dict__
    assert typing.get_type_hints(getattr(WorkflowContext, method))["return"] is typing.NoReturn


@pytest.mark.asyncio
async def test_step_with_gather_replaces_batch():
    """The replacement the error names runs each item as its own keyed step."""

    @function
    async def double(x: int) -> int:
        return x * 2

    items = [{"x": 1}, {"x": 2}, {"x": 3}]

    @workflow
    async def fan_out(ctx: WorkflowContext) -> list:
        gathered = await asyncio.gather(
            *(ctx.step(double, **item, key=f"item-{i}") for i, item in enumerate(items))
        )
        parallel = await ctx.parallel(
            *(ctx.step(double, **item, key=f"again-{i}") for i, item in enumerate(items))
        )
        return list(gathered) + parallel

    @with_entity_context
    async def run_test():
        assert await fan_out() == [2, 4, 6, 2, 4, 6]

    await run_test()


@pytest.mark.asyncio
async def test_workflow_step_function_propagates_trace_metadata_to_agent_memoization():
    """Stepped @function contexts must keep routing metadata for nested agent caches."""
    trace_metadata = {
        "project_id": "project-503",
        "tenant_id": "tenant-503",
        "deployment_id": "deployment-503",
    }

    class RecordingCheckpointClient:
        def __init__(self) -> None:
            self.completed: list[dict] = []

        async def step_completed(
            self,
            tenant_id,
            run_id,
            step_key,
            step_name,
            step_type,
            output_payload,
        ):
            self.completed.append(
                {
                    "tenant_id": tenant_id,
                    "run_id": run_id,
                    "step_key": step_key,
                    "step_name": step_name,
                    "step_type": step_type,
                    "output_payload": output_payload,
                }
            )

    checkpoint_client = RecordingCheckpointClient()
    seen: dict[str, object] = {}

    @function
    async def conduct_research(ctx: FunctionContext) -> str:
        seen["function_trace_metadata"] = ctx._trace_metadata

        agent_ctx = AgentContext(
            run_id=ctx.run_id,
            agent_name="ResearchAgent",
            parent_context=ctx,
            runtime_context=getattr(ctx, "_runtime_context", None),
            trace_metadata=getattr(ctx, "_trace_metadata", None),
        )
        seen["agent_trace_metadata"] = agent_ctx._trace_metadata

        assert agent_ctx._memo is not None
        agent_ctx._memo._checkpoint_client = checkpoint_client
        agent_ctx._memo._connected = True

        lm_key, lm_hash = agent_ctx._memo.lm_call_key(
            "mock",
            [Message.user("topic")],
            {},
        )
        tool_key, tool_hash = agent_ctx._memo.tool_call_key(
            "wikipedia_search_tool",
            {"query": "topic"},
        )

        await agent_ctx._memo.cache_lm_result(
            lm_key,
            lm_hash,
            GenerateResponse(text="research draft"),
        )
        await agent_ctx._memo.cache_tool_result(
            tool_key,
            tool_hash,
            {"result": "source"},
        )

        seen["memo_keys"] = [lm_key, tool_key]
        return "done"

    @workflow
    async def research_workflow(ctx: WorkflowContext) -> str:
        return await ctx.step(conduct_research)

    @with_entity_context
    async def run_test():
        workflow_entity = WorkflowEntity(run_id="run-503")
        ctx = WorkflowContext(
            workflow_entity=workflow_entity,
            run_id="run-503",
            trace_metadata=trace_metadata,
        )

        result = await research_workflow(ctx)

        assert result == "done"
        assert seen["function_trace_metadata"] == trace_metadata
        assert seen["agent_trace_metadata"] == trace_metadata
        assert seen["memo_keys"] == [
            "step.conduct_research_0.0.agent.ResearchAgent.0.lm.0",
            "step.conduct_research_0.0.agent.ResearchAgent.0.tool.wikipedia_search_tool.0",
        ]
        assert [call["tenant_id"] for call in checkpoint_client.completed] == [
            "project-503",
            "project-503",
        ]
        assert [call["step_type"] for call in checkpoint_client.completed] == ["llm", "tool"]

    await run_test()


@pytest.mark.asyncio
async def test_workflow_legacy_string_task_call():
    """Test backward-compatible string-based task execution."""

    @function
    async def process(ctx: FunctionContext, data: dict) -> str:
        """Process data."""
        return f"Processed: {data['value']}"

    @workflow
    async def legacy_workflow(ctx: WorkflowContext) -> str:
        """Workflow using legacy string-based calls."""
        # Legacy pattern with input parameter
        result = await ctx.step("process", input={"value": "test"})
        return result

    @with_entity_context
    async def run_test():
        result = await legacy_workflow()
        assert result == "Processed: test"

    await run_test()


@pytest.mark.asyncio
async def test_workflow_task_with_non_decorated_function():
    """Test that calling non-decorated function raises clear error."""

    async def not_decorated(ctx: FunctionContext) -> str:
        return "not decorated"

    @workflow
    async def broken_workflow(ctx: WorkflowContext) -> None:
        """Workflow calling non-decorated function."""
        await ctx.step(not_decorated)

    @with_entity_context
    async def run_test():
        with pytest.raises(ValueError, match="not a registered @function"):
            await broken_workflow()

    await run_test()


# Test Error Handling


@pytest.mark.asyncio
async def test_workflow_function_not_found():
    """Test workflow fails when function not found."""

    @workflow
    async def broken_workflow(ctx: WorkflowContext) -> None:
        """Workflow calling missing function."""
        await ctx.step("missing_function")

    @with_entity_context
    async def run_test():
        with pytest.raises(ValueError, match="not found in registry"):
            await broken_workflow()

    await run_test()


@pytest.mark.asyncio
async def test_workflow_function_error_propagation():
    """Test errors in functions propagate to workflow."""

    @function
    async def failing_function(ctx: FunctionContext) -> None:
        """Function that raises error."""
        raise ValueError("Function failed")

    @workflow
    async def error_workflow(ctx: WorkflowContext) -> None:
        """Workflow calling failing function."""
        await ctx.step(failing_function)

    @with_entity_context
    async def run_test():
        with pytest.raises(ValueError, match="Function failed"):
            await error_workflow()

    await run_test()


# Test ctx.step() Checkpoint Functionality


@pytest.mark.asyncio
async def test_workflow_step_checkpoint():
    """Test ctx.step() for checkpointing expensive operations."""

    @workflow
    async def checkpoint_workflow(ctx: WorkflowContext) -> dict:
        """Workflow with checkpoints."""
        # Expensive operation that shouldn't be re-executed on retry
        result1 = await ctx.step("load_data", expensive_load())
        result2 = await ctx.step("transform", expensive_transform(result1))
        return {"result": result2}

    async def expensive_load():
        await asyncio.sleep(0.01)
        return {"data": [1, 2, 3]}

    async def expensive_transform(data):
        await asyncio.sleep(0.01)
        return {"transformed": len(data["data"])}

    @with_entity_context
    async def run_test():
        result = await checkpoint_workflow()
        assert result["result"]["transformed"] == 3

    await run_test()


@pytest.mark.asyncio
async def test_workflow_step_with_function():
    """Test ctx.step() with a function instead of awaitable."""

    @workflow
    async def step_func_workflow(ctx: WorkflowContext) -> int:
        """Workflow using step with function."""
        async def compute_value():
            await asyncio.sleep(0.01)
            return 42

        value = await ctx.step("compute", compute_value)
        return value

    @with_entity_context
    async def run_test():
        result = await step_func_workflow()
        assert result == 42

    await run_test()


@pytest.mark.asyncio
async def test_workflow_step_replay():
    """Test that completed steps are replayed from cache."""

    execution_log = []

    @workflow
    async def replay_workflow(ctx: WorkflowContext) -> str:
        """Workflow that tracks step execution."""
        # First step
        async def step1():
            execution_log.append("step1_executed")
            return "result1"

        result1 = await ctx.step("step1", step1())

        # Second step
        async def step2():
            execution_log.append("step2_executed")
            return "result2"

        result2 = await ctx.step("step2", step2())

        return f"{result1}:{result2}"

    @with_entity_context
    async def run_test():
        # First execution - both steps should execute
        execution_log.clear()
        result = await replay_workflow()
        assert result == "result1:result2"
        assert len(execution_log) == 2
        assert "step1_executed" in execution_log
        assert "step2_executed" in execution_log

    await run_test()


# Test Workflow State Tracking


@pytest.mark.asyncio
async def test_workflow_state_change_tracking():
    """Test that WorkflowState tracks all state changes."""

    @workflow
    async def tracked_workflow(ctx: WorkflowContext) -> list:
        """Workflow with state tracking."""
        ctx.state.set("step1", "completed")
        ctx.state.set("step2", "completed")
        ctx.state.delete("step1")
        ctx.state.set("step3", "completed")

        # Access workflow entity to check state changes
        # (This is internal tracking for debugging/audit)
        return ["done"]

    @with_entity_context
    async def run_test():
        workflow_entity = WorkflowEntity(run_id="test-tracking")
        ctx = WorkflowContext(workflow_entity=workflow_entity, run_id="test-tracking")
        await tracked_workflow(ctx)

        # Verify state changes were tracked
        assert len(workflow_entity._state_changes) >= 3  # At least 3 changes

    await run_test()


# Test Type-Safe Task API Edge Cases


@pytest.mark.asyncio
async def test_workflow_type_safe_task_multiple_args():
    """Test type-safe task with multiple positional and keyword args."""

    @function
    async def combine_data(
        ctx: FunctionContext,
        values: list,
        multiplier: int,
        offset: int = 0,
        prefix: str = ""
    ) -> dict:
        """Combine data with various parameters."""
        result = [v * multiplier + offset for v in values]
        return {"prefix": prefix, "values": result}

    @workflow
    async def multi_arg_workflow(ctx: WorkflowContext) -> dict:
        """Workflow with multi-argument task."""
        result = await ctx.step(
            combine_data,
            [1, 2, 3],
            2,
            offset=10,
            prefix="test"
        )
        return result

    @with_entity_context
    async def run_test():
        result = await multi_arg_workflow()
        assert result["prefix"] == "test"
        assert result["values"] == [12, 14, 16]  # [1*2+10, 2*2+10, 3*2+10]

    await run_test()


@pytest.mark.asyncio
async def test_workflow_mixed_task_calling_styles():
    """Test mixing type-safe and legacy task calls in same workflow."""

    @function
    async def func1(ctx: FunctionContext, value: int) -> int:
        """First function."""
        return value * 2

    @function
    async def func2(ctx: FunctionContext, data: dict) -> str:
        """Second function."""
        return f"Result: {data['num']}"

    @workflow
    async def mixed_workflow(ctx: WorkflowContext) -> str:
        """Workflow mixing calling styles."""
        # Type-safe call
        result1 = await ctx.step(func1, 5)

        # Legacy call
        result2 = await ctx.step("func2", input={"num": result1})

        return result2

    @with_entity_context
    async def run_test():
        result = await mixed_workflow()
        assert result == "Result: 10"

    await run_test()


# Test Workflow Chat Mode


@pytest.mark.asyncio
async def test_workflow_chat_mode():
    """Test workflow with chat=True metadata."""

    @workflow(chat=True)
    async def chat_workflow(ctx: WorkflowContext, message: str) -> dict:
        """Chat workflow."""
        # Initialize conversation
        if not ctx.state.get("messages"):
            ctx.state.set("messages", [])

        # Add message
        messages = ctx.state.get("messages")
        messages.append({"role": "user", "content": message})
        ctx.state.set("messages", messages)

        return {"turn": len(messages), "message": message}

    # Verify chat metadata was set
    config = WorkflowRegistry.get("chat_workflow")
    assert config is not None
    assert config.metadata.get("chat") == "true"

    @with_entity_context
    async def run_test():
        workflow_entity = WorkflowEntity(run_id="chat-session")
        ctx = WorkflowContext(workflow_entity=workflow_entity, run_id="chat-session")

        # First turn
        result1 = await chat_workflow(ctx, "Hello")
        assert result1["turn"] == 1

        # Second turn (state persists)
        result2 = await chat_workflow(ctx, "How are you?")
        assert result2["turn"] == 2

    await run_test()


# Test Workflow Step Completion Tracking


@pytest.mark.asyncio
async def test_workflow_step_completion_record():
    """Test that workflow tracks step completions correctly."""

    @function
    async def step_func(ctx: FunctionContext, value: int) -> int:
        """Simple step function."""
        return value + 1

    @workflow
    async def tracking_workflow(ctx: WorkflowContext) -> int:
        """Workflow that records step completions."""
        result1 = await ctx.step(step_func, 1)
        result2 = await ctx.step(step_func, result1)
        result3 = await ctx.step(step_func, result2)
        return result3

    @with_entity_context
    async def run_test():
        workflow_entity = WorkflowEntity(run_id="test-steps")
        ctx = WorkflowContext(workflow_entity=workflow_entity, run_id="test-steps")

        result = await tracking_workflow(ctx)
        assert result == 4  # 1+1+1+1

        # Check step events were recorded
        assert len(workflow_entity._step_events) == 3

        # Check completed steps cache
        assert len(workflow_entity._completed_steps) == 3

    await run_test()


# Test Workflow Error Recovery


@pytest.mark.asyncio
async def test_workflow_partial_completion():
    """Test workflow state after partial completion (before error)."""

    @function
    async def success_step(ctx: FunctionContext) -> str:
        """Step that succeeds."""
        return "success"

    @function
    async def failing_step(ctx: FunctionContext) -> None:
        """Step that fails."""
        raise ValueError("Step failed")

    @workflow
    async def partial_workflow(ctx: WorkflowContext) -> None:
        """Workflow that fails partway through."""
        await ctx.step(success_step)
        await ctx.step(failing_step)  # This will fail

    @with_entity_context
    async def run_test():
        workflow_entity = WorkflowEntity(run_id="partial")
        ctx = WorkflowContext(workflow_entity=workflow_entity, run_id="partial")

        with pytest.raises(ValueError, match="Step failed"):
            await partial_workflow(ctx)

        # First step should be recorded as completed
        assert len(workflow_entity._completed_steps) == 1

    await run_test()


# Test Complex Workflow Patterns


@pytest.mark.asyncio
async def test_workflow_fan_out_fan_in():
    """Test fan-out/fan-in pattern with parallel tasks."""

    @function
    async def process_item(ctx: FunctionContext, item: int) -> int:
        """Process single item."""
        await asyncio.sleep(0.01)
        return item * 2

    @function
    async def aggregate_results(ctx: FunctionContext, results: list) -> int:
        """Aggregate results."""
        return sum(results)

    @workflow
    async def fan_out_fan_in_workflow(ctx: WorkflowContext) -> int:
        """Fan-out/fan-in workflow pattern."""
        # Fan out - process items in parallel
        items = [1, 2, 3, 4, 5]
        results = await ctx.parallel(*[
            ctx.step(process_item, item)
            for item in items
        ])

        # Fan in - aggregate results
        total = await ctx.step(aggregate_results, results)
        return total

    @with_entity_context
    async def run_test():
        result = await fan_out_fan_in_workflow()
        assert result == 30  # (1+2+3+4+5) * 2

    await run_test()


@pytest.mark.asyncio
async def test_workflow_nested_state():
    """Test workflow with nested state structures."""

    @workflow
    async def nested_state_workflow(ctx: WorkflowContext) -> dict:
        """Workflow with complex nested state."""
        ctx.state.set("config", {
            "settings": {
                "timeout": 30,
                "retries": 3
            },
            "metadata": {
                "version": "1.0",
                "environment": "test"
            }
        })

        config = ctx.state.get("config")
        return {
            "timeout": config["settings"]["timeout"],
            "version": config["metadata"]["version"]
        }

    @with_entity_context
    async def run_test():
        result = await nested_state_workflow()
        assert result["timeout"] == 30
        assert result["version"] == "1.0"

    await run_test()


@pytest.mark.asyncio
async def test_replayed_ask_user_tool_keeps_later_pauses_on_their_own_answers():
    """A cached ask_user result must not skip the pause it answered.

    If the tool's saved result were returned, wait_for_user would not run, the
    pause counter would stay behind, and the next pause would read this answer.
    """
    from unittest.mock import AsyncMock

    from agnt5.tool import AskUserTool

    workflow_entity = WorkflowEntity(run_id="hitl-run")
    workflow_entity._completed_steps["user_response:hitl-run:0"] = "solar"
    workflow_entity._completed_steps["user_response:hitl-run:1"] = "approve"
    ctx = WorkflowContext(workflow_entity=workflow_entity, run_id="hitl-run")
    ctx._is_replay = True
    ctx._memo = Mock()
    ctx._memo.tool_call_key = Mock(return_value=("tool.ask_user.0", "hash"))
    ctx._memo.get_cached_tool_result = AsyncMock(return_value=(True, "solar"))

    focus = await AskUserTool(ctx).invoke(ctx, question="Which focus?")
    decision = await ctx.wait_for_user("Publish?", input_type="approval")

    assert focus == "solar"
    assert decision == "approve"
    ctx._memo.get_cached_tool_result.assert_not_called()


@pytest.mark.asyncio
async def test_replayed_earlier_pause_does_not_take_the_resumed_pause_ids():
    """Only the pause this resume answered reuses its saved step name and ID."""
    workflow_entity = WorkflowEntity(run_id="hitl-run")
    workflow_entity._completed_steps["user_response:hitl-run:0"] = "intake"
    workflow_entity._completed_steps["user_response:hitl-run:1"] = "approve"
    workflow_entity._resumed_pause_index = 1
    workflow_entity._resumed_step_name = "wait_for_user_1"
    workflow_entity._resumed_step_correlation_id = "cid-pause-1"
    ctx = WorkflowContext(workflow_entity=workflow_entity, run_id="hitl-run")
    ctx._is_replay = True
    emitted = []

    async def capture(event):
        emitted.append(event)

    ctx.emit_async = capture

    await ctx.wait_for_user("Intake?")
    await ctx.wait_for_user("Publish?")

    completed = [
        (e.name, e.correlation_id, e.output_data["result"])
        for e in emitted
        if getattr(e, "output_data", None) and "result" in e.output_data
    ]
    assert completed == [("wait_for_user_1", "cid-pause-1", "approve")]


@pytest.mark.asyncio
async def test_resume_reports_only_the_pause_it_answered():
    """Earlier pauses replay their answers without emitting events again."""
    workflow_entity = WorkflowEntity(run_id="hitl-run")
    for index, answer in enumerate(["intake", "__skipped__", "approve", "2"]):
        workflow_entity._completed_steps[f"user_response:hitl-run:{index}"] = answer
    workflow_entity._resumed_pause_index = 3
    workflow_entity._resumed_step_name = "wait_for_user_3"
    workflow_entity._resumed_step_correlation_id = "cid-pause-3"
    ctx = WorkflowContext(workflow_entity=workflow_entity, run_id="hitl-run")
    ctx._is_replay = True
    emitted = []

    async def capture(event):
        emitted.append(event)

    ctx.emit_async = capture

    answers = [await ctx.wait_for_user(f"Question {i}?") for i in range(4)]

    assert answers == ["intake", None, "approve", "2"]
    resumed = [e for e in emitted if type(e).__name__ == "Resumed"]
    completed = [e for e in emitted if getattr(e, "output_data", None)]
    assert len(resumed) == 1
    assert resumed[0].resume_data == {"response": "2", "pause_index": 3}
    assert [(e.name, e.correlation_id) for e in completed] == [("wait_for_user_3", "cid-pause-3")]


@pytest.mark.asyncio
async def test_replay_without_an_answer_emits_no_pause_events():
    """A resume that answered no pause, such as a timer firing, replays silently."""
    workflow_entity = WorkflowEntity(run_id="hitl-run")
    workflow_entity._completed_steps["user_response:hitl-run:0"] = "intake"
    workflow_entity._completed_steps["user_response:hitl-run:1"] = "approve"
    ctx = WorkflowContext(workflow_entity=workflow_entity, run_id="hitl-run")
    ctx._is_replay = True
    emitted = []

    async def capture(event):
        emitted.append(event)

    ctx.emit_async = capture

    assert await ctx.wait_for_user("Intake?") == "intake"
    assert await ctx.wait_for_user("Publish?") == "approve"
    assert emitted == []
