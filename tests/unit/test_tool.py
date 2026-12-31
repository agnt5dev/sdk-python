"""
Tests for Tool component.

Tests cover:
- Tool creation with auto-schema extraction
- Manual schema definition
- Tool registration and discovery
- Schema extraction from type hints and docstrings
- Tool invocation
- Error handling
"""

import json

import pytest

from agnt5 import Context, tool
from agnt5.activation import (
    ActivationDecision,
    ActivationDecisionKind,
    ActivationKind,
    ActivationRecoveryPolicy,
    activation_id,
)
from agnt5.exceptions import ConfigurationError
from agnt5.tool import (
    Tool,
    ToolRegistry,
    _extract_schema_from_function,
    _python_type_to_json_schema,
)


@pytest.fixture(autouse=True)
def clear_registry():
    """Clear tool registry before each test."""
    ToolRegistry.clear()
    yield
    ToolRegistry.clear()


# Test Schema Type Conversion

def test_python_type_to_json_schema():
    """Test Python type to JSON schema type conversion."""
    assert _python_type_to_json_schema(str) == {"type": "string"}
    assert _python_type_to_json_schema(int) == {"type": "integer"}
    assert _python_type_to_json_schema(float) == {"type": "number"}
    assert _python_type_to_json_schema(bool) == {"type": "boolean"}
    # list without type args defaults to array of strings
    assert _python_type_to_json_schema(list) == {"type": "array", "items": {"type": "string"}}
    assert _python_type_to_json_schema(dict) == {"type": "object"}


def test_python_type_optional():
    """Test Optional type handling."""
    from typing import Optional

    # Optional[str] should resolve to string type
    result = _python_type_to_json_schema(Optional[str])
    assert result == {"type": "string"}


# Test Schema Extraction

def test_extract_schema_basic():
    """Test schema extraction from simple function."""
    def simple_func(ctx: Context, name: str, age: int) -> str:
        """A simple function.

        Args:
            name: Person's name
            age: Person's age
        """
        return f"{name} is {age}"

    schema = _extract_schema_from_function(simple_func)

    assert "input_schema" in schema
    input_schema = schema["input_schema"]

    # Check properties
    assert "name" in input_schema["properties"]
    assert input_schema["properties"]["name"]["type"] == "string"
    assert "Person's name" in input_schema["properties"]["name"]["description"]

    assert "age" in input_schema["properties"]
    assert input_schema["properties"]["age"]["type"] == "integer"

    # Check required fields
    assert set(input_schema["required"]) == {"name", "age"}


def test_extract_schema_omits_a_renamed_context_parameter():
    """The context the tool receives first is never a model-facing input."""

    def renamed(context: Context, query: str) -> str:
        return query

    input_schema = _extract_schema_from_function(renamed)["input_schema"]

    assert list(input_schema["properties"]) == ["query"]
    assert input_schema["required"] == ["query"]


def test_extract_schema_with_defaults():
    """Test schema extraction with default parameters."""
    def func_with_defaults(ctx: Context, query: str, limit: int = 10) -> list:
        """Function with defaults.

        Args:
            query: Search query
            limit: Maximum results
        """
        return []

    schema = _extract_schema_from_function(func_with_defaults)
    input_schema = schema["input_schema"]

    # Only 'query' should be required (limit has default)
    assert input_schema["required"] == ["query"]
    assert "limit" in input_schema["properties"]


def test_extract_schema_no_docstring():
    """Test schema extraction without docstring."""
    def no_doc_func(ctx: Context, param1: str, param2: int):
        return None

    schema = _extract_schema_from_function(no_doc_func)
    input_schema = schema["input_schema"]

    # Should still extract parameters
    assert "param1" in input_schema["properties"]
    assert "param2" in input_schema["properties"]

    # Descriptions will be empty
    assert input_schema["properties"]["param1"]["description"] == ""


# Test Tool Creation with @tool Decorator

def test_tool_decorator_auto_schema():
    """Test @tool decorator with auto_schema=True."""
    @tool
    def search_web(ctx: Context, query: str, max_results: int = 10) -> list:
        """Search the web for information.

        Args:
            query: The search query string
            max_results: Maximum number of results to return
        """
        return []

    assert "search_web" in ToolRegistry.list_names()

    tool_instance = ToolRegistry.get("search_web")
    assert tool_instance is not None
    assert tool_instance.name == "search_web"
    assert "Search the web" in tool_instance.description

    # Check schema
    schema = tool_instance.get_schema()
    assert "query" in schema["input_schema"]["properties"]
    assert schema["input_schema"]["required"] == ["query"]


def test_tool_decorator_custom_name():
    """Test @tool with custom name."""
    @tool(name="custom_search")
    def search_func(ctx: Context, query: str):
        """Search function."""
        return []

    assert "custom_search" in ToolRegistry.list_names()
    assert ToolRegistry.get("custom_search") is not None


def test_tool_decorator_custom_description():
    """Test @tool with custom description."""
    @tool(description="Custom description")
    def my_tool(ctx: Context, param: str):
        return None

    tool_instance = ToolRegistry.get("my_tool")
    assert tool_instance.description == "Custom description"


def test_tool_decorator_confirmation():
    """Test @tool with confirmation flag."""
    @tool(confirmation=True)
    def dangerous_tool(ctx: Context, action: str):
        """Perform dangerous action."""
        return "done"

    tool_instance = ToolRegistry.get("dangerous_tool")
    assert tool_instance.confirmation is True

    schema = tool_instance.get_schema()
    assert schema["requires_confirmation"] is True


def test_tool_decorator_sync_function():
    """Test @tool with sync function (auto-converts to async)."""
    @tool
    def sync_tool(ctx: Context, value: int) -> int:
        """A sync tool."""
        return value * 2

    tool_instance = ToolRegistry.get("sync_tool")
    assert tool_instance is not None

    # Handler should be async
    import asyncio
    assert asyncio.iscoroutinefunction(tool_instance.handler)


def test_tool_decorator_without_context_fails():
    """Test that @tool without Context parameter fails."""
    with pytest.raises(ConfigurationError, match="must have at least one parameter"):

        @tool
        def bad_tool():
            pass


def test_tool_decorator_wrong_first_param_fails():
    """Test that @tool with wrong first parameter fails."""
    with pytest.raises(ConfigurationError, match="first parameter must be 'ctx: Context'"):

        @tool
        def bad_tool(wrong_param: str):
            pass


# Test Tool Invocation

@pytest.mark.asyncio
async def test_tool_invocation():
    """Test invoking a tool."""
    @tool
    async def add_numbers(ctx: Context, a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    ctx = Context(run_id="test-123", correlation_id="corr-123", parent_correlation_id="parent-123")
    tool_instance = ToolRegistry.get("add_numbers")

    result = await tool_instance.invoke(ctx, a=5, b=3)
    assert result == 8


@pytest.mark.asyncio
async def test_eval_tool_fault_injection_from_runtime_metadata():
    """Eval target metadata can inject deterministic tool faults."""
    @tool
    async def search(ctx: Context, query: str) -> dict:
        return {"title": query}

    ctx = Context(
        run_id="test-123",
        correlation_id="corr-123",
        parent_correlation_id="parent-123",
        trace_metadata={
            "agnt5_eval_role": "target",
            "agnt5.eval.tool_faults": json.dumps([
                {
                    "tool": "search",
                    "error_code": "SIMULATED_TIMEOUT",
                    "message": "search timed out",
                    "times": 1,
                }
            ]),
        },
    )
    with pytest.raises(RuntimeError, match="SIMULATED_TIMEOUT: search timed out"):
        await search.invoke(ctx, query="first")
    assert await search.invoke(ctx, query="second") == {"title": "second"}

    non_target = Context(
        run_id="test-456",
        correlation_id="corr-456",
        parent_correlation_id="parent-456",
        trace_metadata={
            "agnt5_eval_role": "scorer",
            "agnt5.eval.tool_faults": json.dumps([{"tool": "search"}]),
        },
    )
    assert await search.invoke(non_target, query="safe") == {"title": "safe"}


@pytest.mark.asyncio
async def test_tool_invocation_with_context_access():
    """Test tool accessing context properties."""
    @tool
    async def context_aware_tool(ctx: Context, key: str, value: str) -> dict:
        """Tool that accesses context."""
        # Context provides run_id, component_type, etc.
        return {
            "run_id": ctx.run_id,
            "stored_key": key,
            "stored_value": value
        }

    ctx = Context(run_id="test-123", correlation_id="corr-123", parent_correlation_id="parent-123")
    tool_instance = ToolRegistry.get("context_aware_tool")

    result = await tool_instance.invoke(ctx, key="test_key", value="test_value")

    assert result["run_id"] == "test-123"
    assert result["stored_key"] == "test_key"
    assert result["stored_value"] == "test_value"


@pytest.mark.asyncio
async def test_tool_direct_call():
    """Test calling tool function directly."""
    @tool
    async def direct_call_tool(ctx: Context, message: str) -> str:
        """A tool for direct calling."""
        return f"Echo: {message}"

    ctx = Context(run_id="test-123", correlation_id="corr-123", parent_correlation_id="parent-123")

    # Call through wrapper
    result = await direct_call_tool(ctx, message="Hello")
    assert result == "Echo: Hello"


# Test Tool Registry

def test_tool_registry_registration():
    """Test tool registration."""
    @tool
    def tool1(ctx: Context, param: str):
        pass

    @tool
    def tool2(ctx: Context, param: int):
        pass

    assert len(ToolRegistry.list_names()) == 2
    assert "tool1" in ToolRegistry.list_names()
    assert "tool2" in ToolRegistry.list_names()


def test_tool_registry_get():
    """Test retrieving tools from registry."""
    @tool
    def my_tool(ctx: Context, param: str):
        """My tool."""
        pass

    retrieved = ToolRegistry.get("my_tool")
    assert retrieved is not None
    assert retrieved.name == "my_tool"

    missing = ToolRegistry.get("nonexistent")
    assert missing is None


def test_tool_registry_all():
    """Test getting all tools."""
    @tool
    def tool1(ctx: Context, p: str):
        pass

    @tool
    def tool2(ctx: Context, p: int):
        pass

    all_tools = ToolRegistry.all()
    assert len(all_tools) == 2
    assert "tool1" in all_tools
    assert "tool2" in all_tools


def test_tool_registry_clear():
    """Test clearing registry."""
    @tool
    def temp_tool(ctx: Context, p: str):
        pass

    assert len(ToolRegistry.list_names()) > 0

    ToolRegistry.clear()
    assert len(ToolRegistry.list_names()) == 0


def test_tool_registry_overwrite():
    """Test that registering same name overwrites the previous tool."""
    @tool(name="duplicate")
    def tool1(ctx: Context, p: str) -> str:
        """First tool."""
        return "tool1"

    @tool(name="duplicate")
    def tool2(ctx: Context, p: int) -> int:
        """Second tool."""
        return 42

    # Second registration should overwrite first
    retrieved = ToolRegistry.get("duplicate")
    assert retrieved is not None

    # Should be the second tool (returns int, not str)
    schema = retrieved.get_schema()
    assert "Second tool" in schema["description"]


# Test Manual Schema

def test_tool_manual_schema():
    """Test creating tool with manual schema."""
    manual_schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query"},
            "limit": {"type": "integer", "description": "Max results"}
        },
        "required": ["query"]
    }

    async def handler(ctx: Context, **kwargs):
        return kwargs

    tool_instance = Tool(
        name="manual_tool",
        description="Manually defined tool",
        handler=handler,
        input_schema=manual_schema,
        auto_schema=False
    )

    schema = tool_instance.get_schema()
    assert schema["input_schema"] == manual_schema
    assert schema["name"] == "manual_tool"


# Test Complex Type Annotations

def test_tool_with_list_type():
    """Test tool with List type annotation."""
    from typing import List

    @tool
    def process_items(ctx: Context, items: List[str]) -> int:
        """Process list of items.

        Args:
            items: List of items to process
        """
        return len(items)

    tool_instance = ToolRegistry.get("process_items")
    schema = tool_instance.get_schema()

    assert schema["input_schema"]["properties"]["items"]["type"] == "array"


def test_tool_with_dict_type():
    """Test tool with Dict type annotation."""
    from typing import Dict

    @tool
    def process_config(ctx: Context, config: Dict[str, str]) -> bool:
        """Process configuration.

        Args:
            config: Configuration dictionary
        """
        return True

    tool_instance = ToolRegistry.get("process_config")
    schema = tool_instance.get_schema()

    assert schema["input_schema"]["properties"]["config"]["type"] == "object"


def test_tool_with_optional_type():
    """Test tool with Optional type."""
    from typing import Optional

    @tool
    def optional_param(ctx: Context, required: str, optional: Optional[str] = None) -> str:
        """Tool with optional parameter.

        Args:
            required: Required parameter
            optional: Optional parameter
        """
        return required

    tool_instance = ToolRegistry.get("optional_param")
    schema = tool_instance.get_schema()

    # Only 'required' should be in required list
    assert schema["input_schema"]["required"] == ["required"]
    assert "optional" in schema["input_schema"]["properties"]


# Test Get Schema

def test_get_schema_format():
    """Test that get_schema returns correct format."""
    @tool(confirmation=True)
    def test_tool(ctx: Context, param: str) -> None:
        """Test tool for schema."""
        pass

    tool_instance = ToolRegistry.get("test_tool")
    schema = tool_instance.get_schema()

    # Check schema structure
    assert "name" in schema
    assert "description" in schema
    assert "input_schema" in schema
    assert "requires_confirmation" in schema

    assert schema["name"] == "test_tool"
    assert schema["requires_confirmation"] is True


# Test Edge Cases

def test_tool_no_parameters_except_context():
    """Test tool with only context parameter."""
    @tool
    def no_params(ctx: Context) -> str:
        """Tool with no parameters."""
        return "done"

    tool_instance = ToolRegistry.get("no_params")
    schema = tool_instance.get_schema()

    # Should have empty properties and required
    assert schema["input_schema"]["properties"] == {}
    assert schema["input_schema"]["required"] == []


def test_tool_complex_docstring():
    """Test tool with complex docstring."""
    @tool
    def complex_doc(ctx: Context, param1: str, param2: int) -> dict:
        """
        This is a complex tool with a detailed description.

        It does many things and has a long explanation.
        Multiple paragraphs are supported.

        Args:
            param1: First parameter with long description
                that spans multiple lines
            param2: Second parameter

        Returns:
            A dictionary with results

        Examples:
            >>> complex_doc(ctx, "test", 42)
            {"result": "success"}
        """
        return {}

    tool_instance = ToolRegistry.get("complex_doc")

    # Should extract first line as short description
    assert "complex tool" in tool_instance.description.lower()

    schema = tool_instance.get_schema()
    # Should have extracted parameter descriptions
    assert "param1" in schema["input_schema"]["properties"]
    assert "param2" in schema["input_schema"]["properties"]


# Additional Edge Cases

@pytest.mark.asyncio
async def test_tool_sync_function_execution():
    """Test that sync functions actually execute correctly when converted to async."""
    execution_log = []

    @tool
    def sync_execution_tool(ctx: Context, value: str) -> str:
        """Sync tool that logs execution."""
        execution_log.append(f"executed_{value}")
        return f"result_{value}"

    ctx = Context(run_id="test-123", correlation_id="corr-123", parent_correlation_id="parent-123")
    tool_instance = ToolRegistry.get("sync_execution_tool")

    result = await tool_instance.invoke(ctx, value="test")

    assert result == "result_test"
    assert "executed_test" in execution_log


def test_tool_with_any_type():
    """Test tool with Any type annotation."""
    from typing import Any

    @tool
    def any_type_tool(ctx: Context, data: Any) -> str:
        """Tool accepting any type.

        Args:
            data: Data of any type
        """
        return "processed"

    tool_instance = ToolRegistry.get("any_type_tool")
    schema = tool_instance.get_schema()

    # Any should default to string
    assert schema["input_schema"]["properties"]["data"]["type"] == "string"


def test_tool_decorator_returns_tool_instance():
    """Test that @tool decorator returns Tool instance directly."""
    @tool
    async def inspectable_tool(ctx: Context, param: str) -> str:
        """Inspectable tool."""
        return param

    # @tool decorator now returns Tool instance directly
    assert isinstance(inspectable_tool, Tool)
    assert inspectable_tool.name == "inspectable_tool"
    # Function metadata is copied to Tool
    assert inspectable_tool.__name__ == "inspectable_tool"
    assert inspectable_tool.__doc__ == "Inspectable tool."


@pytest.mark.asyncio
async def test_durable_tool_uses_provider_call_identity_and_exposes_downstream_key():
    class RecordingActivationClient:
        async def run(self, request, execute, **options):
            self.request = request
            self.options = options
            decision = ActivationDecision(
                kind=ActivationDecisionKind.EXECUTE,
                activation_id=activation_id(
                    request.project_id,
                    request.run_id,
                    request.parent_activation_id,
                    request.kind,
                    request.stable_key,
                ),
                attempt=1,
                accepted_journal_offset=7,
                fence_token=b"fence",
            )
            options["on_admitted"](decision)
            return await execute(), decision

    observed = {}

    @tool(recovery_policy="idempotent_retry")
    async def charge(ctx: Context, amount: int) -> dict:
        observed["activation"] = ctx.activation
        return {"amount": amount}

    ctx = Context(
        run_id="run-1",
        correlation_id="corr-1",
        parent_correlation_id="parent-1",
        trace_metadata={
            "durable_activation_v1": "true",
            "project_id": "project-1",
            "component_name": "billing-agent",
            "worker_session_id": "worker-session-1",
            "run_authority": "run-authority-1",
            "lease_authority": "lease-authority-1",
            "activation_definition_version": "v1",
            "activation_artifact_sha256": "00" * 32,
            "activation_definition_config": '["object",[]]',
        },
    )
    client = RecordingActivationClient()
    ctx._activation_client = client

    result = await charge.invoke_with_stable_key(
        ctx,
        {"amount": 42},
        stable_key="provider-call-7",
        tool_call_id="provider-call-7",
        iteration=2,
    )

    assert result == {"amount": 42}
    assert client.request.kind is ActivationKind.TOOL
    assert client.request.stable_key == "tool:charge:provider-call-7"
    assert client.request.display_name == "charge"
    assert json.loads(client.request.input_data) == {
        "name": "charge",
        "arguments": {"amount": 42},
        "tool_call_id": "provider-call-7",
        "iteration": 2,
    }
    assert client.options["latency_ms"]() >= 0
    assert charge._activation_enabled(ctx) is True
    assert client.request.recovery_policy is ActivationRecoveryPolicy.IDEMPOTENT_RETRY
    assert client.options["failure_error_code"] == "TOOL_FAILED"
    assert client.options["failure_retryable"] is True
    assert observed["activation"].idempotency_key == (
        f"agnt5:{observed['activation'].activation_id}"
    )
    assert ctx.activation is None


def test_tool_recovery_defaults_to_unknown_outcome_and_rejects_unknown_values():
    async def handler(ctx: Context) -> None:
        return None

    ordinary = Tool("ordinary", "", handler)
    assert ordinary.recovery_policy is ActivationRecoveryPolicy.UNKNOWN_OUTCOME
    with pytest.raises(ConfigurationError, match="Unsupported tool recovery policy"):
        Tool("bad", "", handler, recovery_policy="blind_retry")


def test_tool_without_return_type():
    """Test tool without return type annotation."""
    @tool
    def no_return_type(ctx: Context, param: str):
        """Tool without return type."""
        return "done"

    tool_instance = ToolRegistry.get("no_return_type")

    # Should still work, just no output_schema
    assert tool_instance is not None
    schema = tool_instance.get_schema()
    assert "input_schema" in schema


def test_activation_enabled_requires_durable_tool_and_negotiated_context():
    async def handler(ctx: Context) -> None:
        return None

    durable_ctx = Context(
        run_id="run-1",
        correlation_id="corr-1",
        parent_correlation_id="",
        trace_metadata={"durable_activation_v1": "true"},
    )
    durable_ctx._activation_client = object()
    plain_ctx = Context(run_id="run-1", correlation_id="corr-1", parent_correlation_id="")

    assert Tool("durable", "", handler)._activation_enabled(durable_ctx) is True
    assert Tool("durable", "", handler)._activation_enabled(plain_ctx) is False
    assert Tool("legacy", "", handler, durable=False)._activation_enabled(durable_ctx) is False


# Confirmation


def _confirmation_probe():
    calls = []

    @tool(confirmation=True)
    async def delete_record(ctx: Context, record_id: str) -> str:
        """Delete a record."""
        calls.append(record_id)
        return f"deleted {record_id}"

    return ToolRegistry.get("delete_record"), calls


def _workflow_ctx(answers, earlier=None):
    from agnt5.workflow import WorkflowContext, WorkflowEntity

    entity = WorkflowEntity(run_id="confirm-run")
    if earlier is not None:
        entity._completed_steps = dict(earlier._completed_steps)
        entity._step_events = list(earlier._step_events)
    for index, answer in enumerate(answers):
        if not entity.has_completed_step(f"user_response:confirm-run:{index}"):
            entity._pause_index = index
            entity.inject_user_response(answer)
    entity._pause_index = 0
    ctx = WorkflowContext(workflow_entity=entity, run_id="confirm-run")
    ctx._is_replay = bool(answers)
    return ctx


@pytest.mark.asyncio
async def test_confirmation_tool_pauses_before_running():
    from agnt5.exceptions import WaitingForUserInputException

    probe, calls = _confirmation_probe()
    ctx = _workflow_ctx([])

    with pytest.raises(WaitingForUserInputException):
        await probe.invoke(ctx, record_id="r1")

    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["approve", "approved"])
async def test_confirmation_tool_runs_once_approved(answer):
    probe, calls = _confirmation_probe()
    ctx = _workflow_ctx([answer, "next answer"])

    result = await probe.invoke(ctx, record_id="r1")

    assert result == "deleted r1"
    assert calls == ["r1"]
    # The approval used pause 0, so the workflow's next question reads pause 1.
    assert await ctx.wait_for_user("Next?") == "next answer"


@pytest.mark.asyncio
async def test_confirmation_tool_does_not_run_when_rejected():
    probe, calls = _confirmation_probe()
    ctx = _workflow_ctx(["reject"])

    result = await probe.invoke(ctx, record_id="r1")

    assert calls == []
    assert "rejected" in result


@pytest.mark.asyncio
async def test_confirmation_tool_without_a_workflow_refuses_to_run():
    probe, calls = _confirmation_probe()

    with pytest.raises(ConfigurationError, match="requires confirmation"):
        await probe.invoke(
            Context(run_id="plain-run", correlation_id="c", parent_correlation_id="p"),
            record_id="r1",
        )

    assert calls == []


@pytest.mark.asyncio
async def test_confirmation_from_an_agent_pauses_its_workflow():
    """An agent's context reaches the workflow through parent_context."""
    from types import SimpleNamespace

    probe, calls = _confirmation_probe()
    workflow_ctx = _workflow_ctx(["approve"])
    agent_ctx = SimpleNamespace(parent_context=workflow_ctx)

    async def execute():
        return "ran"

    result = await probe._run_confirmed(agent_ctx, {"record_id": "r1"}, execute)

    assert result == "ran"
    assert calls == []


@pytest.mark.asyncio
async def test_confirmation_inside_an_activation_refuses_to_run():
    """A pause inside a delegated agent or step would leave its activation open."""
    from agnt5.activation import (
        ActivationDecision,
        ActivationDecisionKind,
        _reset_current_activation,
        _set_current_activation,
    )

    probe, calls = _confirmation_probe()
    ctx = _workflow_ctx(["approve"])
    token = _set_current_activation(
        ActivationDecision(
            kind=ActivationDecisionKind.EXECUTE,
            activation_id="actv1_child",
            attempt=1,
            fence_token=b"fence",
            accepted_journal_offset=1,
        )
    )
    try:
        with pytest.raises(ConfigurationError, match="cannot pause yet"):
            await probe.invoke(ctx, record_id="r1")
    finally:
        _reset_current_activation(token)

    assert calls == []


def _resumed_ctx(first_ctx, answers):
    """A context for the resumed run: the first run's steps plus the answers."""
    return _workflow_ctx(answers, first_ctx._workflow_entity)


@pytest.mark.asyncio
async def test_confirmation_does_not_run_when_arguments_changed_after_approval():
    from agnt5.exceptions import WaitingForUserInputException

    probe, calls = _confirmation_probe()
    first = _workflow_ctx([])
    with pytest.raises(WaitingForUserInputException):
        await probe.invoke(first, record_id="r1")

    # The run resumes with the approval, and the model, asked again, proposes another record.
    result = await probe.invoke(_resumed_ctx(first, ["approve"]), record_id="r2")

    assert calls == []
    assert "differs from the one the user approved" in result


@pytest.mark.asyncio
async def test_confirmation_does_not_run_another_tool_the_model_picks_after_approval():
    from agnt5.exceptions import WaitingForUserInputException

    probe, calls = _confirmation_probe()

    @tool(confirmation=True)
    async def archive_record(ctx: Context, record_id: str) -> str:
        """Archive a record."""
        return f"archived {record_id}"

    first = _workflow_ctx([])
    with pytest.raises(WaitingForUserInputException):
        await ToolRegistry.get("archive_record").invoke(first, record_id="r1")

    result = await probe.invoke(_resumed_ctx(first, ["approve"]), record_id="r1")

    assert calls == []
    assert "differs from the one the user approved" in result


@pytest.mark.asyncio
async def test_approved_tool_does_not_run_again_when_a_later_approval_resumes():
    from agnt5.exceptions import WaitingForUserInputException

    probe, calls = _confirmation_probe()
    charges = []

    @tool(confirmation=True)
    async def charge(ctx: Context, amount: str) -> str:
        """Charge a card."""
        charges.append(amount)
        return f"charged {amount}"

    charge_tool = ToolRegistry.get("charge")

    async def workflow(ctx):
        await charge_tool.invoke(ctx, amount="10")
        return await probe.invoke(ctx, record_id="r1")

    first = _workflow_ctx([])
    with pytest.raises(WaitingForUserInputException):
        await workflow(first)

    second = _resumed_ctx(first, ["approve"])
    with pytest.raises(WaitingForUserInputException):
        await workflow(second)
    assert charges == ["10"]

    third = _resumed_ctx(second, ["approve", "approve"])
    assert await workflow(third) == "deleted r1"

    assert charges == ["10"]
    assert calls == ["r1"]


@pytest.mark.asyncio
async def test_confirmation_runs_on_resume_with_the_approved_arguments():
    from agnt5.exceptions import WaitingForUserInputException

    probe, calls = _confirmation_probe()
    first = _workflow_ctx([])
    with pytest.raises(WaitingForUserInputException):
        await probe.invoke(first, record_id="r1")

    result = await probe.invoke(_resumed_ctx(first, ["approve"]), record_id="r1")

    assert result == "deleted r1"
    assert calls == ["r1"]


@pytest.mark.asyncio
async def test_confirmation_inside_a_step_refuses_to_run():
    """A replayed step skips its pauses, so later pauses would read earlier answers."""
    probe, calls = _confirmation_probe()
    ctx = _workflow_ctx(["approve"])

    async def enclosing_step():
        return await probe.invoke(ctx, record_id="r1")

    with pytest.raises(ConfigurationError, match="cannot pause yet"):
        await ctx.step("cleanup", enclosing_step)

    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_class,arguments", [
    ("AskUserTool", {"question": "Which focus?"}),
    ("RequestApprovalTool", {"action": "Close the ticket"}),
])
async def test_built_in_pause_tools_inside_a_step_refuse_to_pause(tool_class, arguments):
    """A replayed step skips its pause, so a later approval would read this answer."""
    from agnt5.tool import AskUserTool, RequestApprovalTool

    classes = {"AskUserTool": AskUserTool, "RequestApprovalTool": RequestApprovalTool}
    ctx = _workflow_ctx([])
    pause_tool = classes[tool_class](ctx)

    async def intake():
        return await pause_tool.invoke(ctx, **arguments)

    with pytest.raises(ConfigurationError, match="cannot pause yet"):
        await ctx.step("intake", intake)


@pytest.mark.asyncio
async def test_confirmation_does_not_carry_an_approval_to_another_pause_position():
    from agnt5.exceptions import WaitingForUserInputException

    probe, calls = _confirmation_probe()
    first = _workflow_ctx([])
    with pytest.raises(WaitingForUserInputException):
        await first.wait_for_user("Start the cleanup?")

    second = _resumed_ctx(first, ["approve"])
    await second.wait_for_user("Start the cleanup?")
    with pytest.raises(WaitingForUserInputException):
        await probe.invoke(second, record_id="r1")

    # The deletion was rejected at pause 1, but the resumed model skips the
    # first question, so the deletion now reaches pause 0 and its approval.
    result = await probe.invoke(_resumed_ctx(second, ["approve", "reject"]), record_id="r1")

    assert calls == []
    assert "differs from the one the user approved" in result


@pytest.mark.asyncio
async def test_approved_tool_that_returned_nothing_does_not_run_again():
    from agnt5.exceptions import WaitingForUserInputException

    probe, calls = _confirmation_probe()
    sent = []

    @tool(confirmation=True)
    async def send_email(ctx: Context, to: str) -> None:
        """Send an email."""
        sent.append(to)

    send_tool = ToolRegistry.get("send_email")

    async def workflow(ctx):
        await send_tool.invoke(ctx, to="a@example.com")
        return await probe.invoke(ctx, record_id="r1")

    first = _workflow_ctx([])
    with pytest.raises(WaitingForUserInputException):
        await workflow(first)
    second = _resumed_ctx(first, ["approve"])
    with pytest.raises(WaitingForUserInputException):
        await workflow(second)
    third = _resumed_ctx(second, ["approve", "approve"])

    assert await workflow(third) == "deleted r1"
    assert sent == ["a@example.com"]
