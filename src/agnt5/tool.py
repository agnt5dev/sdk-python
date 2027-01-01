"""
Tool component for Agent capabilities with automatic schema extraction.

Tools extend what agents can do by providing structured interfaces to functions,
with automatic schema generation from Python type hints and docstrings.
"""

import asyncio
import functools
import inspect
import json
import time
import weakref
from contextlib import nullcontext
from dataclasses import dataclass
from types import CodeType
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    TypeVar,
    get_args,
    get_origin,
)

from docstring_parser import parse as parse_docstring

from . import _questions
from ._capture import span_payload_policy
from ._connected_accounts import _strings, run_plain_handler, running_tool
from ._context_param import context_parameter_name
from ._serialization import deserialize, serialize
from ._step_state import changes_of_step
from ._telemetry import setup_module_logger
from .activation import (
    ActivationKind,
    ActivationOrigin,
    ActivationRecoveryPolicy,
    _reset_current_activation,
    _set_current_activation,
    activation_request_from_context,
    current_activation,
    enclosing_frame,
)
from .context import Context, set_current_context
from .exceptions import (
    ConfigurationError,
    ToolCannotPauseError,
    ToolPolicyError,
    WaitingForUserInputException,
)

if TYPE_CHECKING:
    from .workflow import WorkflowContext

logger = setup_module_logger(__name__)

T = TypeVar("T")
ToolHandler = Callable[..., Awaitable[T]]


def _coerce_recovery_policy(
    value: ActivationRecoveryPolicy | str,
) -> ActivationRecoveryPolicy:
    if isinstance(value, ActivationRecoveryPolicy):
        return value
    normalized = value.strip().lower()
    mapping = {
        "idempotent_retry": ActivationRecoveryPolicy.IDEMPOTENT_RETRY,
        "durable_steps": ActivationRecoveryPolicy.DURABLE_STEPS,
        "unknown_outcome": ActivationRecoveryPolicy.UNKNOWN_OUTCOME,
        "compensate": ActivationRecoveryPolicy.COMPENSATE,
        "fail": ActivationRecoveryPolicy.FAIL,
    }
    try:
        return mapping[normalized]
    except KeyError as error:
        raise ConfigurationError(f"Unsupported tool recovery policy: {value!r}") from error


def _consume_eval_tool_fault(ctx: Context, tool_name: str) -> Optional[str]:
    metadata = getattr(ctx, "_trace_metadata", None) or getattr(ctx, "metadata", None) or {}
    if not isinstance(metadata, dict) or metadata.get("agnt5_eval_role") != "target":
        return None
    raw = metadata.get("agnt5.eval.tool_faults") or metadata.get("agnt5_eval_tool_faults")
    if not raw:
        return None
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(parsed, list):
        return None

    counts = getattr(ctx, "_eval_tool_fault_counts", None)
    if counts is None:
        counts = {}
        setattr(ctx, "_eval_tool_fault_counts", counts)
    call_count = int(counts.get(tool_name, 0))
    counts[tool_name] = call_count + 1

    for spec in parsed:
        if not isinstance(spec, dict):
            continue
        candidate = str(spec.get("tool") or spec.get("name") or "").strip()
        if candidate != tool_name:
            continue
        after_calls = _nonnegative_int(spec.get("after_calls", spec.get("afterCalls", 0)), 0)
        times = _nonnegative_int(spec.get("times", 1), 1)
        if call_count < after_calls or call_count >= after_calls + times:
            continue
        code = str(
            spec.get("error_code") or spec.get("errorCode") or "AGNT5_EVAL_TOOL_FAULT"
        ).strip()
        message = str(spec.get("message") or f"simulated eval tool fault for {tool_name}").strip()
        return f"{code}: {message}"
    return None


def _cannot_pause_here(workflow_ctx: Any) -> bool:
    """Whether a pause here could not be replayed correctly by a resumed run.

    Inside a durable activation, such as a delegated agent, a pause would
    leave that activation open and the resumed run would wait on it forever.
    Inside a step, a later replay returns the step's cached result without
    asking again, so the pause count falls behind and later pauses read
    earlier answers.
    """
    from .step import in_declared_step

    return bool(
        current_activation() is not None
        or getattr(workflow_ctx, "_step_event_stack", None)
        or in_declared_step()
    )


def _require_pause_boundary(workflow_ctx: Any, what: str, tool_name: str) -> None:
    """Refuse a tool's pause where a resumed run can't replay it correctly."""
    if _cannot_pause_here(workflow_ctx):
        raise ToolCannotPauseError(
            f"{what} pauses the run for a person, but it was called inside a "
            "delegated agent or a step, which cannot pause yet. Run the agent "
            "that uses this tool, or call the tool, from the workflow body "
            "between steps, and give the tool to the top-level agent.",
            tool_name=tool_name,
        )


def _pause_context_for(tool: Any, ctx: Any) -> Any:
    """The workflow context ``tool`` would pause in, if there is one."""
    # Only the built-in tools take a workflow context of their own.
    if getattr(tool, "waits_for_user", False):
        explicit = getattr(tool, "context", None)
        if explicit is not None:
            return explicit
    return _find_workflow_context(ctx)


TOOL_POLICY_STAMP = "confirmation_only"
TOOL_POLICY_CAPABILITY = "tool_policy_v1"


def tool_policy_decides(tool: Any, ctx: Any) -> bool:
    """Whether the platform, not this worker, decides ``tool``'s calls here.

    True for a ``confirmation=True`` durable tool in a keyed agent's turn whose
    run was started with the tool policy on, on a worker session that
    negotiated the policy's outcomes. The run's stamp decides, not the mode at
    the time of the call, so a run started under the policy keeps it after the
    mode is turned off. Everywhere else ``confirmation=True`` keeps today's
    behavior.
    """
    if not getattr(tool, "confirmation", False) or getattr(tool, "waits_for_user", False):
        return False
    metadata = getattr(ctx, "_trace_metadata", None) or {}
    if (
        metadata.get("tool_policy") != TOOL_POLICY_STAMP
        or metadata.get(TOOL_POLICY_CAPABILITY) != "true"
        # Only a pulled job ends on a committed wait without writing its own
        # pause, so a pushed one keeps today's behavior.
        or metadata.get("dispatch_mode") != "pull"
    ):
        return False
    activation_enabled = getattr(tool, "_activation_enabled", None)
    if activation_enabled is None or not activation_enabled(ctx):
        return False
    from .agent.instance_tools import current_instance_turn

    turn = current_instance_turn.get()
    return turn is not None and turn.run_id == getattr(ctx, "run_id", None)


def require_agent_can_pause(agent_name: str, tools: Any, ctx: Any) -> None:
    """Fail an agent before it starts if a tool it holds could never pause here.

    Whether a run can pause depends on where the agent runs, not on which tool
    the model picks. Checking only when the tool is called would let the same
    mistake pass every run in which the model happens not to call it, and
    fail the others part-way, after earlier tools have already had their
    effects.
    """
    for candidate in tools:
        if not (
            getattr(candidate, "confirmation", False)
            or getattr(candidate, "waits_for_user", False)
        ):
            continue
        # The platform holds this tool's calls for approval, and the worker
        # ends the attempt instead of pausing it, so nothing here must pause.
        if tool_policy_decides(candidate, ctx):
            continue
        tool_name = getattr(candidate, "name", "")
        workflow_ctx = _pause_context_for(candidate, ctx)
        if workflow_ctx is None:
            raise ToolCannotPauseError(
                f"Agent '{agent_name}' has the tool '{tool_name}', which pauses "
                "the run for a person, but the agent is running outside a "
                "workflow, where a run cannot pause. Run the agent from a "
                "workflow, or take the tool away from this agent.",
                tool_name=tool_name,
            )
        if _cannot_pause_here(workflow_ctx):
            raise ToolCannotPauseError(
                f"Agent '{agent_name}' has the tool '{tool_name}', which pauses "
                "the run for a person, but the agent is running inside a "
                "delegated agent or a step, which cannot pause yet. Run the "
                "agent from the workflow body between steps, or take the tool "
                "away from this agent.",
                tool_name=tool_name,
            )


def _find_workflow_context(ctx: Any) -> Any:
    """The workflow context a tool call can pause in, if there is one.

    An agent's context links to the workflow that runs it through
    ``parent_context``; a tool called straight from a workflow gets it directly.
    """
    from .context import get_current_context

    seen = set()
    candidate = ctx
    while candidate is not None and id(candidate) not in seen:
        seen.add(id(candidate))
        if getattr(candidate, "_workflow_entity", None) is not None and hasattr(
            candidate, "wait_for_user"
        ):
            return candidate
        candidate = getattr(candidate, "parent_context", None)

    current = get_current_context()
    if getattr(current, "_workflow_entity", None) is not None and hasattr(current, "wait_for_user"):
        return current
    return None


def _nonnegative_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 0 else default


def _python_type_to_json_schema(py_type: Any) -> Dict[str, Any]:
    """
    Convert Python type to JSON Schema.

    Args:
        py_type: Python type annotation

    Returns:
        JSON Schema dict with type and potentially items/properties
    """
    # Handle None/NoneType
    if py_type is None or py_type is type(None):
        return {"type": "null"}

    # Get origin and args for generic types
    origin = get_origin(py_type)
    args = get_args(py_type)

    # Handle Optional[T] -> unwrap to T
    if origin is type(None.__class__):  # Union type
        # Filter out NoneType
        non_none_args = [arg for arg in args if arg is not type(None)]
        if len(non_none_args) == 1:
            return _python_type_to_json_schema(non_none_args[0])
        # Multiple non-None types -> just use first one
        if non_none_args:
            return _python_type_to_json_schema(non_none_args[0])
        return {"type": "null"}

    # Handle List[T] - need to specify items
    if origin is list or (origin is None and py_type is list):
        if args:
            # List[T] - extract T and create items schema
            item_type = args[0]
            return {"type": "array", "items": _python_type_to_json_schema(item_type)}
        else:
            # Bare list without type parameter
            return {
                "type": "array",
                "items": {"type": "string"},  # Default to string items
            }

    # Handle Dict[K, V] - basic object schema
    if origin is dict or (origin is None and py_type is dict):
        return {"type": "object"}

    # Handle basic types
    type_map = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        Any: "string",  # Default to string for Any
    }

    # Direct type match
    json_type = type_map.get(py_type, "string")
    return {"type": json_type}


def _extract_schema_from_function(func: Callable) -> Dict[str, Any]:
    """
    Extract JSON schema from function signature and docstring.

    Args:
        func: Function to extract schema from

    Returns:
        Dict containing input_schema and output_schema
    """
    # Parse function signature
    sig = inspect.signature(func)
    docstring = inspect.getdoc(func) or ""
    parsed_doc = parse_docstring(docstring)

    # Build parameter schemas
    properties = {}
    required = []

    # Build mapping from param name to docstring description
    param_descriptions = {}
    if parsed_doc.params:
        for param_doc in parsed_doc.params:
            param_descriptions[param_doc.arg_name] = param_doc.description or ""

    context_param = context_parameter_name(func)
    for param_name, param in sig.parameters.items():
        # The context is injected, not supplied by the model.
        if param_name == context_param:
            continue

        # Get type annotation
        param_type = param.annotation
        if param_type == inspect.Parameter.empty:
            param_type = Any

        # Get description from docstring
        description = param_descriptions.get(param_name, "")

        # Build parameter schema using full JSON Schema conversion
        param_schema = _python_type_to_json_schema(param_type)
        param_schema["description"] = description

        properties[param_name] = param_schema

        # Check if required (no default value)
        if param.default == inspect.Parameter.empty:
            required.append(param_name)

    # Build input schema
    input_schema = {"type": "object", "properties": properties, "required": required}

    # Extract return type for output schema (optional for basic tool functionality)
    return_type = sig.return_annotation
    output_schema = None
    if return_type != inspect.Parameter.empty:
        output_schema = _python_type_to_json_schema(return_type)

    return {"input_schema": input_schema, "output_schema": output_schema}


#: Runs a tool's handler, given as a no-argument callable, and returns what
#: the caller should get.
_Around = Callable[[Callable[[], Awaitable[Any]]], Awaitable[Any]]


@dataclass(frozen=True)
class _AgentCallbacks:
    """What an agent's tool callbacks make of one call, applied inside the
    call's durable record, so a replay returns what they produced."""

    #: Runs the handler and gives its result to after_tool.
    around: Optional[_Around] = None
    #: Set when before_tool answered for the call, or raised for it: returns
    #: that answer or raises that error, and the handler doesn't run. So the
    #: call takes none of the steps that stand in for running the tool: the
    #: worker asks nobody to approve it, and no eval fault or cached result
    #: replaces the answer. The platform's tool policy, if it decides the
    #: run's approvals, still holds the call by the tool's registered
    #: confirmation; the handler doesn't run either way.
    decided: Optional[Callable[[], Awaitable[Any]]] = None


# The code of tools that asked a person on this worker. Not the tools: a
# workflow can build them again on each attempt.
_asked: "weakref.WeakSet[CodeType]" = weakref.WeakSet()


def _names_wait_for_user(code: CodeType) -> bool:
    """Whether the code, or a function written inside it, names wait_for_user."""
    return "wait_for_user" in code.co_names or any(
        _names_wait_for_user(inner) for inner in code.co_consts if isinstance(inner, CodeType)
    )


class Tool:
    """
    Represents a tool that agents can use.

    Tools wrap functions with automatic schema extraction and provide
    a structured interface for agent invocation.
    """

    # A tool that asks a person (wait_for_user) must run its handler on every
    # replay. Its answer is already recorded on the workflow, and calling
    # wait_for_user again is what moves the workflow's pause counter on.
    # Returning a cached tool result instead leaves the counter behind, so
    # every later pause would read the answer meant for the one before it.
    waits_for_user: bool = False

    # An agent runs one reply's tool calls together. A tool that changes a
    # workspace its other calls read, such as a sandbox's files, keeps its
    # place instead: "write the file" then "run it" only works in that order.
    _runs_in_order: bool = False

    # The sandbox the tool was made with, if it works in one of its own rather
    # than in the calling agent's.
    _sandbox: Optional[Any] = None

    def __init__(
        self,
        name: str,
        description: str,
        handler: ToolHandler,
        input_schema: Optional[Dict[str, Any]] = None,
        confirmation: bool = False,
        auto_schema: bool = False,
        recovery_policy: ActivationRecoveryPolicy | str = (
            ActivationRecoveryPolicy.UNKNOWN_OUTCOME
        ),
        durable: bool = True,
        accounts: Sequence[str] = (),
    ):
        """
        Initialize a Tool.

        Args:
            name: Tool name
            description: Tool description for agents
            handler: Function that implements the tool
            input_schema: Manual JSON schema for input parameters
            confirmation: Whether tool requires human confirmation before execution
            auto_schema: Whether to automatically extract schema from handler
            accounts: (Preview) Labels of the connected accounts the handler
                calls with ``ctx.http``
        """
        self.name = name
        self.description = description
        self.handler = handler
        self.confirmation = confirmation
        self.recovery_policy = _coerce_recovery_policy(recovery_policy)
        self.durable = durable
        self.accounts = _strings(accounts, f"Tool '{name}' accounts")
        #: The agent this tool runs, when Agent.to_tool made it.
        self.wrapped_agent: Optional[Any] = None
        # Set on a tool that runs a child agent, which has a record of its own.
        self._runs_child = False

        # Extract or use provided schema
        if auto_schema:
            schemas = _extract_schema_from_function(handler)
            self.input_schema = schemas["input_schema"]
            self.output_schema = schemas.get("output_schema")
        else:
            self.input_schema = input_schema or {"type": "object", "properties": {}}
            self.output_schema = None

        # Validate handler signature
        self._validate_handler()

        logger.debug(f"Created tool '{name}' with auto_schema={auto_schema}")

    def _validate_handler(self) -> None:
        """Validate that handler has correct signature."""
        sig = inspect.signature(self.handler)
        params = list(sig.parameters.values())

        if not params:
            raise ConfigurationError(
                f"Tool handler '{self.name}' must have at least one parameter (ctx: Context)"
            )

        first_param = params[0]
        if first_param.annotation != Context and first_param.annotation != inspect.Parameter.empty:
            logger.warning(
                f"Tool handler '{self.name}' first parameter should be 'ctx: Context', "
                f"got '{first_param.annotation}'"
            )

    @property
    def _code(self) -> Optional[CodeType]:
        code = getattr(inspect.unwrap(self.handler), "__code__", None)
        return code if isinstance(code, CodeType) else None

    @property
    def _may_ask(self) -> bool:
        """Whether the tool may ask a person without saying so
        (``waits_for_user``): its code names wait_for_user, or it has asked
        before. Of the calls an agent runs together, those that may ask take
        turns."""
        code = self._code
        return code is not None and (_names_wait_for_user(code) or code in _asked)

    async def invoke(self, ctx: Context, **kwargs) -> Any:
        if self.confirmation and not tool_policy_decides(self, ctx):
            return await self._run_confirmed(
                ctx, kwargs, lambda: self._invoke(ctx, kwargs, stable_key=None)
            )
        return await self._invoke(
            ctx,
            kwargs,
            stable_key=None,
            requires_confirmation=self.confirmation,
        )

    async def invoke_with_stable_key(
        self,
        ctx: Context,
        arguments: Dict[str, Any],
        *,
        stable_key: Optional[str],
        tool_call_id: Optional[str] = None,
        iteration: Optional[int] = None,
        _callbacks: Optional[_AgentCallbacks] = None,
    ) -> Any:
        """Invoke using a provider/tool-call identity when one is available.

        Only the agent loop calls this, for a tool call the model proposed,
        so everything the call runs, nested calls and tasks included, is
        marked as the model's. ``_callbacks`` carries what the agent's tool
        callbacks make of the call.
        """
        active = current_activation()
        parent = (
            active.activation_id
            if active is not None
            else (getattr(ctx, "_trace_metadata", None) or {}).get("parent_activation_id", "")
        )
        step = f"tool:{self.name}:{stable_key or tool_call_id or ''}"
        with enclosing_frame(
            kind=ActivationKind.TOOL,
            origin=ActivationOrigin.MODEL,
            step=f"{parent}/{step}" if parent else step,
        ):
            return await self._invoke_model_proposed(
                ctx,
                arguments,
                stable_key=stable_key,
                tool_call_id=tool_call_id,
                iteration=iteration,
                callbacks=_callbacks,
            )

    async def _invoke_model_proposed(
        self,
        ctx: Context,
        arguments: Dict[str, Any],
        *,
        stable_key: Optional[str],
        tool_call_id: Optional[str],
        iteration: Optional[int],
        callbacks: Optional[_AgentCallbacks] = None,
    ) -> Any:
        # A call the agent's before_tool answered won't run, so there is
        # nothing for a person to approve.
        confirmation = self.confirmation and not (
            callbacks is not None and callbacks.decided is not None
        )

        def execute(requires_confirmation: bool = False) -> Awaitable[Any]:
            return self._invoke(
                ctx,
                arguments,
                stable_key=stable_key,
                tool_call_id=tool_call_id,
                iteration=iteration,
                requires_confirmation=requires_confirmation,
                # The agent hands this call's error to the model and goes on.
                failure_is_result=True,
                callbacks=callbacks,
            )

        try:
            if confirmation and not tool_policy_decides(self, ctx):
                return await self._run_confirmed(ctx, arguments, execute)
            return await execute(requires_confirmation=confirmation)
        except ToolPolicyError as refused:
            # A call the model proposed and the platform refused returns the
            # platform's result to the model, and the run goes on. Code that
            # calls the tool itself gets the error instead.
            if refused.result is None:
                raise
            return refused.result

    async def _run_confirmed(
        self,
        ctx: Any,
        arguments: Dict[str, Any],
        execute: Callable[[], Awaitable[Any]],
    ) -> Any:
        """Ask a person to approve this call, and run ``execute`` only once approved.

        The question is asked before any cached or durable result is used, so
        on replay it reads its recorded answer and the workflow's later pauses
        keep their own answers.

        Returns ``execute``'s result, or what the caller, usually an agent,
        gets instead when the call must not run.
        """
        workflow_ctx = _find_workflow_context(ctx)
        if workflow_ctx is None:
            raise ToolCannotPauseError(
                f"Tool '{self.name}' requires confirmation, which pauses the run "
                "for a person's approval. Call it from a workflow, or remove "
                "confirmation=True.",
                tool_name=self.name,
            )
        # Refuse rather than run the tool without approval.
        _require_pause_boundary(
            workflow_ctx,
            f"Tool '{self.name}' requires confirmation, which",
            self.name,
        )

        question = f"Allow `{self.name}` to run?"
        if arguments:
            question += "\n\nArguments:\n" + json.dumps(arguments, indent=2, default=str)
        # Answers are matched to pauses by position only. Without durable model
        # replay, an agent resumed after the pause asks the model again and may
        # propose another tool or other arguments, so record what the person
        # is asked to approve. The step is keyed by the confirmation's position,
        # not the tool, so on resume it returns the recorded proposal whichever
        # tool the model picks now.
        # The pause position is part of the proposal too, so if the resumed run
        # reaches this approval at another position, for example because the
        # model skipped an earlier question, the approval doesn't carry over.
        proposal = json.dumps(
            {
                "tool": self.name,
                "arguments": arguments,
                "pause": workflow_ctx._questions.position,
            },
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        ordinal = getattr(workflow_ctx, "_confirmation_count", 0)
        workflow_ctx._confirmation_count = ordinal + 1
        approved_proposal = await workflow_ctx.step(f"confirm:{ordinal}", lambda: proposal)
        decision = await workflow_ctx.wait_for_user(
            question,
            input_type="approval",
            options=[{"id": "approve", "label": "Approve"}, {"id": "reject", "label": "Reject"}],
        )
        # Older Studio versions answer approval pauses with "approved".
        if not (
            isinstance(decision, str) and decision.strip().lower() in ("approve", "approved")
        ):
            return f"The user rejected the call to '{self.name}', so it did not run."
        if approved_proposal != proposal:
            return f"The call to '{self.name}' differs from the one the user approved, so it did not run."
        # A durable activation records the result itself. Otherwise checkpoint
        # it, so a replay for a later pause returns it instead of running the
        # approved effect again.
        if self._activation_enabled(ctx):
            return await execute()

        # Wrapped so a tool that returns nothing still leaves a checkpoint that
        # reads as done.
        async def run_once() -> Dict[str, Any]:
            return {"result": await execute()}

        done = await workflow_ctx.step(f"confirmed:{ordinal}", run_once)
        return done["result"]

    def _activation_enabled(self, ctx: Any) -> bool:
        """Whether an invocation on this context runs through a TOOL activation.

        When it does, the runtime journals the activation as the tool_call.*
        record and callers must not emit their own lifecycle events.
        """

        return self.durable and self._has_activations(ctx)

    @staticmethod
    def _has_activations(ctx: Any) -> bool:
        metadata = getattr(ctx, "_trace_metadata", None) or {}
        return (
            metadata.get("durable_activation_v1") == "true"
            and getattr(ctx, "_activation_client", None) is not None
        )

    def _child_brings_state(self, ctx: Any) -> bool:
        """Whether the child agent's own record is the one to read: it has what
        the child changed in ``ctx.state``, and the kept result here doesn't."""
        return (
            self._runs_child
            and self._has_activations(ctx)
            and changes_of_step(ctx.run_id) is not None
        )

    async def _invoke(
        self,
        ctx: Context,
        kwargs: Dict[str, Any],
        *,
        stable_key: Optional[str],
        allow_activation: bool = True,
        allow_memo: bool = True,
        tool_call_id: Optional[str] = None,
        iteration: Optional[int] = None,
        requires_confirmation: bool = False,
        failure_is_result: bool = False,
        callbacks: Optional[_AgentCallbacks] = None,
    ) -> Any:
        """
        Invoke the tool with given arguments.

        Args:
            ctx: Execution context
            **kwargs: Tool arguments matching input_schema

        Returns:
            Tool execution result

        Raises:
            ConfigurationError: If the tool requires confirmation and there is no
                workflow to pause in

        Note:
            If memoization is enabled on the context, this method will check
            the journal for cached results before executing and cache results
            after successful execution.
        """
        if allow_activation and not self.waits_for_user and self._activation_enabled(ctx):
            return await self._invoke_durable(
                ctx,
                kwargs,
                stable_key=stable_key,
                activation_client=ctx._activation_client,
                tool_call_id=tool_call_id,
                iteration=iteration,
                requires_confirmation=requires_confirmation,
                failure_is_result=failure_is_result,
                callbacks=callbacks,
            )
        if requires_confirmation:
            # The worker skipped its own confirmation because the platform
            # decides this call, which it can only do through the call's
            # begin. Without one, refuse rather than run it unapproved.
            raise ToolCannotPauseError(
                f"Tool '{self.name}' requires confirmation, and this call can't "
                "be held for approval here: it doesn't run as a durable call.",
                tool_name=self.name,
            )

        if callbacks is not None and callbacks.decided is not None:
            # The agent's before_tool decided the call, so the tool doesn't
            # run, and nothing that stands in for running it, such as an
            # eval's injected fault or a cached result, replaces the answer.
            return await callbacks.decided()

        injected_fault = _consume_eval_tool_fault(ctx, self.name)
        if injected_fault:
            raise RuntimeError(injected_fault)

        # A finished call may not run again when the run resumes, so a question
        # its body asks is counted inside it. A tool that waits for a person
        # always runs, and its question is the caller's own.
        workflow_ctx = _find_workflow_context(ctx) if allow_memo else None
        work = (
            workflow_ctx._questions.called(f"tool:{self.name}")
            if workflow_ctx is not None and not self.waits_for_user
            else None
        )

        # Check for memoization before tool execution
        step_key = None
        content_hash = None
        memo = None

        if (
            allow_memo
            and not self.waits_for_user
            and hasattr(ctx, "_memo")
            and ctx._memo
            and not self._child_brings_state(ctx)
        ):
            memo = ctx._memo
            step_key, content_hash = memo.tool_call_key(self.name, kwargs)

            # Check cache first - skip execution if cached
            found, cached_result = await memo.get_cached_tool_result(step_key, content_hash)
            if found:
                logger.debug(f"Tool call {step_key} served from memoization cache")
                if workflow_ctx is not None:
                    workflow_ctx._questions.skipped()
                return cached_result

        # Set context in task-local storage for automatic propagation to nested calls
        token = set_current_context(ctx)
        # ctx.http lets a tool use only the accounts it names.
        tool_token = running_tool.set(self)
        try:
            try:
                # Create span for tool execution (uses contextvar for async-safe parent-child linking)
                from .tracing import create_span

                # Arguments and results can hold personal data and credentials,
                # so a span carries them only if the user opted in.
                payload_policy = span_payload_policy(ctx)

                logger.debug(f"Invoking tool '{self.name}' with args: {list(kwargs.keys())}")

                # Create span with runtime_context for parent-child span linking
                # contextvar handles proper nesting for parallel async operations
                with create_span(
                    self.name,
                    "tool",
                    ctx._runtime_context if hasattr(ctx, "_runtime_context") else None,
                    {
                        "tool.name": self.name,
                        "tool.args": ",".join(kwargs.keys()),
                        **payload_policy.attributes("input", kwargs),
                    },
                ) as span:
                    # Handler is already async (validated in tool() decorator)
                    with nullcontext() if work is None else _questions.inside(work):
                        if callbacks is not None and callbacks.around is not None:
                            result = await callbacks.around(lambda: self.handler(ctx, **kwargs))
                        else:
                            result = await self.handler(ctx, **kwargs)

                    for key, value in payload_policy.attributes("output", result).items():
                        span.set_attribute(key, value)

                    logger.debug(f"Tool '{self.name}' completed successfully")

                    # Cache result for replay if memoization is enabled
                    if memo and step_key:
                        await memo.cache_tool_result(step_key, content_hash, result)

                    return result
            except WaitingForUserInputException:
                if self._code is not None:
                    _asked.add(self._code)
                raise
            except Exception:
                # Don't emit ToolCallFailed here - the agent's _run_core() already
                # emits it with proper correlation_id tracking. Emitting here would
                # create an orphaned failed event with a different correlation_id.
                # Agent calls emit correlated failure events in the agent execution path.
                raise
        finally:
            # Always reset context to prevent leakage
            from .context import _current_context

            running_tool.reset(tool_token)
            _current_context.reset(token)

    async def _invoke_durable(
        self,
        ctx: Context,
        arguments: Dict[str, Any],
        *,
        stable_key: Optional[str],
        activation_client: Any,
        tool_call_id: Optional[str] = None,
        iteration: Optional[int] = None,
        requires_confirmation: bool = False,
        failure_is_result: bool = False,
        callbacks: Optional[_AgentCallbacks] = None,
    ) -> Any:
        logical_key = (
            f"tool:{self.name}:{stable_key}"
            if stable_key
            else ctx.allocate_activation_key("tool", self.name)
        )
        # A call the agent's before_tool decided never runs the tool: running
        # it again only gives before_tool's answer again. So it is safe to
        # retry whatever the tool's own policy, and an outage while its
        # record is written doesn't fail the run for good.
        recovery_policy = (
            ActivationRecoveryPolicy.IDEMPOTENT_RETRY
            if callbacks is not None and callbacks.decided is not None
            else self.recovery_policy
        )
        request = activation_request_from_context(
            ctx,
            kind=ActivationKind.TOOL,
            stable_key=logical_key,
            input_value={"name": self.name, "arguments": arguments},
            recovery_policy=recovery_policy,
            display_name=self.name,
            input_data={
                "name": self.name,
                "arguments": arguments,
                "tool_call_id": tool_call_id or "",
                "iteration": iteration,
            },
            # The platform holds this call for approval only if the begin
            # says so; the worker skipped its own confirmation on that basis.
            requires_confirmation=requires_confirmation,
        )
        activation_token = None
        started_at = time.monotonic()

        def on_admitted(decision):
            nonlocal activation_token
            activation_token = _set_current_activation(decision)

        async def execute():
            return await self._invoke(
                ctx,
                arguments,
                stable_key=stable_key,
                allow_activation=False,
                allow_memo=False,
                callbacks=callbacks,
            )

        retryable = recovery_policy in {
            ActivationRecoveryPolicy.IDEMPOTENT_RETRY,
            ActivationRecoveryPolicy.DURABLE_STEPS,
        }
        workflow_ctx = _find_workflow_context(ctx)
        try:
            result, _receipt = await activation_client.run(
                request,
                execute,
                encode_output=serialize,
                decode_output=deserialize,
                latency_ms=lambda: int((time.monotonic() - started_at) * 1000),
                on_admitted=on_admitted,
                failure_error_code="TOOL_FAILED",
                failure_retryable=retryable,
                failure_external_outcome_certainty="UNKNOWN",
                failure_is_result=failure_is_result,
                failure_is_raised_again=True,
                on_skipped=(
                    None
                    if workflow_ctx is None
                    else lambda attempt: workflow_ctx._questions.skipped(attempt=attempt)
                ),
            )
            return result
        finally:
            if activation_token is not None:
                _reset_current_activation(activation_token)

    def get_schema(self) -> Dict[str, Any]:
        """
        Get complete tool schema for agent consumption.

        Returns:
            Dict with name, description, and input_schema
        """
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "requires_confirmation": self.confirmation,
        }

    async def __call__(self, ctx: Context, **kwargs) -> Any:
        """Make Tool callable - allows using decorated tools as functions.

        This enables the @tool decorator to return a Tool instance while
        still allowing it to be called like a function.

        Example:
            @tool
            async def my_tool(ctx: Context, x: int) -> int:
                return x * 2

            # my_tool is a Tool instance but callable:
            result = await my_tool(ctx, x=5)

        Args:
            ctx: Execution context
            **kwargs: Tool arguments

        Returns:
            Tool execution result
        """
        return await self.invoke(ctx, **kwargs)


class ToolRegistry:
    """Global registry for tools."""

    _tools: Dict[str, Tool] = {}

    @classmethod
    def register(cls, tool: Tool) -> None:
        """Register a tool."""
        if tool.name in cls._tools:
            logger.warning(f"Overwriting existing tool '{tool.name}'")
        cls._tools[tool.name] = tool
        logger.debug(f"Registered tool '{tool.name}'")

    @classmethod
    def get(cls, name: str) -> Optional[Tool]:
        """Get a tool by name."""
        return cls._tools.get(name)

    @classmethod
    def all(cls) -> Dict[str, Tool]:
        """Get all registered tools."""
        return cls._tools.copy()

    @classmethod
    def discard(cls, name: str) -> None:
        """Forget a registration, if present."""
        cls._tools.pop(name, None)

    @classmethod
    def clear(cls) -> None:
        """Clear all registered tools (for testing)."""
        cls._tools.clear()
        logger.debug("Cleared tool registry")

    @classmethod
    def list_names(cls) -> List[str]:
        """Get list of all tool names."""
        return list(cls._tools.keys())


def tool(
    _func: Optional[Callable] = None,
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
    auto_schema: bool = True,
    confirmation: bool = False,
    input_schema: Optional[Dict[str, Any]] = None,
    recovery_policy: ActivationRecoveryPolicy | str = (
        ActivationRecoveryPolicy.UNKNOWN_OUTCOME
    ),
    durable: bool = True,
    accounts: Sequence[str] = (),
) -> Callable[..., Any]:
    """
    Decorator to mark a function as a tool with automatic schema extraction.

    Args:
        name: Tool name (defaults to function name)
        description: Tool description (defaults to first line of docstring)
        auto_schema: Automatically extract schema from type hints and docstring
        confirmation: Whether tool requires confirmation before execution
        input_schema: Manual schema (only if auto_schema=False)
        recovery_policy: Interrupted-work policy. Ordinary tools default to
            ``unknown_outcome``; explicitly idempotent or nested durable tools
            may opt into ``idempotent_retry`` or ``durable_steps``.
            A tool with either runs again when a run is replayed past a call
            that failed, so that call can succeed the second time.
        durable: Whether this callable is itself a tool activation. Delegation
            adapters use a child activation instead.
        accounts: (Preview) Labels of the connected accounts the tool calls
            with ``ctx.http``, each declared in the agent's ``accounts``.

    Returns:
        Decorated function that can be invoked as a tool

    Example:
        ```python
        @tool
        def search_web(ctx: Context, query: str, max_results: int = 10) -> List[Dict]:
            \"\"\"Search the web for information.

            Args:
                query: The search query string
                max_results: Maximum number of results to return

            Returns:
                List of search results
            \"\"\"
            # Implementation
            return results
        ```
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        # Determine tool name
        tool_name = name or func.__name__

        # Extract description from docstring if not provided
        tool_description = description
        if tool_description is None:
            docstring = inspect.getdoc(func)
            if docstring:
                parsed_doc = parse_docstring(docstring)
                tool_description = parsed_doc.short_description or parsed_doc.long_description or ""
            else:
                tool_description = ""

        # Validate function signature
        sig = inspect.signature(func)
        params = list(sig.parameters.values())

        if not params:
            raise ConfigurationError(
                f"Tool function '{func.__name__}' must have at least one parameter (ctx: Context)"
            )

        first_param = params[0]
        if first_param.annotation != Context and first_param.annotation != inspect.Parameter.empty:
            raise ConfigurationError(
                f"Tool function '{func.__name__}' first parameter must be 'ctx: Context', "
                f"got '{first_param.annotation}'"
            )

        # Convert sync to async if needed
        if not asyncio.iscoroutinefunction(func):
            original_func = func

            @functools.wraps(original_func)
            async def async_wrapper(*args, **kwargs):
                # Run sync function in thread pool to prevent blocking event loop
                return await run_plain_handler(original_func, *args, **kwargs)

            handler_func = async_wrapper
        else:
            handler_func = func

        # Create Tool instance
        tool_instance = Tool(
            name=tool_name,
            description=tool_description,
            handler=handler_func,
            input_schema=input_schema,
            confirmation=confirmation,
            auto_schema=auto_schema,
            recovery_policy=recovery_policy,
            durable=durable,
            accounts=accounts,
        )

        # Register tool
        ToolRegistry.register(tool_instance)

        # Copy function metadata to Tool for inspection
        # This allows isinstance(my_tool, Tool) while preserving function identity
        tool_instance.__name__ = func.__name__
        tool_instance.__doc__ = func.__doc__
        tool_instance.__module__ = func.__module__

        return tool_instance

    if _func is None:
        return decorator
    return decorator(_func)


# ============================================================================
# Built-in Human-in-the-Loop Tools
# ============================================================================


class AskUserTool(Tool):
    """
    Built-in tool that agents can use to request text input from users.

    This tool pauses the workflow execution and waits for the user to provide
    a text response. The workflow resumes when the user submits their input.

    Example:
        ```python
        from agnt5 import Agent, workflow, WorkflowContext
        from agnt5.tool import AskUserTool

        @workflow(chat=True)
        async def agent_with_hitl(ctx: WorkflowContext, query: str) -> dict:
            agent = Agent(
                name="research_agent",
                model="openai/gpt-4o-mini",
                instructions="You are a research assistant.",
                tools=[AskUserTool(ctx)]
            )

            result = await agent.run(query, context=ctx)
            return {"response": result.output}
        ```
    """

    def __init__(self, context: Optional["WorkflowContext"] = None):  # type: ignore
        """
        Initialize AskUserTool.

        Args:
            context: Optional workflow context with wait_for_user capability.
                     If not provided, will attempt to get from task-local contextvar.
        """
        # Import here to avoid circular dependency
        from .workflow import WorkflowContext

        if context is not None and not isinstance(context, WorkflowContext):
            raise ConfigurationError(
                "AskUserTool requires a WorkflowContext. "
                "This tool can only be used within workflows."
            )

        super().__init__(
            name="ask_user",
            description="Ask the user a question and wait for their text response",
            handler=self._handler,
            auto_schema=True,
            durable=False,
        )
        self.waits_for_user = True
        self.context = context

    async def _handler(self, ctx: Context, question: str) -> str:
        """
        Ask user a question and wait for their response.

        Args:
            ctx: Execution context (may contain WorkflowContext via contextvar)
            question: Question to ask the user

        Returns:
            User's text response
        """
        # The context given to __init__, or the workflow running the agent
        # that called this tool.
        workflow_ctx = _pause_context_for(self, ctx)

        if workflow_ctx is None:
            raise ToolCannotPauseError(
                "AskUserTool requires WorkflowContext. "
                "Either pass context to __init__ or ensure tool is used within a workflow.",
                tool_name=self.name,
            )
        _require_pause_boundary(workflow_ctx, "AskUserTool", self.name)

        return await workflow_ctx.wait_for_user(question, input_type="text")


class RequestApprovalTool(Tool):
    """
    Built-in tool that agents can use to request approval from users.

    This tool pauses the workflow execution and presents an approval request
    to the user with approve/reject options. The workflow resumes when the
    user makes a decision.

    Example:
        ```python
        from agnt5 import Agent, workflow, WorkflowContext
        from agnt5.tool import RequestApprovalTool

        @workflow(chat=True)
        async def deployment_agent(ctx: WorkflowContext, changes: dict) -> dict:
            agent = Agent(
                name="deploy_agent",
                model="openai/gpt-4o-mini",
                instructions="You help deploy code changes safely.",
                tools=[RequestApprovalTool(ctx)]
            )

            result = await agent.run(
                f"Review and deploy these changes: {changes}",
                context=ctx
            )
            return {"response": result.output}
        ```
    """

    def __init__(self, context: Optional["WorkflowContext"] = None):  # type: ignore
        """
        Initialize RequestApprovalTool.

        Args:
            context: Optional workflow context with wait_for_user capability.
                     If not provided, will attempt to get from task-local contextvar.
        """
        # Import here to avoid circular dependency
        from .workflow import WorkflowContext

        if context is not None and not isinstance(context, WorkflowContext):
            raise ConfigurationError(
                "RequestApprovalTool requires a WorkflowContext. "
                "This tool can only be used within workflows."
            )

        super().__init__(
            name="request_approval",
            description="Request user approval for an action before proceeding",
            handler=self._handler,
            auto_schema=True,
            durable=False,
        )
        self.waits_for_user = True
        self.context = context

    async def _handler(self, ctx: Context, action: str, details: str = "") -> str:
        """
        Request approval from user for an action.

        Args:
            ctx: Execution context (may contain WorkflowContext via contextvar)
            action: The action requiring approval
            details: Additional details about the action

        Returns:
            "approve" or "reject" based on user's decision
        """
        # The context given to __init__, or the workflow running the agent
        # that called this tool.
        workflow_ctx = _pause_context_for(self, ctx)

        if workflow_ctx is None:
            raise ToolCannotPauseError(
                "RequestApprovalTool requires WorkflowContext. "
                "Either pass context to __init__ or ensure tool is used within a workflow.",
                tool_name=self.name,
            )
        _require_pause_boundary(workflow_ctx, "RequestApprovalTool", self.name)

        question = f"Action: {action}"
        if details:
            question += f"\n\nDetails:\n{details}"
        question += "\n\nDo you approve?"

        return await workflow_ctx.wait_for_user(
            question,
            input_type="approval",
            options=[{"id": "approve", "label": "Approve"}, {"id": "reject", "label": "Reject"}],
        )
