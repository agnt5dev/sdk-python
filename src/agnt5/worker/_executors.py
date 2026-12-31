"""Executor mixin for component execution.

Supports functions, entities, workflows, agents, and tools.
"""

from __future__ import annotations, print_function

import asyncio
import base64
import inspect
import json
import secrets
import time
from typing import TYPE_CHECKING, Any, Callable, Coroutine, Dict

from .._context_param import takes_context
from .._ids import generate_cid
from .._serialization import deserialize, serialize
from .._step_numbers import STEP_NUMBERING
from .._step_state import THROUGH, log_for_dispatch, stop_using_log, use_log
from .._telemetry import setup_module_logger
from ..exceptions import _ApprovalPending, _failure_code, _LostStateValueError
from ..progress import discard_execution as discard_progress_execution
from ..state import forget_instance_state
from ._memory import record_worker_memory
from ._utils import create_failed_response, format_error_message

if TYPE_CHECKING:
    from .._core import PyExecuteComponentResponse

logger = setup_module_logger(__name__)


def _agent_output(output: Any, tool_calls: Any, citations: Any) -> Dict[str, Any]:
    """An agent's result as hosted runs record and return it.

    ``citations`` are the sources the model cited, as ``{url, title,
    cited_text}`` dicts. The key is left out when there are none, so results
    without sources are recorded exactly as before.
    """
    result: Dict[str, Any] = {"output": output, "tool_calls": tool_calls}
    if citations:
        result["citations"] = list(citations)
    return result


def _trace_id_from_request(request: Any) -> str:
    """Extract trace_id from request's runtime_context, or return 'none'."""
    rc = getattr(request, "runtime_context", None)
    if rc is not None:
        tid = getattr(rc, "trace_id", None)
        if tid:
            return tid
    return "none"


def _truncate_input(input_dict: Any, max_len: int = 200) -> str:
    """Return a truncated string repr of input for logging."""
    if isinstance(input_dict, dict) and not input_dict:
        return "{}"
    s = str(input_dict)
    if len(s) > max_len:
        return s[:max_len] + "..."
    return s


def _ensure_input_dict(input_value: Any) -> dict:
    """Validate that component input is a JSON object after deserialization."""
    if not isinstance(input_value, dict):
        raise ValueError(
            f"Component input must be a JSON object, "
            f"got {type(input_value).__name__}: {input_value!r}"
        )
    return input_value


def _set_current_span_from_runtime_context(runtime_context: Any) -> Any | None:
    """Set the Python tracing contextvar from a runtime context, returning its token."""
    if runtime_context is None:
        return None
    trace_id = getattr(runtime_context, "trace_id", None)
    span_id = getattr(runtime_context, "span_id", None)
    if not trace_id or not span_id:
        return None

    from ..tracing import SpanInfo, _current_span

    return _current_span.set(SpanInfo(trace_id=trace_id, span_id=span_id))


def _reset_current_span_token(token: Any | None) -> None:
    """Reset a token returned by _set_current_span_from_runtime_context."""
    if token is None:
        return

    from ..tracing import _current_span

    _current_span.reset(token)


def _resolve_session_user_ids(request: Any, input_dict: Any) -> tuple[str, str | None]:
    """Resolve durable execution scope IDs from request metadata, payload, then run ID."""
    payload = input_dict if isinstance(input_dict, dict) else {}
    session_id = (
        getattr(request, "session_id", None) or payload.get("session_id") or request.invocation_id
    )
    user_id = getattr(request, "user_id", None) or payload.get("user_id") or None
    return session_id, user_id


def _agent_user_message(input_dict: dict) -> Any:
    """The user message an agent run carries.

    ``message`` is the native key. Agents published as MCP tools take
    ``{"input": ..., "session_id"?: ...}`` (``AGENT_INPUT_SCHEMA``), and the
    hosted MCP server forwards those arguments unchanged as the run input, so
    a string ``input`` is the message when ``message`` is absent.
    """
    message = input_dict.get("message")
    if message:
        return message
    items = input_dict.get("inbox_items")
    if isinstance(items, list) and items:
        return _inbox_items_message(items)
    fallback = input_dict.get("input")
    if isinstance(fallback, str) and fallback:
        return fallback
    return message or ""


def _inbox_items_message(items: list) -> str:
    """The message of a per-user agent's turn: every item it takes, oldest first.

    The platform starts a per-user agent's run with the items that waited in
    the user's inbox for one conversation. Each item's content is the body its
    caller sent: its ``message`` when it has one, the text itself when it is a
    string, otherwise its JSON.
    """
    parts = []
    for item in items:
        content = item.get("content") if isinstance(item, dict) else item
        if isinstance(content, dict) and isinstance(content.get("message"), str):
            parts.append(content["message"])
        elif isinstance(content, str):
            parts.append(content)
        elif content is not None:
            parts.append(json.dumps(content, sort_keys=True))
    return "\n\n".join(part for part in parts if part)


def _agent_missing_message_error(input_dict: dict) -> str:
    return (
        f"Agent invocation requires a 'message' key (or a string 'input') in the input dict. "
        f"Received keys: {list(input_dict.keys())}. "
        f"Check that your dataset input matches the component's expected schema."
    )


def _resolve_activation_client(executor: Any, metadata: dict[str, str] | None) -> Any | None:
    resolver = getattr(executor, "_activation_client_for_metadata", None)
    if callable(resolver):
        return resolver(metadata)
    if (metadata or {}).get("durable_activation_v1") == "true":
        from ..exceptions import ActivationError, ActivationErrorCode

        raise ActivationError(
            ActivationErrorCode.DURABILITY_UNAVAILABLE,
            "runtime negotiated durable_activation_v1 but the executor has no activation client",
        )
    return None


def _workflow_dispatch_metadata(request: Any) -> dict[str, str]:
    """Merge bounded runtime-authored continuation state into dispatch metadata.

    A dispatch can hold two saved states: the one from the run's last question,
    and the last sleep's continuation. The newer one wins. A sleep is the newer
    one if it saved the answer to that question. The timer's own keys can't
    say, because they stay on the run when it asks its next question.
    """

    metadata = dict(getattr(request, "metadata", None) or {})
    encoded = metadata.get("continuation_b64", "")
    if not encoded:
        return metadata
    try:
        padding = "=" * (-len(encoded) % 4)
        continuation = json.loads(base64.urlsafe_b64decode(encoded + padding))
        if not isinstance(continuation, dict):
            raise ValueError("continuation must be an object")
        answer = f"user_response:{request.invocation_id}:{metadata.get('pause_index', '0')}"
        sleep_is_newer = answer in (continuation.get("completed_steps") or {})
        if sleep_is_newer:
            # Older runtimes repeat the last answer when a timer fires.
            metadata.pop("user_response", None)
        if "workflow_state" in continuation and (
            sleep_is_newer or "workflow_state" not in metadata
        ):
            # What a state includes only holds for that state.
            metadata.pop(THROUGH, None)
            if THROUGH in continuation:
                metadata[THROUGH] = json.dumps(continuation[THROUGH], separators=(",", ":"))
        for key in ("completed_steps", "step_events", "workflow_state"):
            if key in continuation and (sleep_is_newer or key not in metadata):
                metadata[key] = json.dumps(
                    continuation[key], ensure_ascii=False, separators=(",", ":")
                )
        if "workflow_correlation_id" not in metadata and isinstance(
            continuation.get("workflow_correlation_id"), str
        ):
            metadata["workflow_correlation_id"] = continuation["workflow_correlation_id"]
        # From this pause alone: a run's metadata can still hold an earlier one's.
        if "user_response" not in metadata:
            metadata.pop(STEP_NUMBERING, None)
            if isinstance(continuation.get(STEP_NUMBERING), str):
                metadata[STEP_NUMBERING] = continuation[STEP_NUMBERING]
    except (ValueError, TypeError, json.JSONDecodeError) as e:
        # The continuation carries the run's completed steps and state. A run
        # resumed without them would start from empty state and save it over
        # what is stored, so an unreadable one fails the dispatch.
        from ..exceptions import StateLoadError

        raise StateLoadError(f"Durable sleep continuation is malformed: {e}") from e
    return metadata


def _recorded_steps(metadata: dict[str, str]) -> tuple[dict, list]:
    """The step results a resumed dispatch carries, and the entries to save again.

    A sleep continuation carries both ``completed_steps`` and ``step_events``,
    and the next pause saves only ``step_events``. Loading just the first
    dropped an earlier answer from that pause, so its resume asked again.
    ``step_events`` results win: they come from the newest pause, while a
    ``completed_steps`` beside them may come from an older sleep continuation.
    """
    completed_steps: dict = {}
    step_events: list = []
    if metadata.get("completed_steps"):
        try:
            parsed = json.loads(metadata["completed_steps"])
            if isinstance(parsed, dict):
                completed_steps = parsed
        except json.JSONDecodeError:
            logger.warning("Failed to parse completed_steps from metadata")
    if metadata.get("step_events"):
        try:
            parsed = json.loads(metadata["step_events"])
            if isinstance(parsed, list):
                step_events = parsed
        except json.JSONDecodeError:
            logger.warning("Failed to parse step_events from metadata")
    for event in step_events:
        if "step_name" in event and "result" in event:
            completed_steps[event["step_name"]] = event["result"]
    return completed_steps, step_events


def _is_resumed_run(metadata: dict[str, str], completed_steps: dict) -> bool:
    """Whether a dispatch continues a paused run, which announces no fresh start.

    A pause by reference leaves out the steps the runtime recorded, so a resumed
    dispatch can arrive with none; the resume's own keys say what it is then.
    """
    from ..workflow import is_resume_dispatch, resume_state_by_reference

    if completed_steps:
        return True
    return resume_state_by_reference(metadata) and is_resume_dispatch(metadata)


def _is_timer_resume(metadata: dict[str, str]) -> bool:
    """Whether a dispatch continues a run after its durable timer fired.

    The sleep's ``workflow.paused`` ended the workflow's attempt, and unlike an
    answer, which ``wait_for_user`` reports as ``workflow.resumed``, nothing in
    the handler says the workflow is running again. Steps after the sleep
    would then start under a workflow the history shows as paused.
    """
    return bool(metadata.get("timer_key")) and "user_response" not in metadata


def _parse_workflow_state(raw: str) -> dict:
    """Decode the workflow state a resumed run was dispatched with.

    A run that carried on with an empty map here would save it over the
    stored state, so an unreadable one fails the dispatch instead.
    """
    from ..exceptions import StateLoadError

    try:
        state = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as e:
        raise StateLoadError(f"Dispatched workflow_state is not valid JSON: {e}") from e
    if not isinstance(state, dict):
        raise StateLoadError(
            f"Dispatched workflow_state must be a JSON object, got {type(state).__name__}"
        )
    return state


def _pausable_tool_context(executor: Any, tool: Any, input_dict: dict, request: Any) -> Any:
    """A context a directly-run tool can pause in, with any earlier answer loaded.

    A tool that needs a person's approval pauses the run and is dispatched
    again once they answer, as a workflow is. The resumed dispatch carries the
    answer, the state and the steps recorded before the pause in its metadata;
    loading them here lets the second run read the answer instead of asking again.
    """
    from ..workflow import WorkflowContext, WorkflowEntity, WorkflowState

    metadata = _workflow_dispatch_metadata(request)
    session_id, user_id = _resolve_session_user_ids(request, input_dict)
    entity = WorkflowEntity(
        run_id=request.invocation_id,
        session_id=session_id,
        user_id=user_id,
        component_name=tool.name,
    )

    try:
        completed_steps, step_events = _recorded_steps(metadata)
    except TypeError:
        logger.warning("Failed to parse recorded steps from tool resume metadata")
        completed_steps, step_events = {}, []
    if completed_steps:
        entity._completed_steps = completed_steps
    if step_events:
        entity._step_events = step_events
    if metadata.get("workflow_state"):
        entity._state = WorkflowState(_parse_workflow_state(metadata["workflow_state"]), entity)
    entity._step_state = log_for_dispatch(entity, metadata)

    if "user_response" in metadata:
        try:
            entity._pause_index = int(metadata.get("pause_index", "0"))
        except ValueError:
            entity._pause_index = 0
        entity.inject_user_response(metadata["user_response"])
        entity._resumed_pause_index = entity._pause_index
        # Replay counts pauses from the start again.
        entity._pause_index = 0
        entity._resumed_step_correlation_id = metadata.get("step_correlation_id")
        entity._resumed_step_name = metadata.get("step_name")

    ctx = WorkflowContext(
        workflow_entity=entity,
        span_payload_policy=getattr(executor, "_span_payload_policy", None),
        run_id=request.invocation_id,
        session_id=session_id,
        user_id=user_id,
        attempt=getattr(request, "attempt", 0),
        runtime_context=request.runtime_context,
        worker=executor._rust_worker,
        trace_metadata=metadata,
        activation_client=_resolve_activation_client(executor, metadata),
        # The pause records this ID, so the resumed run reports under the
        # same tool event as the first one.
        correlation_id=metadata.get("workflow_correlation_id")
        or f"tool-{secrets.token_hex(5)}",
        parent_correlation_id=generate_cid(),
    )
    ctx._component_name = tool.name
    ctx._workflow_name = tool.name
    ctx._is_replay = _is_resumed_run(metadata, completed_steps) or "user_response" in metadata
    return ctx


def _normalize_hosted_agent_stream_event(event: Any) -> Any:
    """Translate Python content blocks to the shared hosted LM stream contract."""
    event_type = getattr(event, "event_type", "")
    lifecycle = {
        "lm.content_block.started": "start",
        "lm.content_block.delta": "delta",
        "lm.content_block.completed": "stop",
    }.get(event_type)
    if lifecycle is None:
        return event

    family = "thinking" if getattr(event, "block_type", "text") == "thinking" else "message"
    object.__setattr__(event, "event_type", f"lm.{family}.{lifecycle}")
    return event


async def _end_attempt_on_approval_wait(
    ctx: Any, component_name: str, pending: Any, request: Any
) -> "PyExecuteComponentResponse":
    """Commit the approval wait for ``pending`` and end the attempt.

    The calls the attempt let run get their results first, since the commit
    releases the lease they would finish under. The response carries the
    wait's id, so the worker ends the job as it does after a committed timer
    suspension instead of completing it.
    """
    from .._core import PyExecuteComponentResponse
    from ..exceptions import ActivationError, ActivationErrorCode

    client = getattr(ctx, "_activation_client", None)
    if client is None or not hasattr(client, "commit_approval_wait"):
        raise ActivationError(
            ActivationErrorCode.DURABILITY_UNAVAILABLE,
            "a tool call waits for approval but the worker has no activation client to commit the wait",
        )
    metadata = dict(getattr(ctx, "_trace_metadata", None) or {})
    run_id = ctx.run_id
    await client.drain(run_id)
    receipt = await client.commit_approval_wait(
        project_id=metadata.get("project_id") or metadata.get("tenant_id") or "",
        run_id=run_id,
        worker_session_id=metadata.get("worker_session_id") or metadata.get("worker_id") or "",
        run_authority=(metadata.get("run_authority") or run_id).encode("utf-8"),
        lease_authority=(metadata.get("lease_authority") or metadata.get("lease_id") or "").encode(
            "utf-8"
        ),
        request_ids=tuple(dict.fromkeys(pending.request_ids)),
    )
    logger.info(
        f"Run {run_id} waits for approval of {len(pending.request_ids)} tool call(s), "
        f"wait {receipt.wait_id}"
    )
    return PyExecuteComponentResponse(
        invocation_id=request.invocation_id,
        success=True,
        output_data=b"",
        state_update=None,
        error_message=None,
        metadata={
            "component_name": component_name,
            "component_type": "agent",
            "approval_wait_id": receipt.wait_id,
        },
        event_type="workflow.paused",
        content_index=0,
        sequence=0,
        attempt=getattr(request, "attempt", 0),
    )


def _run_failure_metadata(error: BaseException) -> dict[str, str]:
    """What a run's failure tells the runtime besides the error.

    A run that read state which is lost isn't tried again: a new try starts
    without that state too. The runtime reads this key on every failure,
    whatever kind of worker sent it.
    """
    pending: list[BaseException | None] = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, _LostStateValueError):
            return {"workerless_retryable": "false"}
        # A step, a task group or the handler can wrap it. An error the
        # handler raised after it caught this one is its own.
        pending.append(current.__cause__)
        pending.extend(getattr(current, "exceptions", None) or ())
    return {}


def _pull_terminal_response(
    request: Any,
    *,
    success: bool,
    output_data: Any = None,
    error_message: str | None = None,
    error_code: str | None = None,
    event_type: str | None = None,
    failure_metadata: dict[str, str] | None = None,
) -> "PyExecuteComponentResponse | None":
    """Return a fenced pull completion response, or None for push execution.

    Pull assignments are identified by the runtime-authored dispatch metadata.
    Their run terminal must go through CompleteJob; emitting it through the
    generic journal queue would bypass the worker-session and lease fence.
    """
    metadata = getattr(request, "metadata", None) or {}
    if metadata.get("dispatch_mode") != "pull":
        return None

    from .._core import PyExecuteComponentResponse

    response_metadata = {
        "component_name": getattr(request, "component_name", "") or "",
        "component_type": getattr(request, "component_type", "") or "",
    }
    if error_code:
        response_metadata["error_code"] = error_code
    response_metadata.update(failure_metadata or {})
    return PyExecuteComponentResponse(
        invocation_id=request.invocation_id,
        success=success,
        output_data=serialize(output_data) if success else b"",
        state_update=None,
        error_message=error_message,
        metadata=response_metadata,
        event_type=event_type or ("run.completed" if success else "run.failed"),
        content_index=0,
        sequence=0,
        attempt=getattr(request, "attempt", 0),
    )


_RUN_CANCELLED = "run.cancelled"
_RUN_SUPERSEDED = "run.superseded"


def _lost_authority(error: BaseException) -> tuple[str, str] | None:
    """Say whether ``error`` is the runtime taking this attempt's run away.

    Returns the log line's event and reason, or None for an ordinary failure:

    - ``run.cancelled`` / ``activation_cancelled`` when the runtime said the
      activation was cancelled.
    - ``run.superseded`` / ``stale_authority`` when it refused the attempt's
      authority (``STALE_AUTHORITY``). The run was cancelled or another attempt
      took over its lease, and the refusal doesn't say which, so it is not
      called a cancel.

    Causes, contexts and exception groups are searched, because a step, a
    TaskGroup or the handler itself can wrap the refusal in its own error.
    """
    from ..exceptions import ActivationError, ActivationErrorCode

    found: tuple[str, str] | None = None
    seen: set[int] = set()
    pending: list[BaseException | None] = [error]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, ActivationError):
            if current.code == ActivationErrorCode.CANCELLED:
                return (_RUN_CANCELLED, "activation_cancelled")
            if current.code == ActivationErrorCode.STALE_AUTHORITY:
                found = (_RUN_SUPERSEDED, "stale_authority")
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        pending.extend((current.__cause__, current.__context__))
    return found


def _end_lost_attempt(
    request: Any,
    *,
    event: str,
    reason: str,
    component_name: str,
    component_type: str,
    duration_ms: int | None = None,
    error: Exception | None = None,
) -> "PyExecuteComponentResponse | None":
    """Log an attempt that no longer owns its run, and end it without a failure.

    The run's outcome is settled elsewhere: it was cancelled, or another
    attempt holds it. So the worker logs ``run.cancelled`` or
    ``run.superseded``, never ``run.failed``, and drops any progress report
    still waiting, which would land after the run's terminal.

    A pull attempt answers ``run.cancelled``. sdk-core then releases the run
    without a CompleteJob, which the lease fence would only refuse, and
    retry. A push attempt gets None, and its caller reports as it did before.
    """
    from ..progress import current_execution

    execution = current_execution()
    if execution is not None:
        discard_progress_execution(execution)
    # Nor keep its reads of durable state: the dispatch would flush them, once
    # this returns, against the authority the attempt lost, and that error
    # would replace the answer below.
    forget_instance_state(request.invocation_id)

    line = (
        f"{event} | run_id={request.invocation_id} component={component_name} "
        f"type={component_type} trace_id={_trace_id_from_request(request)}"
    )
    if duration_ms is not None:
        line += f" duration_ms={duration_ms}"
    line += f" reason={reason}"
    if error is not None:
        line += f" error={format_error_message(error)}"
    if event == _RUN_SUPERSEDED:
        logger.warning(line)
    else:
        logger.info(line)
    return _pull_terminal_response(request, success=False, event_type=_RUN_CANCELLED)


class ExecutorMixin:
    """Mixin providing component execution methods for Worker.

    Uses a common execution pattern:
    1. Deserialize input
    2. Create context via factory
    3. Execute domain logic via callback
    4. Handle errors consistently
    5. Clean up context
    """

    # Expected attributes from Worker class
    _rust_worker: Any
    _entity_state_adapter: Any
    _checkpoint_client: Any
    service_name: str

    async def _flush_stream_events(self, run_id: str) -> None:
        """Wait until this run's queued stream events are on their way.

        The run's next durable checkpoint must not become visible before them.
        The native wait is an awaitable, so it holds neither the event loop nor
        a thread-pool thread, and cancelling it leaves nothing to settle.
        """
        wait = getattr(self._rust_worker, "wait_for_stream_delivery", None)
        if wait is None:
            return
        await wait(run_id)

    async def _execute_with_context(
        self,
        request: Any,
        context_factory: Callable[[dict, Any], Any],
        executor: Callable[[Any, dict, Any], Coroutine],
        component_type: str,
    ) -> "PyExecuteComponentResponse | None":
        """Common execution wrapper for all component types."""
        from .._core import PyExecuteComponentResponse
        from .._state_adapter import _entity_state_adapter_ctx, _state_request_route_ctx
        from ..context import _current_context, get_current_context, set_current_context

        token = None
        span_token = None
        state_adapter_token = None
        state_route_token = None
        try:
            input_dict = deserialize(request.input_data) if request.input_data else {}
            input_dict = _ensure_input_dict(input_dict)
            # AgentContext resolves its state adapter during construction, so
            # the worker-scoped adapter must already be visible to the factory.
            state_adapter_token = _entity_state_adapter_ctx.set(
                getattr(self, "_entity_state_adapter", None)
            )
            state_route_token = _state_request_route_ctx.set(request.invocation_id)
            ctx = context_factory(input_dict, request)
            if getattr(self, "_span_payload_policy", None) is not None:
                ctx._span_payload_policy = self._span_payload_policy
            if getattr(ctx, "_activation_client", None) is None:
                ctx._activation_client = _resolve_activation_client(
                    self, getattr(request, "metadata", None)
                )
            token = set_current_context(ctx)
            span_token = _set_current_span_from_runtime_context(
                getattr(request, "runtime_context", None)
            )

            record_worker_memory(
                phase="before",
                component_type=component_type.lower(),
                component_name=getattr(request, "component_name", "") or "",
            )
            return await executor(ctx, input_dict, request)

        except Exception as e:
            from ..events import ComponentType, Failed

            lost = _lost_authority(e)
            if lost is not None:
                pull_response = _end_lost_attempt(
                    request,
                    event=lost[0],
                    reason=lost[1],
                    component_name=getattr(request, "component_name", "") or "",
                    component_type=component_type.lower(),
                    error=e,
                )
                if pull_response is not None:
                    return pull_response

            error_msg = format_error_message(e)
            current_ctx = get_current_context()
            error_logger = current_ctx.logger if current_ctx else logger
            if lost is None:
                error_logger.error(
                    f"{component_type} execution failed: {error_msg}", exc_info=True
                )

            # Emit run.failed via event queue (not synchronous return)
            # This ensures proper event ordering: started -> failed
            if current_ctx is not None:
                failed_event = Failed(
                    name=component_type,
                    correlation_id=getattr(current_ctx, "correlation_id", generate_cid()),
                    parent_correlation_id=getattr(
                        current_ctx, "parent_correlation_id", generate_cid()
                    ),
                    component_type=ComponentType.RUN,
                    error_code=_failure_code(e),
                    error_message=error_msg,
                )
                logger.debug(
                    f"[_execute_with_context] Emitting run.failed event: "
                    f"event_type={failed_event.event_type}, "
                    f"error={error_msg}"
                )
                pull_response = _pull_terminal_response(
                    request,
                    success=False,
                    error_message=error_msg,
                    error_code=_failure_code(e),
                )
                if pull_response is not None:
                    return pull_response
                await current_ctx.emit_async(failed_event)
                return None

            # Fallback: if no context, return synchronous error response
            # This should be rare - only if context creation itself failed
            return create_failed_response(request, e, PyExecuteComponentResponse)

        finally:
            record_worker_memory(
                phase="after",
                component_type=component_type.lower(),
                component_name=getattr(request, "component_name", "") or "",
            )
            _reset_current_span_token(span_token)
            if state_adapter_token is not None:
                _entity_state_adapter_ctx.reset(state_adapter_token)
            if state_route_token is not None:
                _state_request_route_ctx.reset(state_route_token)
            if token is not None:
                _current_context.reset(token)

    def _create_error_response(
        self, request: Any, error_message: str
    ) -> "PyExecuteComponentResponse":
        """Create an error response for component not found."""
        from .._core import PyExecuteComponentResponse

        return PyExecuteComponentResponse(
            invocation_id=request.invocation_id,
            success=False,
            output_data=b"",
            state_update=None,
            error_message=error_message,
            metadata=None,
            event_type="run.failed",
            content_index=0,
            sequence=0,
            attempt=getattr(request, "attempt", 0),
        )

    # -------------------------------------------------------------------------
    # Function Execution
    # -------------------------------------------------------------------------

    async def _execute_function(
        self, config: Any, input_data: bytes, request: Any
    ) -> "PyExecuteComponentResponse | None":
        """Execute a function handler."""
        from ..events import Completed, ComponentType, Started
        from ..function import FunctionContext

        logger.debug(
            f"[_execute_function] Starting execution for component={config.name}, "
            f"invocation_id={getattr(request, 'invocation_id', 'unknown')}"
        )

        def create_context(input_dict: dict, req: Any) -> FunctionContext:
            correlation_id = generate_cid()
            ctx = FunctionContext(
                run_id=req.invocation_id,  # Use actual invocation_id for event routing
                correlation_id=correlation_id,
                parent_correlation_id="",
                attempt=getattr(req, "attempt", 0),
                runtime_context=req.runtime_context,
                retry_policy=config.retries,
                worker=self._rust_worker,
                trace_metadata=getattr(req, "metadata", None),
            )
            ctx.component_name = config.name
            return ctx

        async def execute(ctx: FunctionContext, input_dict: dict, req: Any):
            # Create short run correlation id (matches pattern of other events)
            run_correlation_id = ctx.run_id[:8]
            run_parent_correlation_id = ctx.parent_correlation_id
            start_time_ns = time.time_ns()
            fn_correlation_id = generate_cid()

            # Batch run.started + function.started into a single AppendBatch RPC
            run_started_event = Started(
                name=config.name,
                correlation_id=run_correlation_id,
                parent_correlation_id=run_parent_correlation_id,
                component_type=ComponentType.RUN,
                input_data=input_dict,
                attempt=ctx.attempt,
            )
            fn_started_event = Started(
                name=config.name,
                correlation_id=fn_correlation_id,
                parent_correlation_id=run_correlation_id,
                component_type=ComponentType.FUNCTION,
                input_data=input_dict,
                attempt=ctx.attempt,
            )
            await ctx.emit_batch_async([run_started_event, fn_started_event])
            ctx.correlation_id = fn_correlation_id
            ctx.parent_correlation_id = run_correlation_id

            trace_id = _trace_id_from_request(req)

            # Execute function with error handling for proper event emission
            try:
                # A handler written without `ctx` gets its inputs only.
                call_args = (ctx,) if config.needs_context else ()
                result = (
                    config.handler(*call_args, **input_dict)
                    if isinstance(input_dict, dict) and input_dict
                    else config.handler(*call_args)
                )

                # Handle coroutine with optional timeout
                if inspect.iscoroutine(result):
                    if hasattr(config, "timeout_ms") and config.timeout_ms is not None:
                        try:
                            result = await asyncio.wait_for(
                                result, timeout=config.timeout_ms / 1000.0
                            )
                        except asyncio.TimeoutError:
                            raise asyncio.TimeoutError(
                                f"Function '{config.name}' timed out after {config.timeout_ms}ms"
                            )
                    else:
                        result = await result

                # Handle streaming
                if inspect.isasyncgen(result):
                    return await self._handle_streaming_function(ctx, result, req)

            except asyncio.CancelledError:
                # Cooperative cancellation (CancelExecution → task.cancel()).
                # The user's finally/async-with cleanup has already run as the
                # CancelledError propagated up. The gateway authored
                # run.cancelled as the terminal event, so do NOT emit
                # run.failed. A pull attempt answers run.cancelled so sdk-core
                # releases the run without a CompleteJob; a push attempt sends
                # nothing. A ctx.progress report still waiting would land after
                # that terminal: _end_lost_attempt drops it.
                return _end_lost_attempt(
                    req,
                    event=_RUN_CANCELLED,
                    reason="cancel_signal",
                    component_name=config.name,
                    component_type="function",
                    duration_ms=(time.time_ns() - start_time_ns) // 1_000_000,
                )

            except Exception as e:
                # Calculate function duration even on failure
                end_time_ns = time.time_ns()
                duration_ms = (end_time_ns - start_time_ns) // 1_000_000
                error_code = (
                    "TIMEOUT"
                    if isinstance(e, (asyncio.TimeoutError, TimeoutError))
                    else _failure_code(e)
                )
                error_msg = f"{_failure_code(e)}: {str(e)}"

                lost = _lost_authority(e)
                if lost is not None:
                    pull_response = _end_lost_attempt(
                        req,
                        event=lost[0],
                        reason=lost[1],
                        component_name=config.name,
                        component_type="function",
                        duration_ms=duration_ms,
                        error=e,
                    )
                    if pull_response is not None:
                        return pull_response

                # Emit function.failed (child of run)
                from ..events import Failed

                fn_failed_event = Failed(
                    name=config.name,
                    correlation_id=fn_correlation_id,
                    parent_correlation_id=run_correlation_id,
                    component_type=ComponentType.FUNCTION,
                    error_code=error_code,
                    error_message=error_msg,
                    duration_ms=duration_ms,
                )
                await ctx.emit_async(fn_failed_event)

                # Emit run.failed (parent event)
                run_failed_event = Failed(
                    name=config.name,
                    correlation_id=run_correlation_id,
                    parent_correlation_id=run_parent_correlation_id,
                    component_type=ComponentType.RUN,
                    error_code=error_code,
                    error_message=error_msg,
                )
                if lost is None:
                    logger.error(
                        f"run.failed | run_id={req.invocation_id} component={config.name} "
                        f"type=function trace_id={trace_id} duration_ms={duration_ms} error={error_msg}"
                    )
                pull_response = _pull_terminal_response(
                    req,
                    success=False,
                    error_message=error_msg,
                    error_code=error_code,
                )
                if pull_response is not None:
                    return pull_response
                await ctx.emit_async(run_failed_event)

                # Return None - the event queue handles delivery
                return None

            # Calculate function duration
            end_time_ns = time.time_ns()
            duration_ms = (end_time_ns - start_time_ns) // 1_000_000

            # Emit function.completed (child of run)
            fn_completed_event = Completed(
                name=config.name,
                correlation_id=fn_correlation_id,
                parent_correlation_id=run_correlation_id,
                component_type=ComponentType.FUNCTION,
                output_data=result,
                duration_ms=duration_ms,
            )

            # Emit run.completed via event queue (not synchronous return)
            # This ensures proper event ordering: started -> completed
            run_completed_event = Completed(
                name=config.name,
                correlation_id=run_correlation_id,
                parent_correlation_id=run_parent_correlation_id,
                component_type=ComponentType.RUN,
                output_data=result,
            )

            await ctx.emit_async(fn_completed_event)
            pull_response = _pull_terminal_response(
                req,
                success=True,
                output_data=result,
            )
            if pull_response is None:
                await ctx.emit_async(run_completed_event)

            return pull_response

        return await self._execute_with_context(request, create_context, execute, "Function")

    async def _handle_streaming_function(
        self, ctx: Any, result: Any, request: Any
    ) -> "PyExecuteComponentResponse | None":
        """Handle streaming function by queueing deltas."""
        from ..events import Completed, ComponentType, Event, OutputDelta, OutputStart, OutputStop

        sequence = 0
        has_typed_events = False
        first_chunk = True

        async for chunk in result:
            if isinstance(chunk, Event):
                has_typed_events = True
                await ctx.emit_async(chunk)
            else:
                if first_chunk:
                    await ctx.emit_async(
                        OutputStart(
                            name="output",
                            correlation_id=ctx.correlation_id,
                            parent_correlation_id=ctx.parent_correlation_id,
                            index=0,
                        )
                    )
                    sequence += 1
                    first_chunk = False

                if isinstance(chunk, str):
                    chunk_content = chunk
                elif isinstance(chunk, bytes):
                    chunk_content = chunk.decode("utf-8")
                elif isinstance(chunk, dict):
                    chunk_content = chunk
                else:
                    chunk_content = serialize(chunk).decode("utf-8")

                await ctx.emit_async(
                    OutputDelta(
                        name="output",
                        correlation_id=ctx.correlation_id,
                        parent_correlation_id=ctx.parent_correlation_id,
                        content=chunk_content,
                        index=0,
                    )
                )
            sequence += 1

        if not has_typed_events and not first_chunk:
            await ctx.emit_async(
                OutputStop(
                    name="output",
                    correlation_id=ctx.correlation_id,
                    parent_correlation_id=ctx.parent_correlation_id,
                    index=0,
                )
            )

        logger.debug(f"Streaming function queued {sequence + 1} events")
        run_completed_event = Completed(
            name="stream",
            correlation_id=ctx.parent_correlation_id,
            parent_correlation_id="",
            component_type=ComponentType.RUN,
            output_data={"emitted": sequence},
        )
        pull_response = _pull_terminal_response(
            request,
            success=True,
            output_data={"emitted": sequence},
        )
        if pull_response is None:
            await ctx.emit_async(run_completed_event)
        return pull_response

    # -------------------------------------------------------------------------
    # Tool Execution
    # -------------------------------------------------------------------------

    async def _execute_tool(
        self, tool: Any, input_data: bytes, request: Any
    ) -> "PyExecuteComponentResponse | None":
        """Execute a tool handler."""
        from .._core import PyExecuteComponentResponse
        from ..context import Context
        from ..events import Completed, ComponentType, Failed, Started
        from ..exceptions import WaitingForUserInputException

        logger.debug(
            f"[_execute_tool] Starting execution for tool={tool.name}, "
            f"invocation_id={getattr(request, 'invocation_id', 'unknown')}"
        )

        # A tool that asks for approval pauses the run, so it needs a context
        # that can pause and resume. Other tools keep the plain context.
        pausable = getattr(tool, "confirmation", False) is True

        def create_context(input_dict: dict, req: Any) -> Context:
            if pausable:
                return _pausable_tool_context(self, tool, input_dict, req)
            correlation_id = f"tool-{secrets.token_hex(5)}"
            return Context(
                run_id=req.invocation_id,
                correlation_id=correlation_id,
                parent_correlation_id=generate_cid(),
                attempt=getattr(req, "attempt", 0),
                runtime_context=req.runtime_context,
                worker=self._rust_worker,
                trace_metadata=getattr(req, "metadata", None),
            )

        async def execute(ctx: Context, input_dict: dict, req: Any):
            # Create short run correlation id (matches pattern of other events)
            run_correlation_id = ctx.run_id[:8]

            run_parent_correlation_id = ctx.parent_correlation_id
            resumed = pausable and ctx._is_replay

            # Emit run.started before executing handler
            run_started_event = Started(
                name=tool.name,
                correlation_id=run_correlation_id,
                parent_correlation_id=run_parent_correlation_id,
                component_type=ComponentType.RUN,
                input_data=input_dict,
                attempt=ctx.attempt,
            )
            logger.debug(
                f"[_execute_tool] Emitting run.started event: "
                f"tool={tool.name}, correlation_id={run_correlation_id}"
            )

            trace_id = _trace_id_from_request(req)

            # Emit tool.started (child of run)
            start_time_ns = time.time_ns()
            if pausable:
                # The approval's events and the pause itself are reported
                # under the context's ID, so the tool event uses it too.
                tool_correlation_id = ctx.correlation_id
                ctx.parent_correlation_id = run_correlation_id
            else:
                tool_correlation_id = f"tool-{secrets.token_hex(5)}"
            tool_started_event = Started(
                name=tool.name,
                correlation_id=tool_correlation_id,
                parent_correlation_id=run_correlation_id,
                component_type=ComponentType.TOOL,
                input_data=input_dict,
                attempt=ctx.attempt,
            )
            logger.debug(
                f"[_execute_tool] Emitting tool.started event: "
                f"tool={tool.name}, correlation_id={tool_correlation_id}"
            )
            # run.started and tool.started travel as one acknowledged batch.
            # A run resumed after its approval already reported both, and the
            # platform records the resume itself.
            if not resumed:
                await ctx.emit_batch_async([run_started_event, tool_started_event])

            # Execute tool with error handling for proper event emission
            entity = getattr(ctx, "_workflow_entity", None) if pausable else None
            step_state_token = use_log(entity._step_state if entity is not None else None)
            try:
                try:
                    result = (
                        await tool.invoke(ctx, **input_dict)
                        if isinstance(input_dict, dict) and input_dict
                        else await tool.invoke(ctx)
                    )
                finally:
                    stop_using_log(step_state_token)

            except WaitingForUserInputException as pause:
                # The tool is waiting for a person's approval. The pause is
                # already journaled; answer the dispatch as paused, not failed,
                # so the run is dispatched again once they answer.
                logger.info(f"Tool '{tool.name}' paused waiting for approval")
                pause_metadata = dict(pause.checkpoint_metadata)
                pause_metadata.update(
                    {
                        "component_name": tool.name,
                        "component_type": "tool",
                        "pause_index": str(pause.pause_index),
                    }
                )
                is_pull = (getattr(req, "metadata", None) or {}).get("dispatch_mode") == "pull"
                return PyExecuteComponentResponse(
                    invocation_id=req.invocation_id,
                    success=True,
                    output_data=json.dumps(
                        {
                            "_paused": True,
                            "question": pause.question,
                            "pause_index": pause.pause_index,
                        }
                    ).encode("utf-8"),
                    state_update=None,
                    error_message=None,
                    metadata=pause_metadata,
                    event_type="workflow.paused" if is_pull else "run.paused",
                    content_index=0,
                    sequence=0,
                    attempt=getattr(req, "attempt", 0),
                )

            except Exception as e:
                # Calculate tool duration even on failure
                end_time_ns = time.time_ns()
                duration_ms = (end_time_ns - start_time_ns) // 1_000_000
                error_msg = f"{_failure_code(e)}: {str(e)}"

                lost = _lost_authority(e)
                if lost is not None:
                    pull_response = _end_lost_attempt(
                        req,
                        event=lost[0],
                        reason=lost[1],
                        component_name=tool.name,
                        component_type="tool",
                        duration_ms=duration_ms,
                        error=e,
                    )
                    if pull_response is not None:
                        return pull_response

                # Emit tool.failed (child of run)
                tool_failed_event = Failed(
                    name=tool.name,
                    correlation_id=tool_correlation_id,
                    parent_correlation_id=run_correlation_id,
                    component_type=ComponentType.TOOL,
                    error_code=_failure_code(e),
                    error_message=error_msg,
                    duration_ms=duration_ms,
                )
                logger.debug(
                    f"[_execute_tool] Emitting tool.failed event: "
                    f"tool={tool.name}, error={error_msg}"
                )
                await ctx.emit_async(tool_failed_event)

                # Emit run.failed (parent event)
                run_failed_event = Failed(
                    name=tool.name,
                    correlation_id=run_correlation_id,
                    parent_correlation_id=run_parent_correlation_id,
                    component_type=ComponentType.RUN,
                    error_code=_failure_code(e),
                    error_message=error_msg,
                    metadata=_run_failure_metadata(e),
                )
                logger.debug(
                    f"[_execute_tool] Emitting run.failed event: "
                    f"tool={tool.name}, correlation_id={run_correlation_id}"
                )

                if lost is None:
                    logger.error(
                        f"run.failed | run_id={req.invocation_id} component={tool.name} "
                        f"type=tool trace_id={trace_id} duration_ms={duration_ms} error={error_msg}"
                    )

                pull_response = _pull_terminal_response(
                    req,
                    success=False,
                    error_message=error_msg,
                    error_code=_failure_code(e),
                    failure_metadata=_run_failure_metadata(e),
                )
                if pull_response is None:
                    await ctx.emit_async(run_failed_event)
                return pull_response

            # Calculate tool duration
            end_time_ns = time.time_ns()
            duration_ms = (end_time_ns - start_time_ns) // 1_000_000

            # Emit tool.completed (child of run)
            tool_completed_event = Completed(
                name=tool.name,
                correlation_id=tool_correlation_id,
                parent_correlation_id=run_correlation_id,
                component_type=ComponentType.TOOL,
                output_data=result,
                duration_ms=duration_ms,
            )
            logger.debug(
                f"[_execute_tool] Emitting tool.completed event: "
                f"tool={tool.name}, duration_ms={duration_ms}"
            )
            await ctx.emit_async(tool_completed_event)

            # Emit run.completed via event queue (not synchronous return)
            run_completed_event = Completed(
                name=tool.name,
                correlation_id=run_correlation_id,
                parent_correlation_id=run_parent_correlation_id,
                component_type=ComponentType.RUN,
                output_data=result,
            )
            logger.debug(
                f"[_execute_tool] Emitting run.completed event: "
                f"tool={tool.name}, correlation_id={run_correlation_id}"
            )

            pull_response = _pull_terminal_response(
                req,
                success=True,
                output_data=result,
            )
            if pull_response is None:
                await ctx.emit_async(run_completed_event)
            return pull_response

        return await self._execute_with_context(request, create_context, execute, "Tool")

    # -------------------------------------------------------------------------
    # Entity Execution
    # -------------------------------------------------------------------------

    async def _execute_entity(
        self, entity_type: Any, input_data: bytes, request: Any
    ) -> "PyExecuteComponentResponse | None":
        """Execute an entity method with lifecycle events."""
        from ..context import Context
        from ..events import Completed, ComponentType, Failed, Started

        logger.debug(
            f"[_execute_entity] Starting execution for entity={entity_type.name}, "
            f"invocation_id={getattr(request, 'invocation_id', 'unknown')}"
        )

        def create_context(input_dict: dict, req: Any) -> Context:
            correlation_id = f"ent-{secrets.token_hex(5)}"
            return Context(
                run_id=req.invocation_id,
                correlation_id=correlation_id,
                parent_correlation_id=generate_cid(),
                attempt=getattr(req, "attempt", 0),
                runtime_context=req.runtime_context,
                worker=self._rust_worker,
            )

        async def execute(ctx: Context, input_dict: dict, req: Any):
            entity_key = input_dict.pop("key", None)
            method_name = input_dict.pop("method", None)

            if not entity_key:
                raise ValueError("Entity invocation requires 'key' parameter")
            if not method_name:
                raise ValueError("Entity invocation requires 'method' parameter")

            # Create short run correlation id (matches pattern of other events)
            run_correlation_id = ctx.run_id[:8]

            # Emit run.started before executing entity method
            run_started_event = Started(
                name=entity_type.name,
                correlation_id=run_correlation_id,
                parent_correlation_id=ctx.parent_correlation_id,
                component_type=ComponentType.RUN,
                input_data={"key": entity_key, "method": method_name, **input_dict},
                attempt=ctx.attempt,
            )
            logger.debug(
                f"[_execute_entity] Emitting run.started event: "
                f"entity={entity_type.name}, correlation_id={run_correlation_id}"
            )

            trace_id = _trace_id_from_request(req)

            # Emit entity.started (child of run)
            start_time_ns = time.time_ns()
            entity_correlation_id = f"ent-{secrets.token_hex(5)}"
            entity_started_event = Started(
                name=entity_type.name,
                correlation_id=entity_correlation_id,
                parent_correlation_id=run_correlation_id,
                component_type=ComponentType.ENTITY,
                input_data={"key": entity_key, "method": method_name, **input_dict},
            )
            logger.debug(
                f"[_execute_entity] Emitting entity.started event: "
                f"entity={entity_type.name}, key={entity_key}, method={method_name}"
            )
            # run.started and entity.started travel as one acknowledged batch.
            await ctx.emit_batch_async([run_started_event, entity_started_event])

            # Execute entity method with error handling
            try:
                entity_instance = entity_type.entity_class(key=entity_key)

                if not hasattr(entity_instance, method_name):
                    raise ValueError(f"Entity '{entity_type.name}' has no method '{method_name}'")

                method = getattr(entity_instance, method_name)
                result = (
                    await method(**input_dict)
                    if isinstance(input_dict, dict) and input_dict
                    else await method()
                )

            except Exception as e:
                # Calculate entity duration even on failure
                end_time_ns = time.time_ns()
                duration_ms = (end_time_ns - start_time_ns) // 1_000_000
                error_msg = f"{_failure_code(e)}: {str(e)}"

                lost = _lost_authority(e)
                if lost is not None:
                    pull_response = _end_lost_attempt(
                        req,
                        event=lost[0],
                        reason=lost[1],
                        component_name=entity_type.name,
                        component_type="entity",
                        duration_ms=duration_ms,
                        error=e,
                    )
                    if pull_response is not None:
                        return pull_response

                # Emit entity.failed (child of run)
                entity_failed_event = Failed(
                    name=entity_type.name,
                    correlation_id=entity_correlation_id,
                    parent_correlation_id=run_correlation_id,
                    component_type=ComponentType.ENTITY,
                    error_code=_failure_code(e),
                    error_message=error_msg,
                    duration_ms=duration_ms,
                )
                logger.debug(
                    f"[_execute_entity] Emitting entity.failed event: "
                    f"entity={entity_type.name}, error={error_msg}"
                )
                await ctx.emit_async(entity_failed_event)

                # Emit run.failed (parent event)
                run_failed_event = Failed(
                    name=entity_type.name,
                    correlation_id=run_correlation_id,
                    parent_correlation_id=ctx.parent_correlation_id,
                    component_type=ComponentType.RUN,
                    error_code=_failure_code(e),
                    error_message=error_msg,
                )
                logger.debug(
                    f"[_execute_entity] Emitting run.failed event: "
                    f"entity={entity_type.name}, correlation_id={run_correlation_id}"
                )

                if lost is None:
                    logger.error(
                        f"run.failed | run_id={req.invocation_id} component={entity_type.name} "
                        f"type=entity trace_id={trace_id} duration_ms={duration_ms} error={error_msg}"
                    )

                pull_response = _pull_terminal_response(
                    req,
                    success=False,
                    error_message=error_msg,
                    error_code=_failure_code(e),
                )
                if pull_response is None:
                    await ctx.emit_async(run_failed_event)
                return pull_response

            # Calculate entity duration
            end_time_ns = time.time_ns()
            duration_ms = (end_time_ns - start_time_ns) // 1_000_000

            # Emit entity.completed (child of run)
            entity_completed_event = Completed(
                name=entity_type.name,
                correlation_id=entity_correlation_id,
                parent_correlation_id=run_correlation_id,
                component_type=ComponentType.ENTITY,
                output_data=result,
                duration_ms=duration_ms,
            )
            logger.debug(
                f"[_execute_entity] Emitting entity.completed event: "
                f"entity={entity_type.name}, duration_ms={duration_ms}"
            )
            await ctx.emit_async(entity_completed_event)

            # Emit run.completed via event queue
            run_completed_event = Completed(
                name=entity_type.name,
                correlation_id=run_correlation_id,
                parent_correlation_id=ctx.parent_correlation_id,
                component_type=ComponentType.RUN,
                output_data=result,
            )
            logger.debug(
                f"[_execute_entity] Emitting run.completed event: "
                f"entity={entity_type.name}, correlation_id={run_correlation_id}"
            )

            pull_response = _pull_terminal_response(
                req,
                success=True,
                output_data=result,
            )
            if pull_response is None:
                await ctx.emit_async(run_completed_event)
            return pull_response

        return await self._execute_with_context(request, create_context, execute, "Entity")

    # -------------------------------------------------------------------------
    # Agent Execution
    # -------------------------------------------------------------------------

    async def _execute_agent(
        self, agent: Any, input_data: bytes, request: Any
    ) -> "PyExecuteComponentResponse | None":
        """Execute an agent with session support."""
        from ..agent import AgentContext
        from ..agent.events import (
            AgentCompleted,
            AgentFailed,
            AgentStarted,
            ToolCallCompleted,
            ToolCallFailed,
            ToolCallStarted,
        )
        from ..events import Completed, ComponentType, Event, Failed, Started
        from ..lm.events import LMFailed

        logger.debug(
            f"[_execute_agent] Starting execution for agent={agent.name}, "
            f"invocation_id={getattr(request, 'invocation_id', 'unknown')}"
        )

        def create_context(input_dict: dict, req: Any) -> AgentContext:
            session_id, user_id = _resolve_session_user_ids(req, input_dict)
            if getattr(req, "session_id", None) or input_dict.get("session_id"):
                logger.debug(f"Using agent session: {session_id}")
            else:
                logger.debug(f"Using invocation_id as ephemeral agent session: {session_id}")

            correlation_id = generate_cid()
            context = AgentContext(
                run_id=req.invocation_id,
                agent_name=agent.name,
                session_id=session_id,
                user_id=user_id,
                runtime_context=req.runtime_context,
                is_streaming=getattr(req, "is_streaming", False),
                worker=self._rust_worker,
                correlation_id=correlation_id,
                parent_correlation_id=generate_cid(),
                trace_metadata=getattr(req, "metadata", None),
            )
            context._session_history_managed = bool(input_dict.get("session_history_managed"))
            return context

        async def execute(ctx: AgentContext, input_dict: dict, req: Any):
            # A per-user agent's turn: its tools can schedule follow-ups in it.
            message_input = input_dict
            if isinstance(input_dict.get("inbox_items"), list):
                from ..agent.instance_tools import enter_instance_turn

                enter_instance_turn(
                    ctx.run_id,
                    str(input_dict.get("conversation_id") or ""),
                    items=input_dict["inbox_items"],
                )
                if not input_dict.get("message"):
                    # An event too large for the prompt reaches the model as a
                    # pointer; the run's recorded input keeps it whole.
                    items = await agent._offload_items(ctx, input_dict["inbox_items"])
                    message_input = {**input_dict, "inbox_items": items}
            user_message = _agent_user_message(message_input)
            if not user_message:
                raise ValueError(_agent_missing_message_error(input_dict))

            # Create short run correlation id (matches pattern of other events)
            run_correlation_id = ctx.run_id[:8]

            # Emit run.started before executing agent
            run_started_event = Started(
                name=agent.name,
                correlation_id=run_correlation_id,
                parent_correlation_id=ctx.parent_correlation_id,
                component_type=ComponentType.RUN,
                input_data=input_dict,
                attempt=getattr(req, "attempt", 0),
            )
            logger.debug(
                f"[_execute_agent] Emitting run.started event: "
                f"agent={agent.name}, correlation_id={run_correlation_id}"
            )

            trace_id = _trace_id_from_request(req)

            # Emit agent.started (child of run)
            start_time_ns = time.time_ns()
            agent_correlation_id = generate_cid()
            agent_started_event = Started(
                name=agent.name,
                correlation_id=agent_correlation_id,
                parent_correlation_id=run_correlation_id,
                component_type=ComponentType.AGENT,
                input_data={"message": user_message},
            )
            logger.debug(
                f"[_execute_agent] Emitting agent.started event: "
                f"agent={agent.name}, correlation_id={agent_correlation_id}"
            )
            # run.started and agent.started travel as one acknowledged batch.
            await ctx.emit_batch_async([run_started_event, agent_started_event])

            # Mark context as executor-managed so Agent._run_core() doesn't emit
            # duplicate agent.started/completed events
            ctx._executor_managed_lifecycle = True

            try:
                # Gateway chat dispatches include the durable prior messages.
                # Passing them explicitly keeps multi-turn behavior consistent
                # across Python, TypeScript, and Go workers.
                history = input_dict.get("messages")
                if isinstance(history, list):
                    result = agent.stream(user_message, context=ctx, history=history)
                else:
                    result = agent.stream(user_message, context=ctx)

                if inspect.isasyncgen(result):
                    sequence = 0
                    final_output = None
                    final_tool_calls = []
                    final_citations = []
                    handoff_to = None

                    async for event in result:
                        if isinstance(event, Event):
                            # Skip agent lifecycle events - executor already emits these
                            # to avoid duplicate agent.started/completed/failed events
                            if isinstance(event, (AgentStarted, AgentCompleted, AgentFailed)):
                                # Extract final results from AgentCompleted
                                if isinstance(event, AgentCompleted):
                                    if hasattr(event, "output_data") and isinstance(
                                        event.output_data, dict
                                    ):
                                        final_output = event.output_data.get("output", "")
                                        final_tool_calls = event.output_data.get("tool_calls", [])
                                        final_citations = event.output_data.get("citations") or []
                                    # The agent names its handoff target on
                                    # the event, not in the output data.
                                    handoff_to = getattr(event, "handoff_to", None)
                                continue

                            # Agent._run_core() persists tool lifecycle and LM
                            # failure events before yielding them to local stream
                            # consumers. Emitting them again here would duplicate
                            # the durable journal records.
                            if isinstance(
                                event,
                                (
                                    LMFailed,
                                    ToolCallStarted,
                                    ToolCallCompleted,
                                    ToolCallFailed,
                                ),
                            ):
                                continue

                            # Hosted streams use one cross-SDK event vocabulary.
                            event = _normalize_hosted_agent_stream_event(event)
                            await ctx.emit_async(event)
                            if event.event_type in {
                                "lm.message.stop",
                                "lm.thinking.stop",
                                "lm.tool_call.stop",
                            }:
                                # Give the native transient queue a delivery
                                # boundary before the next durable lifecycle
                                # checkpoint can become visible.
                                await self._flush_stream_events(ctx.run_id)
                            sequence += 1

                            # Check for completion event to extract final results
                            if hasattr(event, "output_data") and isinstance(
                                event.output_data, dict
                            ):
                                if event.output_data.get("output"):
                                    final_output = event.output_data.get("output", "")
                                    final_tool_calls = event.output_data.get("tool_calls", [])
                                    handoff_to = event.output_data.get("handoff_to")

                    # Calculate agent duration
                    end_time_ns = time.time_ns()
                    duration_ms = (end_time_ns - start_time_ns) // 1_000_000

                    # Emit agent.completed
                    agent_completed_event = Completed(
                        name=agent.name,
                        correlation_id=agent_correlation_id,
                        parent_correlation_id=run_correlation_id,
                        component_type=ComponentType.AGENT,
                        output_data=_agent_output(final_output, final_tool_calls, final_citations),
                        duration_ms=duration_ms,
                    )
                    await ctx.emit_async(agent_completed_event)

                    # Emit run.completed
                    final_result = _agent_output(final_output, final_tool_calls, final_citations)
                    if handoff_to:
                        final_result["handoff_to"] = handoff_to

                    run_completed_event = Completed(
                        name=agent.name,
                        correlation_id=run_correlation_id,
                        parent_correlation_id=ctx.parent_correlation_id,
                        component_type=ComponentType.RUN,
                        output_data=final_result,
                    )
                    pull_response = _pull_terminal_response(
                        req,
                        success=True,
                        output_data=final_result,
                    )
                    if pull_response is None:
                        await ctx.emit_async(run_completed_event)

                    # Emit session.created so the session projection materializes
                    # this session for GET /v1/sessions/{id} queries.
                    from ..events import Event as _BaseEvent

                    session_event = _BaseEvent(
                        name=agent.name,
                        correlation_id=run_correlation_id,
                        parent_correlation_id="",
                    )
                    object.__setattr__(session_event, "event_type", "session.created")
                    session_event.metadata = {
                        "session_id": ctx.session_id or ctx.run_id,
                        "component_name": agent.name,
                        "session_type": "agent",
                    }
                    await ctx.emit_async(session_event)

                    logger.debug(f"Agent streaming queued {sequence + 1} events")
                    return pull_response

                # Non-streaming fallback
                if inspect.iscoroutine(result):
                    agent_result = await result
                else:
                    agent_result = result

                # Calculate agent duration
                end_time_ns = time.time_ns()
                duration_ms = (end_time_ns - start_time_ns) // 1_000_000

                # Emit agent.completed
                agent_completed_event = Completed(
                    name=agent.name,
                    correlation_id=agent_correlation_id,
                    parent_correlation_id=run_correlation_id,
                    component_type=ComponentType.AGENT,
                    output_data=_agent_output(
                        agent_result.output,
                        agent_result.tool_calls,
                        [c.to_dict() for c in agent_result.citations],
                    ),
                    duration_ms=duration_ms,
                )
                logger.debug(
                    f"[_execute_agent] Emitting agent.completed event: "
                    f"agent={agent.name}, duration_ms={duration_ms}"
                )
                await ctx.emit_async(agent_completed_event)

                # Emit run.completed
                run_completed_event = Completed(
                    name=agent.name,
                    correlation_id=run_correlation_id,
                    parent_correlation_id=ctx.parent_correlation_id,
                    component_type=ComponentType.RUN,
                    output_data=_agent_output(
                        agent_result.output,
                        agent_result.tool_calls,
                        [c.to_dict() for c in agent_result.citations],
                    ),
                )
                logger.debug(
                    f"[_execute_agent] Emitting run.completed event: "
                    f"agent={agent.name}, correlation_id={run_correlation_id}"
                )
                pull_response = _pull_terminal_response(
                    req,
                    success=True,
                    output_data=_agent_output(
                        agent_result.output,
                        agent_result.tool_calls,
                        [c.to_dict() for c in agent_result.citations],
                    ),
                )
                if pull_response is None:
                    await ctx.emit_async(run_completed_event)

                # Emit session.created so the session projection materializes
                # this session for GET /v1/sessions/{id} queries.
                from ..events import Event as _BaseEvent

                session_event = _BaseEvent(
                    name=agent.name,
                    correlation_id=run_correlation_id,
                    parent_correlation_id="",
                )
                object.__setattr__(session_event, "event_type", "session.created")
                session_event.metadata = {
                    "session_id": ctx.session_id or ctx.run_id,
                    "component_name": agent.name,
                    "session_type": "agent",
                }
                await ctx.emit_async(session_event)

                return pull_response

            except _ApprovalPending as pending:
                # The platform holds these calls for a person's approval. The
                # wait's commit pauses the run and releases its lease, so the
                # attempt ends here with nothing else written: no agent or run
                # terminal. The run resumes, and replays to these calls, once
                # every request is answered.
                return await _end_attempt_on_approval_wait(ctx, agent.name, pending, req)

            except Exception as e:
                # Calculate agent duration even on failure
                end_time_ns = time.time_ns()
                duration_ms = (end_time_ns - start_time_ns) // 1_000_000
                error_msg = f"{_failure_code(e)}: {str(e)}"

                lost = _lost_authority(e)
                if lost is not None:
                    pull_response = _end_lost_attempt(
                        req,
                        event=lost[0],
                        reason=lost[1],
                        component_name=agent.name,
                        component_type="agent",
                        duration_ms=duration_ms,
                        error=e,
                    )
                    if pull_response is not None:
                        return pull_response

                # Emit agent.failed (child of run)
                agent_failed_event = Failed(
                    name=agent.name,
                    correlation_id=agent_correlation_id,
                    parent_correlation_id=run_correlation_id,
                    component_type=ComponentType.AGENT,
                    error_code=_failure_code(e),
                    error_message=error_msg,
                    duration_ms=duration_ms,
                )
                logger.debug(
                    f"[_execute_agent] Emitting agent.failed event: "
                    f"agent={agent.name}, error={error_msg}"
                )
                await ctx.emit_async(agent_failed_event)

                # Emit run.failed (parent event)
                run_failed_event = Failed(
                    name=agent.name,
                    correlation_id=run_correlation_id,
                    parent_correlation_id=ctx.parent_correlation_id,
                    component_type=ComponentType.RUN,
                    error_code=_failure_code(e),
                    error_message=error_msg,
                )
                logger.debug(
                    f"[_execute_agent] Emitting run.failed event: "
                    f"agent={agent.name}, correlation_id={run_correlation_id}"
                )

                if lost is None:
                    logger.error(
                        f"run.failed | run_id={req.invocation_id} component={agent.name} "
                        f"type=agent trace_id={trace_id} duration_ms={duration_ms} error={error_msg}"
                    )

                pull_response = _pull_terminal_response(
                    req,
                    success=False,
                    error_message=error_msg,
                    error_code=_failure_code(e),
                )
                if pull_response is None:
                    await ctx.emit_async(run_failed_event)
                return pull_response

        return await self._execute_with_context(request, create_context, execute, "Agent")

    # -------------------------------------------------------------------------
    # Scorer Execution
    # -------------------------------------------------------------------------

    async def _execute_scorer(
        self, config: Any, input_data: bytes, request: Any
    ) -> "PyExecuteComponentResponse | None":
        """Execute a scorer handler.

        Scorers receive a ScorerRequest and return a ScorerResult.
        They are stateless evaluation functions.
        """
        from ..eval.types import ScorerRequest, ScorerResult
        from ..events import Completed, ComponentType, Failed, Started
        from ..scorer import ScorerContext

        logger.debug(
            f"[_execute_scorer] Starting execution for scorer={config.name}, "
            f"invocation_id={getattr(request, 'invocation_id', 'unknown')}"
        )

        def create_context(input_dict: dict, req: Any) -> ScorerContext:
            correlation_id = f"scorer-{secrets.token_hex(5)}"
            return ScorerContext(
                run_id=req.invocation_id,
                correlation_id=correlation_id,
                parent_correlation_id=generate_cid(),
                attempt=getattr(req, "attempt", 0),
                runtime_context=req.runtime_context,
                worker=self._rust_worker,
                trace_metadata=getattr(req, "metadata", None),
                peer_scores=input_dict.get("peer_scores"),
            )

        async def execute(ctx: ScorerContext, input_dict: dict, req: Any):
            # Create short run correlation id
            run_correlation_id = ctx.run_id[:8]

            # Build ScorerRequest from input
            scorer_request = ScorerRequest(
                output=input_dict.get("output"),
                expected=input_dict.get("expected"),
                input=input_dict.get("input"),
                trace=input_dict.get("trace"),
                config=input_dict.get("config"),
                peer_scores=input_dict.get("peer_scores"),
                trace_eval_context=input_dict.get("trace_eval_context"),
            )

            # Emit run.started
            run_started_event = Started(
                name=config.name,
                correlation_id=run_correlation_id,
                parent_correlation_id=ctx.parent_correlation_id,
                component_type=ComponentType.RUN,
                input_data=input_dict,
                attempt=ctx.attempt,
            )
            logger.debug(
                f"[_execute_scorer] Emitting run.started event: "
                f"scorer={config.name}, correlation_id={run_correlation_id}"
            )

            trace_id = _trace_id_from_request(req)

            # Emit scorer.started (child of run)
            start_time_ns = time.time_ns()
            scorer_correlation_id = f"scorer-{secrets.token_hex(5)}"
            scorer_started_event = Started(
                name=config.name,
                correlation_id=scorer_correlation_id,
                parent_correlation_id=run_correlation_id,
                component_type=ComponentType.SCORER,
                input_data=input_dict,
                attempt=ctx.attempt,
            )
            logger.debug(
                f"[_execute_scorer] Emitting scorer.started event: "
                f"scorer={config.name}, correlation_id={scorer_correlation_id}"
            )
            # run.started and scorer.started travel as one acknowledged batch.
            await ctx.emit_batch_async([run_started_event, scorer_started_event])

            # Execute scorer with error handling
            try:
                # Scorer handlers can take (ctx, request) or just (request)
                if takes_context(config.handler):
                    result = await config.handler(ctx, scorer_request)
                else:
                    result = await config.handler(scorer_request)

                # Ensure result is a ScorerResult
                if not isinstance(result, ScorerResult):
                    result = ScorerResult(
                        score=float(result) if isinstance(result, (int, float)) else 0.0,
                        passed=bool(result) if isinstance(result, bool) else None,
                    )

            except Exception as e:
                # Calculate scorer duration even on failure
                end_time_ns = time.time_ns()
                duration_ms = (end_time_ns - start_time_ns) // 1_000_000
                error_msg = f"{_failure_code(e)}: {str(e)}"

                lost = _lost_authority(e)
                if lost is not None:
                    pull_response = _end_lost_attempt(
                        req,
                        event=lost[0],
                        reason=lost[1],
                        component_name=config.name,
                        component_type="scorer",
                        duration_ms=duration_ms,
                        error=e,
                    )
                    if pull_response is not None:
                        return pull_response

                # Emit scorer.failed (child of run)
                scorer_failed_event = Failed(
                    name=config.name,
                    correlation_id=scorer_correlation_id,
                    parent_correlation_id=run_correlation_id,
                    component_type=ComponentType.SCORER,
                    error_code=_failure_code(e),
                    error_message=error_msg,
                    duration_ms=duration_ms,
                )
                logger.debug(
                    f"[_execute_scorer] Emitting scorer.failed event: "
                    f"scorer={config.name}, error={error_msg}"
                )
                await ctx.emit_async(scorer_failed_event)

                # Emit run.failed (parent event)
                run_failed_event = Failed(
                    name=config.name,
                    correlation_id=run_correlation_id,
                    parent_correlation_id=ctx.parent_correlation_id,
                    component_type=ComponentType.RUN,
                    error_code=_failure_code(e),
                    error_message=error_msg,
                )
                logger.debug(
                    f"[_execute_scorer] Emitting run.failed event: "
                    f"scorer={config.name}, correlation_id={run_correlation_id}"
                )

                if lost is None:
                    logger.error(
                        f"run.failed | run_id={req.invocation_id} component={config.name} "
                        f"type=scorer trace_id={trace_id} duration_ms={duration_ms} error={error_msg}"
                    )

                pull_response = _pull_terminal_response(
                    req,
                    success=False,
                    error_message=error_msg,
                    error_code=_failure_code(e),
                )
                if pull_response is None:
                    await ctx.emit_async(run_failed_event)
                return pull_response

            # Calculate scorer duration
            end_time_ns = time.time_ns()
            duration_ms = (end_time_ns - start_time_ns) // 1_000_000

            # Convert result to dict for output
            result_dict = {
                "score": result.score,
                "passed": result.passed,
                "label": result.label,
                "explanation": result.explanation,
                "metadata": result.metadata,
            }

            # Emit scorer.completed (child of run)
            scorer_completed_event = Completed(
                name=config.name,
                correlation_id=scorer_correlation_id,
                parent_correlation_id=run_correlation_id,
                component_type=ComponentType.SCORER,
                output_data=result_dict,
                duration_ms=duration_ms,
            )
            logger.debug(
                f"[_execute_scorer] Emitting scorer.completed event: "
                f"scorer={config.name}, duration_ms={duration_ms}"
            )
            await ctx.emit_async(scorer_completed_event)

            # Emit run.completed
            run_completed_event = Completed(
                name=config.name,
                correlation_id=run_correlation_id,
                parent_correlation_id=ctx.parent_correlation_id,
                component_type=ComponentType.RUN,
                output_data=result_dict,
            )
            logger.debug(
                f"[_execute_scorer] Emitting run.completed event: "
                f"scorer={config.name}, correlation_id={run_correlation_id}"
            )

            pull_response = _pull_terminal_response(
                req,
                success=True,
                output_data=result_dict,
            )
            if pull_response is None:
                await ctx.emit_async(run_completed_event)
            return pull_response

        return await self._execute_with_context(request, create_context, execute, "Scorer")

    # -------------------------------------------------------------------------
    # Workflow Execution
    # -------------------------------------------------------------------------

    async def _execute_workflow(
        self, config: Any, input_data: bytes, request: Any
    ) -> "PyExecuteComponentResponse | None":
        """Execute a workflow handler with automatic replay support.

        Awaits ctx.emit_async() for lifecycle events to preserve ordering
        without blocking the Python event-loop thread:
        - run.started -> workflow.started -> workflow.step.* -> workflow.completed -> run.completed

        Returns None to let the event queue handle delivery.
        """
        import json
        import traceback as _traceback

        from .._core import PyExecuteComponentResponse
        from .._state_adapter import (
            _entity_state_adapter_ctx,
            _get_state_adapter,
            _state_request_route_ctx,
        )
        from ..context import set_current_context
        from ..events import Completed, ComponentType, Failed, Started
        from ..exceptions import DurableSleepSuspension, WaitingForUserInputException
        from ..workflow import WorkflowContext, WorkflowEntity, WorkflowState

        # Set entity state adapter in context so workflows can use Entities
        state_adapter_token = _entity_state_adapter_ctx.set(self._entity_state_adapter)
        state_route_token = _state_request_route_ctx.set(request.invocation_id)

        # Variables that need to be accessible in exception handlers
        ctx = None
        token = None
        span_token = None
        step_state_token = None
        session_id = None
        start_time_ns = time.time_ns()
        dispatch_metadata: dict[str, str] = {}

        try:
            dispatch_metadata = _workflow_dispatch_metadata(request)
            # Parse input data
            input_dict = json.loads(input_data.decode("utf-8")) if input_data else {}
            input_dict = _ensure_input_dict(input_dict)

            # Parse replay data from request metadata for crash recovery
            completed_steps = {}
            step_events = []
            initial_state = None
            user_response = None
            resumed_workflow_correlation_id = None
            resumed_step_correlation_id = None
            resumed_step_name = None

            if dispatch_metadata:
                # Parse completed steps for replay
                completed_steps, step_events = _recorded_steps(dispatch_metadata)
                if completed_steps:
                    logger.debug(f"Resuming workflow with {len(completed_steps)} completed steps")

                # Parse initial workflow state
                if "workflow_state" in dispatch_metadata:
                    workflow_state_json = dispatch_metadata["workflow_state"]
                    if workflow_state_json:
                        initial_state = _parse_workflow_state(workflow_state_json)
                        logger.debug(f"Loaded workflow state: {len(initial_state)} keys")

                # Check for user response (resume after pause)
                if "user_response" in dispatch_metadata:
                    user_response = dispatch_metadata["user_response"]
                    logger.debug(f"Resuming workflow with user response: {user_response}")

                # Restore workflow correlation ID for resume
                # This ensures the same correlation ID is used after resume
                if "workflow_correlation_id" in dispatch_metadata:
                    resumed_workflow_correlation_id = dispatch_metadata["workflow_correlation_id"]
                    logger.debug(
                        f"Restoring workflow correlation ID: {resumed_workflow_correlation_id}"
                    )

                # Restore step correlation info for proper event pairing on resume
                if "step_correlation_id" in dispatch_metadata:
                    resumed_step_correlation_id = dispatch_metadata["step_correlation_id"]
                    logger.debug(f"Restoring step correlation ID: {resumed_step_correlation_id}")
                if "step_name" in dispatch_metadata:
                    resumed_step_name = dispatch_metadata["step_name"]
                    logger.debug(f"Restoring step name: {resumed_step_name}")

            # Resolve session/user scopes for state and memory. Platform metadata
            # wins, payload fields are honored for legacy direct calls, and
            # invocation_id is the ephemeral fallback for non-session runs.
            session_id, user_id = _resolve_session_user_ids(request, input_dict)
            if getattr(request, "session_id", None) or input_dict.get("session_id"):
                logger.debug(f"Using workflow session: {session_id}")
            else:
                logger.debug(f"Using invocation_id as ephemeral workflow session: {session_id}")
            is_streaming = getattr(request, "is_streaming", False)
            component_name = getattr(request, "component_name", None)

            # Create WorkflowEntity for state management
            workflow_entity = WorkflowEntity(
                run_id=request.invocation_id,
                session_id=session_id,
                user_id=user_id,
                component_name=component_name,
            )

            # Load replay data into entity if provided
            if completed_steps:
                workflow_entity._completed_steps = completed_steps
                logger.debug(f"Loaded {len(completed_steps)} completed steps into workflow entity")

            if step_events:
                workflow_entity._step_events = step_events
                logger.debug(f"Restored {len(step_events)} step events into workflow entity")

            # Inject user response if resuming from pause
            if user_response is not None:
                if dispatch_metadata:
                    pause_index_str = dispatch_metadata.get("pause_index", "0")
                    try:
                        workflow_entity._pause_index = int(pause_index_str)
                    except ValueError:
                        workflow_entity._pause_index = 0

                workflow_entity.inject_user_response(user_response)
                workflow_entity._resumed_pause_index = workflow_entity._pause_index
                workflow_entity._pause_index = 0  # Reset for replay

                # Store resumed step info for proper event pairing
                if resumed_step_correlation_id:
                    workflow_entity._resumed_step_correlation_id = resumed_step_correlation_id
                if resumed_step_name:
                    workflow_entity._resumed_step_name = resumed_step_name

            # An empty state counts: the next pause has to save it again.
            if initial_state is not None:
                state_adapter = _get_state_adapter()
                if hasattr(state_adapter, "_standalone_states"):
                    state_adapter._standalone_states[workflow_entity._state_key] = initial_state
                workflow_entity._state = WorkflowState(initial_state.copy(), workflow_entity)
                logger.debug(f"Initialized workflow entity state with {len(initial_state)} keys")
            workflow_entity._step_state = log_for_dispatch(workflow_entity, dispatch_metadata)
            step_state_token = use_log(workflow_entity._step_state)

            wf_trace_id = _trace_id_from_request(request)

            # Create WorkflowContext
            ctx = WorkflowContext(
                workflow_entity=workflow_entity,
                span_payload_policy=getattr(self, "_span_payload_policy", None),
                run_id=request.invocation_id,
                session_id=session_id,
                user_id=user_id,
                runtime_context=request.runtime_context,
                is_streaming=is_streaming,
                worker=self._rust_worker,
                trace_metadata=dispatch_metadata,
                activation_client=_resolve_activation_client(self, dispatch_metadata),
            )

            # Set context in contextvar
            token = set_current_context(ctx)

            # Use restored correlation ID for resumed workflows, or generate a new one
            if resumed_workflow_correlation_id:
                workflow_correlation_id = resumed_workflow_correlation_id
                logger.debug(f"Using restored workflow correlation ID: {workflow_correlation_id}")
            else:
                workflow_correlation_id = generate_cid()

            # Create short run correlation id (matches pattern of other events)
            run_correlation_id = ctx.run_id[:8]

            # Setup context fields for all workflow events
            ctx._correlation_id = workflow_correlation_id
            ctx._parent_correlation_id = run_correlation_id
            ctx._component_name = config.name
            ctx._workflow_name = config.name
            ctx._is_replay = _is_resumed_run(dispatch_metadata, completed_steps)

            # Set up trace parent-child linking
            if request.runtime_context:
                span_token = _set_current_span_from_runtime_context(request.runtime_context)

            # Emit run.started and workflow.started events only for fresh executions.
            # For resumed workflows (HITL), the platform emits run.resumed instead,
            # and the workflow code will emit workflow.resumed when it detects the resume.
            if not ctx._is_replay:
                # Emit run.started event (like function executor does)
                run_started_event = Started(
                    name=config.name,
                    correlation_id=run_correlation_id,
                    parent_correlation_id=None,  # Run events are top-level
                    component_type=ComponentType.RUN,
                    input_data=input_dict,
                    attempt=getattr(request, "attempt", 0),
                )
                logger.debug(
                    f"[_execute_workflow] Emitting run.started event: "
                    f"component={config.name}, correlation_id={run_correlation_id}"
                )
                wf_trace_id = _trace_id_from_request(request)

                # Emit workflow.started event (child of run)
                workflow_started_event = Started(
                    name=config.name,
                    correlation_id=workflow_correlation_id,
                    parent_correlation_id=run_correlation_id,
                    component_type=ComponentType.WORKFLOW,
                    input_data=input_dict,
                    attempt=getattr(request, "attempt", 0),
                )
                logger.debug(
                    f"[_execute_workflow] Emitting workflow.started event: "
                    f"component={config.name}, correlation_id={workflow_correlation_id}"
                )
                # These adjacent non-terminal lifecycle events share the same
                # durability boundary, so append them with one SDK-to-runtime
                # round trip while preserving their journal order.
                await ctx.emit_batch_async([run_started_event, workflow_started_event])
            elif resumed_workflow_correlation_id and _is_timer_resume(dispatch_metadata):
                # A fired timer resumes the workflow its sleep paused, and no
                # step in the handler says so. Start that workflow again, under
                # its own correlation ID, so the steps after the sleep run under
                # a running workflow, as in the Go and TypeScript SDKs. The run
                # itself isn't announced again: the runtime recorded its resume.
                await ctx.emit_async(
                    Started(
                        name=config.name,
                        correlation_id=workflow_correlation_id,
                        parent_correlation_id=run_correlation_id,
                        component_type=ComponentType.WORKFLOW,
                        input_data=input_dict,
                        attempt=getattr(request, "attempt", 0),
                    )
                )
            else:
                logger.debug(
                    f"[_execute_workflow] Skipping run.started and workflow.started for resumed workflow: "
                    f"component={config.name}"
                )

            # Execute workflow
            try:
                with ctx.as_parent():
                    if isinstance(input_dict, dict) and input_dict:
                        result = await config.handler(ctx, **input_dict)
                    else:
                        result = await config.handler(ctx)
                ctx._step_numbers.raise_if_stopped()

            except WaitingForUserInputException:
                # Re-raise to be handled in the outer exception handler
                raise

            except asyncio.CancelledError:
                # Cooperative cancellation (the cancel hook cancelled this
                # task). The run's terminal is written elsewhere, so end the
                # attempt without a failure, as the function path does.
                return _end_lost_attempt(
                    request,
                    event=_RUN_CANCELLED,
                    reason="cancel_signal",
                    component_name=config.name,
                    component_type="workflow",
                    duration_ms=(time.time_ns() - start_time_ns) // 1_000_000,
                )

            except Exception as workflow_error:
                # Calculate workflow duration on failure
                end_time_ns = time.time_ns()
                workflow_duration_ms = (end_time_ns - start_time_ns) // 1_000_000
                error_msg = f"{type(workflow_error).__name__}: {str(workflow_error)}"

                lost = _lost_authority(workflow_error)
                if lost is not None:
                    pull_response = _end_lost_attempt(
                        request,
                        event=lost[0],
                        reason=lost[1],
                        component_name=config.name,
                        component_type="workflow",
                        duration_ms=workflow_duration_ms,
                        error=workflow_error,
                    )
                    if pull_response is not None:
                        return pull_response
                else:
                    logger.error(
                        f"run.failed | run_id={request.invocation_id} component={config.name} "
                        f"type=workflow trace_id={wf_trace_id} duration_ms={workflow_duration_ms} error={error_msg}"
                    )
                    logger.error(
                        f"Workflow failed after {workflow_duration_ms}ms: {error_msg}", exc_info=True
                    )

                # Emit workflow.failed (child of run)
                workflow_failed_event = Failed(
                    name=config.name,
                    correlation_id=workflow_correlation_id,
                    parent_correlation_id=run_correlation_id,
                    component_type=ComponentType.WORKFLOW,
                    error_code=type(workflow_error).__name__,
                    error_message=error_msg,
                    duration_ms=workflow_duration_ms,
                )
                logger.debug(
                    f"[_execute_workflow] Emitting workflow.failed event: "
                    f"component={config.name}, error={error_msg}"
                )
                await ctx.emit_async(workflow_failed_event)

                # Emit run.failed (parent event)
                run_failed_event = Failed(
                    name=config.name,
                    correlation_id=run_correlation_id,
                    parent_correlation_id=None,  # Run events are top-level
                    component_type=ComponentType.RUN,
                    error_code=type(workflow_error).__name__,
                    error_message=error_msg,
                    metadata=_run_failure_metadata(workflow_error),
                )
                logger.debug(
                    f"[_execute_workflow] Emitting run.failed event: "
                    f"component={config.name}, correlation_id={run_correlation_id}"
                )

                pull_response = _pull_terminal_response(
                    request,
                    success=False,
                    error_message=error_msg,
                    error_code=type(workflow_error).__name__,
                    failure_metadata=_run_failure_metadata(workflow_error),
                )
                if pull_response is None:
                    await ctx.emit_async(run_failed_event)
                return pull_response

            # Calculate workflow duration
            end_time_ns = time.time_ns()
            workflow_duration_ms = (end_time_ns - start_time_ns) // 1_000_000

            # Persist workflow entity state
            if hasattr(ctx, "_workflow_entity") and ctx._workflow_entity._state is not None:
                if ctx._workflow_entity._state.has_unpersisted_changes():
                    try:
                        await ctx._workflow_entity._persist_state()
                        logger.debug(
                            f"Persisted WorkflowEntity state for run {request.invocation_id}"
                        )
                    except Exception as persist_error:
                        logger.error(
                            f"Failed to persist WorkflowEntity state: {persist_error}",
                            exc_info=True,
                        )
                        raise RuntimeError(
                            f"STATE_PERSISTENCE_FAILED: {persist_error}"
                        ) from persist_error

            # Emit workflow.completed (child of run)
            workflow_completed_event = Completed(
                name=config.name,
                correlation_id=workflow_correlation_id,
                parent_correlation_id=run_correlation_id,
                component_type=ComponentType.WORKFLOW,
                output_data=result,
                duration_ms=workflow_duration_ms,
            )
            logger.debug(
                f"[_execute_workflow] Emitting workflow.completed event: "
                f"component={config.name}, duration_ms={workflow_duration_ms}"
            )
            await ctx.emit_async(workflow_completed_event)

            # Emit run.completed via event queue (not synchronous return)
            # This ensures proper event ordering: started -> steps -> completed
            run_completed_event = Completed(
                name=config.name,
                correlation_id=run_correlation_id,
                parent_correlation_id=None,  # Run events are top-level
                component_type=ComponentType.RUN,
                output_data=result,
            )
            logger.debug(
                f"[_execute_workflow] Emitting run.completed event: "
                f"component={config.name}, correlation_id={run_correlation_id}"
            )

            pull_response = _pull_terminal_response(
                request,
                success=True,
                output_data=result,
            )
            if pull_response is None:
                await ctx.emit_async(run_completed_event)
            return pull_response

        except DurableSleepSuspension as suspension:
            from .._core import PyWorkerSuspension

            logger.info("Workflow yielded a durable timer suspension")
            return PyExecuteComponentResponse(
                invocation_id=request.invocation_id,
                success=True,
                output_data=b"",
                state_update=None,
                error_message=None,
                metadata={
                    "component_name": config.name,
                    "component_type": "workflow",
                },
                event_type="workflow.paused",
                content_index=0,
                sequence=0,
                attempt=getattr(request, "attempt", 0),
                worker_suspension=PyWorkerSuspension(
                    activation_id=suspension.activation_id,
                    attempt=suspension.attempt,
                    fence_token=suspension.fence_token,
                    timer_key=suspension.timer_key,
                    ready_at_ms=0,
                    input_digest=suspension.input_digest,
                    definition_digest=suspension.definition_digest,
                    continuation=suspension.continuation,
                    delay_ms=suspension.delay_ms,
                ),
            )

        except WaitingForUserInputException as pause:
            # Workflow paused for user input.
            # The workflow.paused event was already emitted and durably acknowledged.
            # Also return an explicit
            # run.paused worker response so the coordinator that owns the
            # dispatch can release its lease immediately. Relying only on the
            # journal notification is racy in HA because another coordinator
            # may own the partition processor.
            logger.info("Workflow paused waiting for user input")
            pause_output = {
                "_paused": True,
                "question": pause.question,
                "pause_index": pause.pause_index,
            }
            pause_metadata = dict(pause.checkpoint_metadata)
            pause_metadata.update(
                {
                    "component_name": config.name,
                    "component_type": "workflow",
                    "pause_index": str(pause.pause_index),
                }
            )
            is_pull = (getattr(request, "metadata", None) or {}).get("dispatch_mode") == "pull"
            return PyExecuteComponentResponse(
                invocation_id=request.invocation_id,
                success=True,
                output_data=json.dumps(pause_output).encode("utf-8"),
                state_update=None,
                error_message=None,
                metadata=pause_metadata,
                event_type="workflow.paused" if is_pull else "run.paused",
                content_index=0,
                sequence=0,
                attempt=getattr(request, "attempt", 0),
            )

        except asyncio.CancelledError:
            # Cancelled before or after the handler ran, while the run was being
            # set up or its result recorded.
            return _end_lost_attempt(
                request,
                event=_RUN_CANCELLED,
                reason="cancel_signal",
                component_name=config.name,
                component_type="workflow",
                duration_ms=(time.time_ns() - start_time_ns) // 1_000_000,
            )

        except Exception as e:
            error_msg = f"{_failure_code(e)}: {str(e)}"
            stack_trace = "".join(_traceback.format_exception(type(e), e, e.__traceback__))
            lost = _lost_authority(e)
            if lost is not None:
                pull_response = _end_lost_attempt(
                    request,
                    event=lost[0],
                    reason=lost[1],
                    component_name=config.name,
                    component_type="workflow",
                    duration_ms=(time.time_ns() - start_time_ns) // 1_000_000,
                    error=e,
                )
                if pull_response is not None:
                    return pull_response
            else:
                logger.error(f"Workflow execution failed: {error_msg}", exc_info=True)

            # If we have a context, emit events through the queue
            if ctx is not None:
                end_time_ns = time.time_ns()
                workflow_duration_ms = (end_time_ns - start_time_ns) // 1_000_000

                # Create short run correlation id (matches pattern of other events)
                outer_run_correlation_id = ctx.run_id[:8]

                # Emit run.failed via event queue
                run_failed_event = Failed(
                    name=config.name,
                    correlation_id=outer_run_correlation_id,
                    parent_correlation_id=None,  # Run events are top-level
                    component_type=ComponentType.RUN,
                    error_code=_failure_code(e),
                    error_message=error_msg,
                )

                if lost is None:
                    outer_trace_id = _trace_id_from_request(request)
                    logger.error(
                        f"run.failed | run_id={request.invocation_id} component={config.name} "
                        f"type=workflow trace_id={outer_trace_id} duration_ms={workflow_duration_ms} error={error_msg}"
                    )
                pull_response = _pull_terminal_response(
                    request,
                    success=False,
                    error_message=error_msg,
                    error_code=_failure_code(e),
                )
                if pull_response is None:
                    await ctx.emit_async(run_failed_event)
                return pull_response

            # Fallback: if no context, return synchronous error response
            metadata = {
                "error_type": _failure_code(e),
                "stack_trace": stack_trace,
                "error": "true",
            }

            return PyExecuteComponentResponse(
                invocation_id=request.invocation_id,
                success=False,
                output_data=b"",
                state_update=None,
                error_message=error_msg,
                metadata=metadata,
                event_type="run.failed",
                content_index=0,
                sequence=0,
                attempt=getattr(request, "attempt", 0),
            )

        finally:
            _reset_current_span_token(span_token)
            if state_adapter_token is not None:
                _entity_state_adapter_ctx.reset(state_adapter_token)
            _state_request_route_ctx.reset(state_route_token)
            if step_state_token is not None:
                stop_using_log(step_state_token)
            if token is not None:
                from ..context import _current_context

                _current_context.reset(token)
