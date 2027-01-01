"""Internal durable-activation execution shared by Python workflow step forms."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import math
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Awaitable, Callable, TypeVar

from ._ids import generate_cid
from ._serialization import deserialize, serialize
from ._step_numbers import _LOOKUPS, STEP_NUMBERING, StepPlace, again_key, failed_before
from .activation import (
    _SUSPEND_QUIET_SECONDS,
    ACTIVATION_WRITES_V1,
    ACTIVATIONS_RECORDED,
    ACTIVATIONS_RECORDED_NONE,
    ActivationClient,
    ActivationDecision,
    ActivationDecisionKind,
    ActivationDefinition,
    ActivationKind,
    ActivationRecoveryPolicy,
    ActivationUsage,
    BeginActivationRequest,
    Earlier,
    InnerFailure,
    StepWrites,
    _reset_current_activation,
    _set_current_activation,
    activation_id,
    canonical_activation_value,
    decode_sha256,
    encode_activation_input,
    recorded_step_error,
    stable_step_key,
    uses_activation_writes,
)
from .events import Completed, ComponentType, Failed, Started
from .exceptions import ActivationError, ActivationErrorCode, DurableSleepSuspension
from .function import FunctionContext, FunctionRegistry

if TYPE_CHECKING:
    from .step import StepConfig
    from .workflow import WorkflowContext

T = TypeVar("T")


def _activation_definition(
    context: WorkflowContext,
) -> tuple[dict[str, str], str, ActivationDefinition]:
    metadata = context._trace_metadata or {}
    project_id = metadata.get("project_id", "") or metadata.get("tenant_id", "")
    component_name = (
        context._workflow_name or metadata.get("component_name", "") or context._workflow_entity.key
    )
    definition_version = metadata.get("activation_definition_version", "")
    if not all((project_id, component_name, definition_version)):
        raise ActivationError(
            ActivationErrorCode.DURABILITY_UNAVAILABLE,
            "durable activation requires project and deployed definition identity",
        )
    definition = ActivationDefinition(
        artifact_sha256=decode_sha256(metadata.get("activation_artifact_sha256", "")),
        component_name=component_name,
        definition_version=definition_version,
        canonical_config=metadata.get("activation_definition_config", '["object",[]]').encode(
            "utf-8"
        ),
    )
    return metadata, project_id, definition


async def _wait_while_steps_in_flight(context: WorkflowContext, delay_ms: int) -> int:
    """Hold the run lease while other steps run; return the delay left to suspend for.

    Suspending releases the lease those steps run under, so they could never
    finish and the resumed run would wait on them forever. The timer runs here
    instead, and only the part left once they finish goes back to the runtime.
    """

    client = context._activation_client
    run_id = context.run_id
    deadline = time.monotonic() + delay_ms / 1000
    held = False
    while True:
        remaining = deadline - time.monotonic()
        if client.others_in_flight(run_id) > 0:
            if remaining <= 0:
                return 0
            held = True
            await client.wait_for_settled(run_id, timeout=remaining)
            continue
        if not held:
            return delay_ms
        if remaining <= 0:
            return 0
        # A branch moving from one step to its next is briefly at zero.
        held = False
        await asyncio.sleep(min(_SUSPEND_QUIET_SECONDS, remaining))
        if client.others_in_flight(run_id) > 0:
            held = True
            continue
        return max(0, math.ceil((deadline - time.monotonic()) * 1000))


# How many attempts of a step ended because the run paused, by the step's id. It
# is saved with the steps, where the versions before ignore it.
_PAUSED = "__agnt5__/paused@"


def _pauses(context: WorkflowContext, step_id: str) -> int:
    return int(context._workflow_entity.get_completed_step(_PAUSED + step_id) or 0)


async def note_pause(context: WorkflowContext, client: ActivationClient) -> None:
    """Save that the run pauses here, so it uses up no try of a step.

    A resumed run starts the steps around the pause again, each as its next
    attempt. An attempt that ended with its worker isn't noted, and still counts
    as a try.
    """
    for step_id in await client.attempts_ended_by_pause(context.run_id):
        context._workflow_entity._save_step_event(
            {
                "step_name": _PAUSED + step_id,
                "handler_name": "pause",
                "input": None,
                "result": str(_pauses(context, step_id) + 1),
            }
        )


def _record_timer(
    context: WorkflowContext, timer_key: str, input_value: Any, *, recorded_by_runtime: bool
) -> None:
    context._workflow_entity.record_step_completion(
        timer_key, "sleep", input_value, None, recorded_by_runtime=recorded_by_runtime
    )


# What a named pause finished by its worker records, where the versions before
# recorded null. They ignore it.
_NAMED_PAUSE_OUTPUT = {"call": 0}


async def run_named_sleep(context: WorkflowContext, timer_key: str, delay_ms: int) -> None:
    """Run one call of a named pause: the first one, the second, and so on.

    The versions before knew a pause by its name alone and skipped the later
    ones. The first call keeps their key, so a run that moves between versions
    doesn't start its pause again. When a version before saved it, the run may
    have skipped the second one already, so the name keeps the old rule.
    """
    saved_steps = context._saved_steps
    call = saved_steps.next(timer_key)
    if call.number == 0:
        known = asyncio.get_running_loop().create_future()
        context._old_pauses[timer_key] = known

        def decide(old: bool) -> None:
            if known.done():
                return
            known.set_result(old)
            if not old and not saved_steps.has_note(timer_key):
                saved_steps.note_first(call)

        try:
            await run_durable_sleep(
                context, timer_key=timer_key, delay_ms=delay_ms, decide_old=decide
            )
        finally:
            if not known.done():
                known.set_result(False)
        return

    # Shielded, so cancelling this pause doesn't cancel what the others wait for.
    if await asyncio.shield(context._old_pauses[timer_key]):
        saved_steps.note_old_answer(timer_key)
        await run_durable_sleep(context, timer_key=timer_key, delay_ms=delay_ms)
        return
    name = timer_key.removeprefix("sleep:")
    await run_durable_sleep(context, timer_key=f"sleep#{call.number}:{name}", delay_ms=delay_ms)


async def run_durable_sleep(
    context: WorkflowContext,
    *,
    timer_key: str,
    delay_ms: int,
    decide_old: Callable[[bool], None] | None = None,
) -> None:
    """Admit a timer activation, then suspend, or wait here while steps are in flight.

    ``decide_old`` is told whether a version before saved this pause, as soon
    as that is known.
    """

    def decide(old: bool) -> None:
        if decide_old is not None:
            decide_old(old)

    context._step_numbers.raise_if_stopped()
    noted = context._saved_steps.has_note(timer_key)
    if context._workflow_entity.has_completed_step(timer_key):
        decide(not noted)
        return

    metadata, project_id, definition = _activation_definition(context)
    worker_session_id = metadata.get("worker_session_id", "") or metadata.get("worker_id", "")
    run_authority = metadata.get("run_authority", "") or context.run_id
    lease_authority = metadata.get("lease_authority", "") or metadata.get("lease_id", "")
    if not all((worker_session_id, run_authority, lease_authority)):
        raise ActivationError(
            ActivationErrorCode.DURABILITY_UNAVAILABLE,
            "durable sleep requires worker-session, run, and lease authority",
        )

    input_value = {"delay_ms": delay_ms, "timer_key": timer_key}
    input_digest = hashlib.sha256(canonical_activation_value(input_value)).digest()
    request = BeginActivationRequest(
        project_id=project_id,
        run_id=context.run_id,
        parent_activation_id=metadata.get("parent_activation_id", ""),
        kind=ActivationKind.TIMER,
        stable_key=timer_key,
        input_digest=input_digest,
        definition_digest=definition.digest,
        recovery_policy=ActivationRecoveryPolicy.DURABLE_STEPS,
        worker_session_id=worker_session_id,
        run_authority=run_authority.encode("utf-8"),
        lease_authority=lease_authority.encode("utf-8"),
        display_name=timer_key,
        input_data=encode_activation_input(input_value),
    )
    expected_id = activation_id(
        request.project_id,
        request.run_id,
        request.parent_activation_id,
        request.kind,
        request.stable_key,
    )
    resumed_timer_key = metadata.get("timer_key", "")
    resumed_activation_id = metadata.get("activation_id", "")
    if resumed_timer_key == timer_key:
        if resumed_activation_id != expected_id:
            raise ActivationError(
                ActivationErrorCode.NON_DETERMINISTIC_REPLAY,
                "timer resume authority does not match the deterministic sleep activation",
                activation_id=resumed_activation_id,
            )
        decide(not noted)
        context._step_numbers.past_pause = True
        # A fired timer's activation stays suspended in the runtime, so a later
        # begin for it would wait, not replay. Its pause keeps it instead.
        _record_timer(context, timer_key, input_value, recorded_by_runtime=False)
        return

    client = context._activation_client
    with client.track(context.run_id):
        decision = await client.begin(request)
        if decision.kind is ActivationDecisionKind.REPLAY:
            output = decision.replay_output
            decide(not noted and (not output or deserialize(output) != _NAMED_PAUSE_OUTPUT))
            _record_timer(context, timer_key, input_value, recorded_by_runtime=True)
            return
        if decision.kind is not ActivationDecisionKind.EXECUTE:
            from .activation import _decision_error

            raise _decision_error(decision)

        decide(False)
        remaining_ms = await _wait_while_steps_in_flight(context, delay_ms)
        if remaining_ms <= 0:
            await client.complete(
                request,
                decision,
                output=encode_activation_input(
                    None if decide_old is None else _NAMED_PAUSE_OUTPUT
                ),
                usage=ActivationUsage(latency_ms=delay_ms),
            )
            _record_timer(context, timer_key, input_value, recorded_by_runtime=True)
            return

    await note_pause(context, client)
    entity = context._workflow_entity
    if context._resume_state_by_reference:
        # The resumed run replays recorded steps and timers from the runtime,
        # and the runtime caps a continuation's size.
        continuation: dict[str, Any] = {
            "completed_steps": entity.resume_completed_steps(by_reference=True),
            "step_events": entity.resume_step_events(by_reference=True),
            "workflow_correlation_id": context._correlation_id,
        }
    else:
        continuation = {
            "completed_steps": entity._completed_steps,
            "step_events": entity._step_events,
            "workflow_correlation_id": context._correlation_id,
        }
    state = context._workflow_entity._state
    if state is not None:
        continuation["workflow_state"] = state.get_state_snapshot()
    marker = context._step_numbers.marker(f"timer:{timer_key}")
    if marker is not None:
        continuation[STEP_NUMBERING] = marker

    raise DurableSleepSuspension(
        activation_id=decision.activation_id,
        attempt=decision.attempt,
        fence_token=decision.fence_token,
        timer_key=timer_key,
        input_digest=input_digest,
        definition_digest=definition.digest,
        continuation=serialize(continuation),
        delay_ms=remaining_ms,
    )


async def execute_checkpoint_callable(
    context: WorkflowContext,
    name: str,
    step_key: str,
    func_or_awaitable: Callable[..., Awaitable[T]] | Awaitable[T],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> T:
    """Execute only the user-code portion of an arbitrary checkpoint step."""

    with context.memo_child_scope("step", step_key):
        if inspect.isasyncgen(func_or_awaitable):
            return await context._consume_streaming_result(func_or_awaitable, name)
        if inspect.iscoroutine(func_or_awaitable) or inspect.isawaitable(func_or_awaitable):
            return await func_or_awaitable
        if callable(func_or_awaitable):
            call_result = func_or_awaitable(*args, **kwargs)
            if inspect.isasyncgen(call_result):
                return await context._consume_streaming_result(call_result, name)
            if inspect.iscoroutine(call_result) or inspect.isawaitable(call_result):
                return await call_result
            return call_result
        raise ValueError(
            f"step() second argument must be awaitable or callable, got {type(func_or_awaitable)}"
        )


async def execute_function_callable(
    context: WorkflowContext,
    handler_name: str,
    step_name: str,
    step_key: str,
    step_correlation_id: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """Execute the language-local @function body and its nested lifecycle events."""

    from .context import _current_context, set_current_context
    from .tracing import create_span

    func_config = FunctionRegistry.get(handler_name)
    if func_config is None:
        raise ValueError(f"Function '{handler_name}' not found in registry")
    with create_span(
        f"workflow.task.{handler_name}",
        "function",
        context._runtime_context,
        {
            "step_name": step_name,
            "handler_name": handler_name,
            "run_id": context.run_id,
            **context._span_payload_policy.attributes("input", {"args": args, "kwargs": kwargs}),
        },
    ) as span:
        func_correlation_id = generate_cid()
        func_context = FunctionContext(
            run_id=context.run_id,
            correlation_id=func_correlation_id,
            parent_correlation_id=step_correlation_id,
            runtime_context=context._runtime_context,
            worker=context._worker,
            trace_metadata=context._trace_metadata,
            memo_namespace=context.allocate_memo_child_scope("step", step_key),
            activation_client=context._activation_client,
        )
        func_context._span_payload_policy = context._span_payload_policy
        # Named like its function.started event (ctx.progress reports too).
        func_context._component_name = handler_name
        if len(args) == 1 and isinstance(args[0], dict):
            function_input = args[0]
        elif kwargs.get("input") and isinstance(kwargs.get("input"), dict):
            function_input = kwargs["input"]
        elif kwargs:
            function_input = dict(kwargs)
        else:
            function_input = {"args": list(args)} if args else {}
        await context._emit_checkpoint_async(
            Started(
                name=handler_name,
                correlation_id=func_correlation_id,
                parent_correlation_id=step_correlation_id,
                component_type=ComponentType.FUNCTION,
                input_data=function_input,
                attempt=0,
            )
        )
        function_started_at = time.time_ns()
        context_token = set_current_context(func_context)
        call_kwargs = dict(kwargs)
        try:
            try:
                from ._workflow_function import call_workflow_function

                result = await call_workflow_function(
                    context, func_config, func_context, step_name, args, call_kwargs
                )
            finally:
                _current_context.reset(context_token)

            for key, value in context._span_payload_policy.attributes("output", result).items():
                span.set_attribute(key, value)
            await context._emit_checkpoint_async(
                Completed(
                    name=handler_name,
                    correlation_id=func_correlation_id,
                    parent_correlation_id=step_correlation_id,
                    component_type=ComponentType.FUNCTION,
                    output_data=result if isinstance(result, dict) else {"result": result},
                    duration_ms=(time.time_ns() - function_started_at) // 1_000_000,
                )
            )
            return result
        except Exception as error:
            await context._emit_checkpoint_async(
                Failed(
                    name=handler_name,
                    correlation_id=func_correlation_id,
                    parent_correlation_id=step_correlation_id,
                    component_type=ComponentType.FUNCTION,
                    error_code=type(error).__name__,
                    error_message=str(error),
                    duration_ms=(time.time_ns() - function_started_at) // 1_000_000,
                )
            )
            span.set_attribute("error", "true")
            span.set_attribute("error.message", str(error))
            span.set_attribute("error.type", type(error).__name__)
            raise


def _step_writes(context: WorkflowContext) -> StepWrites | None:
    """The invocation's step-write bookkeeping, or None when its steps use the
    classic calls: the session didn't negotiate step writes, or the run was
    assigned with activations already recorded, as a retried or resumed run
    is."""

    if not uses_activation_writes(context._trace_metadata):
        return None
    writes = getattr(context, "_step_writes", None)
    if writes is None:
        writes = StepWrites()
        context._step_writes = writes
    return writes


def _outer_start_may_be_missing(metadata: dict[str, str]) -> bool:
    """Whether a crashed attempt may have run a step the runtime never saw start.

    A step recorded with one write leaves nothing when its worker stops halfway,
    while the steps inside it are recorded. The runtime says when a run has
    nothing recorded at all.
    """
    from .workflow import is_resume_dispatch

    return (
        metadata.get(ACTIVATION_WRITES_V1) == "true"
        and metadata.get(ACTIVATIONS_RECORDED) != ACTIVATIONS_RECORDED_NONE
        and not is_resume_dispatch(metadata)
    )


async def _old_inner_step(
    context: WorkflowContext, request: BeginActivationRequest, place: StepPlace
) -> Earlier | None:
    """The result an inner step got under the number an earlier version gave it.

    That version numbered each try of the outer step anew. When the step failed
    in one try and finished in a later one, this raises the failure, as that
    version would: the outer step's next try then gets to the result.
    """

    client = context._activation_client
    numbers = context._step_numbers
    outer, old = place.outer, place.old_ordinal
    if outer is None or old is None:
        return None
    moved = numbers.moved_before_the_pause
    if not (outer.interrupted or moved):
        return None
    project_id, run_id = request.project_id, request.run_id
    old_keys = [stable_step_key(place.name, number) for number in range(old, old + _LOOKUPS)]
    # A result recorded here comes first: a step of the workflow's own can have
    # the old number.
    finished = await numbers.finished(client, project_id, run_id, [request.stable_key, *old_keys])
    if not finished or finished[0] == 0:
        return None
    if outer.interrupted:
        # The lookup ignores the parent. A begin names it, and returns the
        # result without an attempt of its own. When the number has neither a
        # result nor a failure, this starts a step that never finishes, which
        # doesn't hold up the run.
        metadata = context._trace_metadata or {}
        decision = await client.begin(
            replace(
                request,
                parent_activation_id=metadata.get("parent_activation_id", ""),
                stable_key=old_keys[0],
            )
        )
        if decision.kind is ActivationDecisionKind.REPLAY and decision.replay_output is not None:
            return Earlier(deserialize(decision.replay_output))
        failure = recorded_step_error(decision)
        if failure is not None:
            raise _OldFailureError from failure
        if decision.kind is not ActivationDecisionKind.EXECUTE:
            from .activation import _decision_error

            raise _decision_error(decision)
    if moved:
        numbers.stop(place.name)
    return None


class _OldFailureError(Exception):
    """Holds the failure an earlier version recorded, as its cause."""


def _with_key(request: BeginActivationRequest, key: str) -> BeginActivationRequest:
    return request if key == request.stable_key else replace(request, stable_key=key)


async def run_durable_step(
    context: WorkflowContext,
    *,
    name: str,
    step_key: str,
    handler_name: str,
    input_value: Any,
    execute: Callable[[str], Awaitable[T]],
    step_config: StepConfig | None = None,
    place: StepPlace | None = None,
) -> T:
    """Run one step through the journal-authoritative activation protocol.

    ``place`` says which step this one is inside. A read such as the run's
    time has none.
    """

    numbers = context._step_numbers
    numbers.raise_if_stopped()
    outer = place.outer if place is not None else None
    metadata = context._trace_metadata or {}
    project_id = metadata.get("project_id", "") or metadata.get("tenant_id", "")
    worker_session_id = metadata.get("worker_session_id", "") or metadata.get("worker_id", "")
    run_authority = metadata.get("run_authority", "") or context.run_id
    lease_authority = metadata.get("lease_authority", "") or metadata.get("lease_id", "")
    component_name = (
        context._workflow_name or metadata.get("component_name", "") or context._workflow_entity.key
    )
    definition_version = metadata.get("activation_definition_version", "")
    if not all(
        (
            project_id,
            context.run_id,
            worker_session_id,
            run_authority,
            lease_authority,
            component_name,
            definition_version,
        )
    ):
        raise ActivationError(
            ActivationErrorCode.DURABILITY_UNAVAILABLE,
            "durable activation requires project, run, worker-session, run, lease, and definition authority",
        )
    canonical_config = metadata.get("activation_definition_config", '["object",[]]').encode("utf-8")
    definition = ActivationDefinition(
        artifact_sha256=decode_sha256(metadata.get("activation_artifact_sha256", "")),
        component_name=component_name,
        definition_version=definition_version,
        canonical_config=canonical_config,
    )
    from .step import in_declared_step

    if place is not None:
        parent_activation_id = place.parent_activation_id
    else:
        parent_activation_id = (
            context.activation.activation_id
            if context.activation is not None and in_declared_step()
            else ""
        )
    request = BeginActivationRequest(
        project_id=project_id,
        run_id=context.run_id,
        parent_activation_id=parent_activation_id or metadata.get("parent_activation_id", ""),
        kind=ActivationKind.STEP,
        stable_key=step_key,
        input_digest=hashlib.sha256(canonical_activation_value(input_value)).digest(),
        definition_digest=definition.digest,
        recovery_policy=ActivationRecoveryPolicy.DURABLE_STEPS,
        worker_session_id=worker_session_id,
        run_authority=run_authority.encode("utf-8"),
        lease_authority=lease_authority.encode("utf-8"),
        display_name=name,
        input_data=encode_activation_input(
            {"step_name": name, "handler_name": handler_name, "input": input_value}
        ),
    )
    function_config = (
        step_config if step_config is not None else FunctionRegistry.get(handler_name)
    )
    retry_policy = function_config.retries if function_config is not None else None
    max_attempts = retry_policy.max_attempts if retry_policy is not None else 1

    async def retry_delay(attempt: int) -> None:
        import asyncio

        from ._retry_utils import calculate_backoff_delay
        from .types import BackoffPolicy

        await asyncio.sleep(
            calculate_backoff_delay(
                attempt - 1, retry_policy, function_config.backoff or BackoffPolicy()
            )
        )

    started_at = time.monotonic()
    # The runtime journals the activation itself as the step boundary record
    # (workflow.step.started/completed/failed keyed by the activation id), so
    # the SDK emits nothing here. While the step executes, the activation is
    # the current activation and the ambient parent for nested function.*
    # events, stream deltas, and logs.
    activation_token = None
    activation_cid = ""
    interrupted: bool | None = None
    # A step that runs again under a new key keeps its first identity for the
    # steps inside it, so the finished ones keep their results.
    identity = activation_id(
        project_id, context.run_id, request.parent_activation_id, request.kind, step_key
    )

    def on_admitted(decision: ActivationDecision) -> None:
        nonlocal activation_token, activation_cid, interrupted
        if decision.kind is not ActivationDecisionKind.EXECUTE:
            return
        if interrupted is None:
            # Decided once: a try after a failure in this attempt says nothing
            # about an earlier one.
            interrupted = (
                decision.attempt > 1
                or (outer is not None and outer.interrupted)
                or _outer_start_may_be_missing(metadata)
            )
        # A written step that falls back can run again as the attempt the
        # runtime admits: that admission replaces the one it ran under, or
        # the step would stay the current activation after it ends.
        release()
        activation_cid = decision.activation_id
        activation_token = _set_current_activation(
            decision,
            identity=identity,
            interrupted=interrupted,
            again=failed_once,
            retried=max_attempts > 1,
        )
        context._step_event_stack.append(decision.activation_id)

    def release() -> None:
        nonlocal activation_token, activation_cid
        if activation_cid and context._step_event_stack:
            if context._step_event_stack[-1] == activation_cid:
                context._step_event_stack.pop()
            else:
                context._logger.warning(
                    f"Step event stack mismatch in durable step: expected {activation_cid}, "
                    f"got {context._step_event_stack[-1]}"
                )
        if activation_token is not None:
            _reset_current_activation(activation_token)
            activation_token = None
        activation_cid = ""

    earlier: Earlier | None = None

    async def before_execute(decision: ActivationDecision) -> Earlier | None:
        if place is not None and place.may_have_moved and numbers.old_run:
            await numbers.check_moved(
                client, project_id, context.run_id, place.name, place.ordinal + 1
            )
        if earlier is None or decision.attempt > 1:
            return None
        numbers.reused.add(stable_step_key(place.name, place.old_ordinal))
        return earlier

    client = context._activation_client
    failed_here = failed_before.get()
    failed = replayed = failed_once = False

    def on_failed(*_: Any) -> None:
        nonlocal failed, failed_once
        failed = failed_once = True
        context._questions.failed()
        release()

    def on_failure_replayed() -> None:
        nonlocal failed, replayed
        failed = replayed = True

    def on_skipped(_attempt: int | None) -> None:
        # Its attempt says nothing: a step that is recorded with one write
        # leaves none when it pauses.
        context._questions.skipped(step_key)

    async def run_once(request: BeginActivationRequest) -> T:
        nonlocal earlier, failed
        if place is not None and place.old_ordinal is not None:
            # Before the begin: once the step has started here, a later attempt
            # takes it for one with the new numbers and doesn't look again.
            try:
                earlier = await _old_inner_step(context, request, place)
            except _OldFailureError as old:
                failed = True
                raise old.__cause__ from None
        result, _receipt = await client.run(
            request,
            lambda: execute(activation_cid),
            encode_output=serialize,
            decode_output=deserialize,
            latency_ms=lambda: int((time.monotonic() - started_at) * 1000),
            on_admitted=on_admitted,
            on_completed=lambda _decision, _receipt: release(),
            on_failed=on_failed,
            failure_retryable=max_attempts > 1,
            max_attempts=max_attempts,
            retry_delay=retry_delay if retry_policy is not None else None,
            failure_is_raised_again=True,
            step_writes=_step_writes(context),
            before_execute=before_execute,
            on_failure_replayed=on_failure_replayed,
            on_skipped=on_skipped,
            pauses=_pauses(context, request.activation_id),
        )
        return result

    # Only a step with a number of its own inside another one runs again.
    inner = place is not None and outer is not None and place.old_ordinal is not None
    try:
        while True:
            key = again_key(step_key, numbers.again[step_key]) if inner else step_key
            failed = replayed = False
            try:
                result = await run_once(_with_key(request, key))
                break
            except Exception as error:
                if not (inner and failed):
                    raise
                if replayed:
                    if numbers.again[step_key]:
                        # This try is to run it, and that key was used up
                        # before a crash.
                        numbers.again[step_key] += 1
                        continue
                    later = await numbers.later_try(client, project_id, context.run_id, step_key)
                    if later is not None:
                        numbers.again[step_key] = later
                        continue
                times = numbers.again[step_key]

                def run_again() -> None:
                    numbers.again[step_key] = times + 1

                outer.failures[step_key] = InnerFailure(error, run_again)
                failed_before.set((*failed_here, step_key))
                raise
    finally:
        release()
        context._questions.ended(identity)
    if outer is not None:
        for earlier_failure in failed_here:
            if earlier_failure in outer.failures:
                outer.failures[earlier_failure].acted_on = True
    context._workflow_entity.record_step_completion(
        step_key, handler_name, input_value, result, recorded_by_runtime=True
    )
    return result
