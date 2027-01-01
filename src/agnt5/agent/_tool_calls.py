"""Running the tool calls of one model reply together."""

import asyncio
import contextvars
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Set,
    Tuple,
)

from .._threads import note_threads
from ..exceptions import WaitingForUserInputException, _fails_the_run
from ..tool import _find_workflow_context, tool_policy_decides


@dataclass
class ChildReservation:
    """What a child agent started beside others would otherwise settle for
    itself, in whichever order the children got there."""

    agent: Any
    #: The key of the child's record. Children of one name are numbered.
    stable_key: Optional[str]
    #: The conversation the child starts from. The children save theirs in the
    #: same place, so one could read what another just wrote.
    history: Optional[List[Any]] = None


_reservation: contextvars.ContextVar[Optional[ChildReservation]] = contextvars.ContextVar(
    "agnt5_child_reservation", default=None
)


def take_reservation(agent: Any) -> Optional[ChildReservation]:
    """What was reserved for this run of ``agent``, once: an agent nested
    inside it settles its own."""

    reserved = _reservation.get()
    if reserved is None or reserved.agent is not agent:
        return None
    _reservation.set(None)
    return reserved


class CallHeldBack(BaseException):
    """A call that is left for the run's next attempt, as a call before it
    ended this one."""


@dataclass
class ToolCallRun:
    """One tool call of a reply, from its start to how it ended."""

    index: int
    call: Dict[str, Any]
    tool: Any
    correlation_id: str
    emit_lifecycle: bool
    started_at: float
    #: Runs the tool. None when there is no tool to run or the call failed first.
    start: Optional[Callable[[], Awaitable[Any]]] = None
    #: What the tool is called with, or None when it is not.
    arguments: Any = None
    reservation: Optional[ChildReservation] = None
    result: Any = None
    error: Optional[BaseException] = None
    duration_ms: int = 0
    #: The calls to child agents before this one that run beside it.
    children_before: List["ToolCallRun"] = field(default_factory=list)
    #: The calls before this one, among those beside it, that may ask a person.
    #: Set only if this one may too.
    asking_before: List["ToolCallRun"] = field(default_factory=list)
    ended: asyncio.Event = field(default_factory=asyncio.Event)

    async def callback_turn(self) -> None:
        """Wait to run ``after_tool`` for a child agent.

        It runs outside the child's record, so its durable calls are numbered
        with the caller's own. Run as the children finish, they would get
        other numbers on a replay. One that didn't get to its callback, as it
        waits for approval or failed the run, gets to it on the next attempt.
        """
        for before in self.children_before:
            await before.ended.wait()
            if before.error is not None and (
                not isinstance(before.error, Exception) or _fails_the_run(before.error)
            ):
                raise CallHeldBack

    async def finish(self) -> None:
        """Run the call and keep how it ended."""
        try:
            if self.start is not None and self.error is None:
                # A person gets one question at a time. A call that asked beside
                # another would only run to its question again.
                for before in self.asking_before:
                    await before.ended.wait()
                    if isinstance(before.error, (WaitingForUserInputException, CallHeldBack)):
                        raise CallHeldBack
                if self.reservation is not None:
                    _reservation.set(self.reservation)
                self.result = await self.start()
        except BaseException as error:
            self.error = error
        self.duration_ms = int((time.time() - self.started_at) * 1000)
        self.ended.set()

    @property
    def hands_off(self) -> bool:
        return isinstance(self.result, dict) and bool(self.result.get("_handoff"))


def _can_be_replayed(context: Any) -> bool:
    """Whether a later attempt can replay this run.

    A replay matches work that has no record of its own by the order it
    happened in, so calls that overlap could swap places.
    """

    seen: Set[int] = set()
    while context is not None and id(context) not in seen:
        seen.add(id(context))
        if getattr(context, "_worker", None) is not None or getattr(
            context, "_workerless_replay", False
        ):
            return True
        context = getattr(context, "parent_context", None)
    return False


def _paused_on_an_earlier_version(context: Any) -> bool:
    """Whether the run goes on from a pause that an earlier version saved.

    Its answers are found by the order of the questions, which is only certain
    while the calls run one after another, as they did there.
    """

    numbers = getattr(_find_workflow_context(context), "_step_numbers", None)
    return numbers is not None and numbers.old_run


def _agents_under(agent: Any, seen: Optional[Set[int]] = None) -> Iterator[Any]:
    """``agent`` and every agent it can run."""

    seen = set() if seen is None else seen
    if id(agent) in seen:
        return
    seen.add(id(agent))
    yield agent
    for tool in agent.tools.values():
        if tool.wrapped_agent is not None:
            yield from _agents_under(tool.wrapped_agent, seen)
    for handoff in agent.handoffs:
        yield from _agents_under(handoff.agent, seen)


def _agent_can_overlap(agent: Any) -> bool:
    for nested in _agents_under(agent):
        for tool in nested.tools.values():
            if tool.waits_for_user or tool.confirmation:
                return False  # Answers are matched to pauses by position.
            if tool._runs_in_order and nested.sandbox is None:
                return False  # It works in the workspace of the agent calling it.
    return True


def _may_ask(tool: Any) -> bool:
    if tool is None or tool.wrapped_agent is None:
        return tool is not None and tool._may_ask
    return any(
        nested_tool._may_ask
        for agent in _agents_under(tool.wrapped_agent)
        for nested_tool in agent.tools.values()
    )


def _sandboxes(tool: Any) -> Set[int]:
    """The sandboxes a call to ``tool`` works in, besides its caller's: the one
    the tool was made with, or those of the agents it runs and of their tools."""

    if tool is None:
        return set()
    boxes = [tool._sandbox]
    if tool.wrapped_agent is not None:
        for agent in _agents_under(tool.wrapped_agent):
            boxes += [agent.sandbox, *(nested._sandbox for nested in agent.tools.values())]
    return {id(box) for box in boxes if box is not None}


def _can_overlap(call: Dict[str, Any], tool: Any, context: Any, ids: Counter) -> bool:
    if tool is None:
        return True  # Only gives the model an error.
    if tool.waits_for_user or tool._runs_in_order:
        return False
    metadata = getattr(context, "_trace_metadata", None) or {}
    if metadata.get("agnt5.eval.tool_faults") or metadata.get("agnt5_eval_tool_faults"):
        return False  # An eval places its faults by counting calls.
    recorded = (
        metadata.get("durable_activation_v1") == "true"
        and getattr(context, "_activation_client", None) is not None
    )
    if not recorded and _can_be_replayed(context):
        return False  # What its tools do is matched by order.
    if tool.wrapped_agent is not None:
        # The child agent has its own record. One that brings the caller's own
        # sandbox works in the files the other calls use, then closes it.
        return _agent_can_overlap(tool.wrapped_agent) and (
            id(getattr(context, "sandbox", None)) not in _sandboxes(tool)
        )
    if not tool.durable or (tool.confirmation and not tool_policy_decides(tool, context)):
        return False
    # The id names the record, so two calls that share one share a record.
    return not recorded or ids[call.get("id")] == 1


def group_tool_calls(
    calls: List[Dict[str, Any]],
    tools: Dict[str, Any],
    context: Any,
    limit: Optional[int] = None,
    both_callbacks: bool = False,
) -> List[List[Tuple[int, Dict[str, Any]]]]:
    """Split a reply's calls into groups that run one after another.

    The calls of a group run together. A call that must keep its place, such
    as one that asks a person or hands off, is a group of its own, so the
    calls before it have finished and those after it haven't started. With a
    ``limit`` of 1 every call is.

    ``both_callbacks`` says the agent has a ``before_tool`` and an
    ``after_tool``. Around a child agent both run outside its record, so a
    replay matches their durable calls by order. Beside another call that order
    would change with the limit, and from what earlier versions saved.
    """

    if limit == 1 or _paused_on_an_earlier_version(context):
        return [[(index, call)] for index, call in enumerate(calls)]
    ids = Counter(call["id"] for call in calls if call.get("id"))
    agents_alone = both_callbacks and _can_be_replayed(context)
    groups: List[List[Tuple[int, Dict[str, Any]]]] = []
    # The sandboxes in use in the last group, or None if nothing may join it.
    in_use: Optional[Set[int]] = None
    # Those its agents use. An agent can write in one, and closes its own when
    # it ends. The tools that may join a group only read.
    agents_use: Set[int] = set()
    for index, call in enumerate(calls):
        tool = tools.get(call["name"])
        sandboxes = _sandboxes(tool)
        runs_agent = tool is not None and tool.wrapped_agent is not None
        together = _can_overlap(call, tool, context, ids) and not (runs_agent and agents_alone)
        if (
            together
            and in_use is not None
            and not (sandboxes & (in_use if runs_agent else agents_use))
        ):
            groups[-1].append((index, call))
            in_use |= sandboxes
        else:
            groups.append([(index, call)])
            in_use = set(sandboxes) if together else None
            agents_use = set()
        if runs_agent:
            agents_use |= sandboxes
    return groups


async def finished_calls(
    runs: List[ToolCallRun], *, in_order: bool, limit: Optional[int] = None, drain: bool = False
) -> AsyncIterator[ToolCallRun]:
    """Run the calls together, at most ``limit`` at once, and give each as it
    finishes, or, ``in_order``, once it and every call before it has.

    One call failing doesn't stop the others: a call cut short may have done
    its work, and a retry of the run couldn't tell. Those waiting for one of
    the ``limit`` start too. Closing this stops them all, and waits for those in
    a thread, which can't be stopped.
    With ``drain``, so does cancelling it.
    """

    threads: List["asyncio.Task[Any]"] = []
    if len(runs) == 1:
        with note_threads(threads) if drain else nullcontext():
            await runs[0].finish()
        if isinstance(runs[0].error, asyncio.CancelledError):
            await asyncio.gather(*threads, return_exceptions=True)
        yield runs[0]
        return
    children: List[ToolCallRun] = []
    asking: List[ToolCallRun] = []
    for run in runs:
        run.children_before = list(children)
        if run.tool is not None and run.tool.wrapped_agent is not None:
            children.append(run)
        if _may_ask(run.tool):
            run.asking_before = list(asking)
            asking.append(run)

    slots = asyncio.Semaphore(limit or len(runs))

    async def finish(run: ToolCallRun) -> None:
        waits = slots.locked()
        async with slots:
            if waits:
                run.started_at = time.time()
            with note_threads(threads):
                await run.finish()

    tasks = {asyncio.create_task(finish(run)): run for run in runs}
    # A handoff ends the run, so it comes after every other call.
    handoffs: List[ToolCallRun] = []
    closed = False
    try:
        waiting = set(tasks)
        while waiting:
            if in_order:
                next_task = next(task for task in tasks if task in waiting)
                await asyncio.wait([next_task])
                done = {next_task}
            else:
                done, _ = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
            waiting -= done
            for run in sorted((tasks[task] for task in done), key=lambda run: run.index):
                if run.hands_off:
                    handoffs.append(run)
                else:
                    yield run
        for run in sorted(handoffs, key=lambda run: run.index):
            yield run
    except GeneratorExit:
        closed = True
        raise
    except asyncio.CancelledError:
        closed = drain
        raise
    finally:
        left = [task for task in tasks if not task.done()]
        for task in left:
            task.cancel()
        await asyncio.gather(*left, return_exceptions=True)
        if closed:
            # Whoever closed this may count on nothing running any more.
            await asyncio.gather(*threads, return_exceptions=True)
