"""Plain ``def`` handlers run in threads, which can't be stopped once started."""

import asyncio
import contextvars
from contextlib import contextmanager
from typing import Any, Callable, Iterator, List, Tuple

#: The lists that note the threads started from here on: one for each group of
#: tool calls this code runs in, as a child agent's tools run inside a call.
_noting: contextvars.ContextVar[Tuple[List["asyncio.Task[Any]"], ...]] = contextvars.ContextVar(
    "agnt5_noted_threads", default=()
)


def threads_are_noted() -> bool:
    """Whether this runs in a tool call beside others, whose threads are noted."""
    return bool(_noting.get())


@contextmanager
def note_threads(started: List["asyncio.Task[Any]"]) -> Iterator[None]:
    """Note in ``started`` the threads that this task starts meanwhile."""
    token = _noting.set((*_noting.get(), started))
    try:
        yield
    finally:
        _noting.reset(token)


async def run_in_thread(func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """``asyncio.to_thread``, noted for those who must wait for the thread.

    Cancelling this leaves a started thread running, as there. One that still
    waits for a free worker doesn't start.
    """
    noting = _noting.get()
    if not noting:
        return await asyncio.to_thread(func, *args, **kwargs)

    begun = given_up = False

    def call() -> Any:
        nonlocal begun
        begun = True
        # This thread ends after the threads it starts in an event loop of its
        # own, which another loop couldn't wait for.
        _noting.set(())
        return None if given_up else func(*args, **kwargs)

    thread = asyncio.create_task(asyncio.to_thread(call))
    for started in noting:
        started.append(thread)
    try:
        return await asyncio.shield(thread)
    except asyncio.CancelledError:
        given_up = True
        if not begun:
            thread.cancel()
        # Nobody reads how it ends, which asyncio would log as an error.
        thread.add_done_callback(lambda ended: ended.cancelled() or ended.exception())
        raise
