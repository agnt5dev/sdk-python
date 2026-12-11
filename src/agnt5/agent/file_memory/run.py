"""``MemoryRun``: memory's part of one instance run.

The start step runs before the first model call. It creates the starter
files a new instance lacks, then reads the loaded block, and is recorded, so
every attempt and every resume of the run gets the block the first attempt
read, whatever changed since.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from ...exceptions import StateConflictError, StateRefusedError
from ...tool import Tool
from ..timers import _InstanceSteps
from . import consolidation as consolidating
from .block import INDEX, ListedFile, render_block
from .config import FileMemory
from .limits import skip_at_limit
from .offload import Offloader
from .paths import expand, key_problem
from .text import memory_instructions
from .tools import TOOL_NAMES, build_tools


class MemoryRun:
    """Memory for one instance run of an agent declared with ``memory=``."""

    def __init__(
        self,
        memory: FileMemory,
        ctx: Any,
        *,
        who: str,
        thread_id: str,
        consolidation: bool = False,
    ) -> None:
        self.memory = memory
        self.ctx = ctx
        self.who = who
        self.thread_id = thread_id
        self.consolidation = consolidation
        self._offloader: Optional[Offloader] = None
        self.roots = memory.memory_roots
        self.block = ""
        self.left_out_core = False
        self.rearm_bytes: Optional[int] = None

    # -- the start step -------------------------------------------------------

    async def start(self) -> None:
        """Run the start step once per run; a retry or resume gets its record."""
        recorded = await _InstanceSteps(self.ctx)._recorded(
            "memory", "start", {"thread_id": self.thread_id}, self._start
        )
        self.block = recorded["block"]
        self.left_out_core = bool(recorded.get("left_out_core"))
        self.rearm_bytes = recorded.get("rearm_bytes")
        # Each cron call is a recorded step of its own, so a retry or resume
        # gets what the first attempt did.
        await consolidating.keep_cron(self.ctx, self.memory)

    async def _start(self, _step_key: str) -> Dict[str, Any]:
        # The clock is read once, so every comparison in the step agrees.
        now = time.time()
        await self._create_starter_files()
        block = await self._read_block()
        bookkeeping = await self.ctx.state.get_entry(consolidating.BOOKKEEPING_KEY)
        value = bookkeeping.value if bookkeeping is not None else None
        rearm = value.get("rearm_bytes") if isinstance(value, dict) else None
        return {
            "block": block.text,
            "thread_id": self.thread_id,
            "now": now,
            "left_out_core": block.left_out_core,
            "rearm_bytes": rearm if isinstance(rearm, int) else None,
        }

    async def _create_starter_files(self) -> None:
        state = self.ctx.state
        for path, content in self.memory.starter_files.items():
            if await state.get_entry(path) is not None:
                continue
            try:
                await state.set(path, content, expect_version="new")
            except StateConflictError:
                # A value appeared meanwhile; it stays as it is.
                pass
            except StateRefusedError as error:
                # The file is missing this run; the tools still work, and
                # consolidation can free space.
                skip_at_limit(self.ctx, path, error)

    def _core_paths(self) -> List[str]:
        paths = []
        for path in self.memory.core_files:
            if self.consolidation and "{thread_id}" in path:
                # A consolidation run isn't part of any conversation, so it
                # loads no conversation's files.
                continue
            expanded = expand(path, self.thread_id)
            # A thread id that isn't a valid key part leaves out the files
            # named after it, since no file can be kept under it.
            if key_problem(expanded) is None:
                paths.append(expanded)
        return paths

    async def _read_block(self):
        state = self.ctx.state
        listing: List[ListedFile] = []
        for root in self.roots:
            for info in await state.entries(root):
                listing.append(ListedFile(info.key, info.size, info.ephemeral))
        core_paths = self._core_paths()
        values: Dict[str, Any] = {}
        # The index is read even when it isn't a core file: the file list
        # leaves out the files it names.
        listed = {item.key for item in listing}
        reads = core_paths + ([INDEX] if INDEX in listed and INDEX not in core_paths else [])
        for path in reads:
            entry = await state.get_entry(path)
            if entry is not None:
                values[path] = entry.value
        return render_block(
            thread_id=self.thread_id,
            core_paths=core_paths,
            listing=listing,
            values=values,
            budget_bytes=self.memory.budget_bytes,
            consolidation=self.consolidation,
        )

    # -- what the run gets ------------------------------------------------------

    def prompt_text(self) -> str:
        """The memory instructions, then the loaded block, then in a
        consolidation run the consolidation instructions."""
        text = memory_instructions(self.memory, who=self.who) + "\n\n" + self.block
        if self.consolidation:
            text += "\n\n" + consolidating.consolidation_instructions(self.memory)
        return text

    async def finish(self) -> None:
        """At the run's final answer: a consolidation run leaves the total for
        the re-arm check; any other run asks for consolidation when memory is
        near its limit or the block left out a core file."""
        if self.consolidation:
            await consolidating.end_consolidation_run(self.ctx, self.rearm_bytes)
            return
        if self.memory.consolidation is None:
            return
        total = await consolidating.durable_total(self.ctx)
        if consolidating.past_the_mark(total, self.rearm_bytes) or self.left_out_core:
            await consolidating.ask_for_consolidation(self.ctx)

    def tools(self) -> List[Tool]:
        return build_tools(self.roots)

    def owns_tool(self, name: str) -> bool:
        return name in TOOL_NAMES

    async def model_text(self, tool_name: str, tool_call_id: Optional[str], text: str) -> str:
        """What the model reads for a tool's result: the text, or a pointer
        when it is too large. A file tool's result is never offloaded: the
        model asked for that text, and offset and limit already cut it."""
        if self.memory.offload is None or self.owns_tool(tool_name):
            return text
        if self._offloader is None:
            self._offloader = Offloader(self.memory.offload, self.ctx, run_id=self.ctx.run_id)
        return await self._offloader.tool_result(tool_name, tool_call_id, text)


def item_text(item: Any) -> Optional[str]:
    """An inbox item's text, as the run's first message joins it, or
    ``None`` when it has none."""
    import json

    content = item.get("content") if isinstance(item, dict) else item
    if isinstance(content, dict) and isinstance(content.get("message"), str):
        return content["message"]
    if isinstance(content, str):
        return content
    if content is not None:
        return json.dumps(content, sort_keys=True)
    return None


def current_thread_id() -> Optional[str]:
    """The thread of the instance run being run, if this is one."""
    from ..instance_tools import current_instance_turn

    turn = current_instance_turn.get()
    return None if turn is None else turn.conversation_id
