"""The six file tools. Each makes one ``ctx.state`` call on the key its path
names, so every change is versioned, applies once and is in the change log
like any change a tool makes.

The tools never pass ``expect_version``: a run's own changes need none, and
``edit`` and ``append`` lose no change made since the run read the file.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence

from ...exceptions import StateRefusedError
from ...tool import Tool
from . import text
from .paths import key_problem, under_roots

#: The tools' names, in the order the model's tool list ends with them.
TOOL_NAMES = (
    "memory_read",
    "memory_edit",
    "memory_append",
    "memory_write",
    "memory_list",
    "memory_delete",
)


# agent-state's limits, as its refusals name them.
_VALUE_LIMIT_BYTES = 64 * 1024
_TOTAL_LIMIT_BYTES = 1024 * 1024
_RUN_CHANGE_LIMIT = 100


def _first_number(message: str, pattern: str) -> Optional[int]:
    found = re.search(pattern, message or "")
    return int(found.group(1)) if found else None


def refusal_text(error: StateRefusedError, path: str) -> str:
    """The result the model gets for a change agent-state refused. Every one
    says what to do next, and that nothing changed."""
    reason, message = error.reason, str(error)
    if reason == "text_not_found":
        return text.text_not_found(path)
    if reason == "text_ambiguous":
        # The count is in agent-state's message; reading the file to count
        # would be a second state call for one tool call.
        count = _first_number(message, r"(\d+) times")
        if count is not None:
            return text.text_ambiguous(path, count)
    if reason == "no_value":
        return text.edit_missing(path)
    if reason == "not_text":
        return text.not_text(path)
    if reason == "value_limit":
        # The runtime says "would be N bytes"; the SDK's own check "is N bytes".
        size = _first_number(message, r"(\d+) bytes")
        if size is not None:
            return text.value_limit(path, size, _VALUE_LIMIT_BYTES)
    if reason == "total_limit":
        return text.total_limit(_TOTAL_LIMIT_BYTES)
    if reason == "run_change_limit":
        return text.run_change_limit(_RUN_CHANGE_LIMIT)
    if reason == "key_rule":
        return text.key_rule(path, key_problem(path) or "a character that isn't allowed")
    if reason == "reserved_prefix":
        return text.outside_create()
    return text.other_refusal(message)


def _schema(properties: Dict[str, Any], required: Sequence[str]) -> Dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(required)}


def _string(description: str) -> Dict[str, str]:
    return {"type": "string", "description": description}


def _integer(description: str) -> Dict[str, str]:
    return {"type": "integer", "description": description}


class _FileTools:
    """The tools of one run, over the memory roots it may reach."""

    def __init__(self, roots: Sequence[str]) -> None:
        self.roots = tuple(roots)

    def _outside(self, path: str) -> Optional[str]:
        """The result for a path the tools won't send to agent-state: one
        outside the roots, or one that breaks the key rules."""
        if not under_roots(path, self.roots):
            return text.outside_roots(path, self.roots)
        problem = key_problem(path)
        if problem is not None:
            return text.key_rule(path, problem)
        return None

    async def read(
        self, ctx: Any, path: str, offset: Optional[int] = None, limit: Optional[int] = None
    ) -> str:
        refused = self._outside(path)
        if refused:
            return refused
        entry = await ctx.state.get_entry(path)
        if entry is None:
            return text.read_missing(path)
        value = entry.value
        if not isinstance(value, str):
            return text.read_not_text(path, json.dumps(value, ensure_ascii=False))
        if offset is None and limit is None:
            return value if value else text.read_empty(path)
        lines = value.splitlines()
        first = max(1, int(offset or 1))
        if first > len(lines):
            return text.read_past_end(path, len(lines))
        count = len(lines) - first + 1 if limit is None else max(1, int(limit))
        last = min(len(lines), first + count - 1)
        numbered = [f"{number}\t{lines[number - 1]}" for number in range(first, last + 1)]
        return text.read_lines(path, first, last, len(lines), numbered)

    async def edit(self, ctx: Any, path: str, old_text: str, new_text: str) -> str:
        refused = self._outside(path)
        if refused:
            return refused
        try:
            await ctx.state.edit(path, old_text, new_text)
        except StateRefusedError as error:
            return refusal_text(error, path)
        return text.edited(path)

    async def append(self, ctx: Any, path: str, text_to_add: str) -> str:
        refused = self._outside(path)
        if refused:
            return refused
        try:
            await ctx.state.append(path, text_to_add)
        except StateRefusedError as error:
            return refusal_text(error, path)
        return text.appended(path)

    async def write(self, ctx: Any, path: str, content: str) -> str:
        refused = self._outside(path)
        if refused:
            return refused
        try:
            await ctx.state.set(path, content)
        except StateRefusedError as error:
            return refusal_text(error, path)
        return text.wrote(path)

    async def list(self, ctx: Any, prefix: str = "") -> str:
        prefix = prefix or ""
        if prefix and not under_roots(prefix, self.roots):
            # A prefix shorter than a root, such as "mem", reaches the roots
            # that start with it, and nothing outside them.
            reached = [root for root in self.roots if root.startswith(prefix)]
            if not reached:
                return text.outside_roots(prefix, self.roots)
        else:
            reached = [prefix] if prefix else list(self.roots)
        files = {}
        for reach in reached:
            for info in await ctx.state.entries(reach):
                if under_roots(info.key, self.roots):
                    files[info.key] = info
        if not files:
            return text.no_files(prefix or ", ".join(self.roots))
        return "\n".join(
            text.listed_line(key, files[key].size, ephemeral=files[key].ephemeral)
            for key in sorted(files)
        )

    async def delete(self, ctx: Any, path: str) -> str:
        refused = self._outside(path)
        if refused:
            return refused
        # A listing, not a read, tells "deleted" from "didn't exist": delete
        # raises nothing for a missing key.
        exists = any(info.key == path for info in await ctx.state.entries(path))
        if not exists:
            return text.delete_missing(path)
        try:
            await ctx.state.delete(path)
        except StateRefusedError as error:
            return refusal_text(error, path)
        return text.deleted(path)


def build_tools(roots: Sequence[str]) -> List[Tool]:
    """The six tools, in order, for a run that reaches ``roots``."""
    files = _FileTools(roots)

    # The handlers' ctx has no annotation: Tool warns about any but Context,
    # and this module's annotations are strings.

    async def memory_read(
        ctx, path: str, offset: Optional[int] = None, limit: Optional[int] = None
    ) -> str:
        return await files.read(ctx, path, offset, limit)

    async def memory_edit(ctx, path: str, old_text: str, new_text: str) -> str:
        return await files.edit(ctx, path, old_text, new_text)

    async def memory_append(ctx, path: str, text: str) -> str:
        return await files.append(ctx, path, text)

    async def memory_write(ctx, path: str, content: str) -> str:
        return await files.write(ctx, path, content)

    async def memory_list(ctx, prefix: str = "") -> str:
        return await files.list(ctx, prefix)

    async def memory_delete(ctx, path: str) -> str:
        return await files.delete(ctx, path)

    tools = [
        Tool(
            "memory_read",
            text.READ_DESCRIPTION,
            memory_read,
            input_schema=_schema(
                {
                    "path": _string(text.READ_PATH_PARAMETER),
                    "offset": _integer(text.OFFSET_PARAMETER),
                    "limit": _integer(text.LIMIT_PARAMETER),
                },
                ["path"],
            ),
        ),
        Tool(
            "memory_edit",
            text.EDIT_DESCRIPTION,
            memory_edit,
            input_schema=_schema(
                {
                    "path": _string(text.PATH_PARAMETER),
                    "old_text": _string(text.OLD_TEXT_PARAMETER),
                    "new_text": _string(text.NEW_TEXT_PARAMETER),
                },
                ["path", "old_text", "new_text"],
            ),
        ),
        Tool(
            "memory_append",
            text.APPEND_DESCRIPTION,
            memory_append,
            input_schema=_schema(
                {
                    "path": _string(text.PATH_PARAMETER),
                    "text": _string(text.APPEND_TEXT_PARAMETER),
                },
                ["path", "text"],
            ),
        ),
        Tool(
            "memory_write",
            text.WRITE_DESCRIPTION,
            memory_write,
            input_schema=_schema(
                {
                    "path": _string(text.PATH_PARAMETER),
                    "content": _string(text.CONTENT_PARAMETER),
                },
                ["path", "content"],
            ),
        ),
        Tool(
            "memory_list",
            text.LIST_DESCRIPTION,
            memory_list,
            input_schema=_schema({"prefix": _string(text.PREFIX_PARAMETER)}, []),
        ),
        Tool(
            "memory_delete",
            text.DELETE_DESCRIPTION,
            memory_delete,
            input_schema=_schema({"path": _string(text.PATH_PARAMETER)}, ["path"]),
        ),
    ]
    for memory_tool in tools:
        # They share the same files.
        memory_tool._runs_in_order = True
    return tools
