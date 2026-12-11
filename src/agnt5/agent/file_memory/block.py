"""The loaded block: the core files and the list of other files, as the
system prompt holds them.

Pure: a function of the listing and the core files' values only, so two runs
that read the same state in the same thread get the same bytes, and the
fixtures drive it directly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from . import text


@dataclass(frozen=True)
class ListedFile:
    """A key under the memory roots, as the start step listed it."""

    key: str
    size: int
    ephemeral: bool = False


@dataclass(frozen=True)
class Block:
    text: str
    left_out_core: bool
    """A core file with a value didn't load, for the budget."""


def _content(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _size(value: Any) -> int:
    # Bytes as agent-state counts them: the value's JSON encoding.
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def render_block(
    *,
    thread_id: str,
    core_paths: Sequence[str],
    listing: Sequence[ListedFile],
    values: Mapping[str, Any],
) -> Block:
    """Render the block.

    ``core_paths`` are the core files for this run, ``{thread_id}`` already
    expanded, in order. ``values`` holds each one that has a value.
    """
    sizes = {item.key: item.size for item in listing}
    parts = [text.block_header(thread_id)]
    for path in core_paths:
        if path not in values:
            parts.append(text.file_not_written(path))
            continue
        value = values[path]
        parts.append(text.file_loaded(path, sizes.get(path, _size(value)), _content(value)))
    return Block(text="".join(parts).rstrip("\n"), left_out_core=False)
