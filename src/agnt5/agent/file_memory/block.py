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


INDEX = "memory/index.md"

#: The most other files the block lists.
FILE_LIST_LENGTH = 50


def _bytes(part: str) -> int:
    return len(part.encode("utf-8"))


def render_block(
    *,
    thread_id: str,
    core_paths: Sequence[str],
    listing: Sequence[ListedFile],
    values: Mapping[str, Any],
    budget_bytes: int,
    consolidation: bool = False,
) -> Block:
    """Render the block within ``budget_bytes`` of UTF-8.

    ``core_paths`` are the core files for this run, ``{thread_id}`` already
    expanded, in order. ``values`` holds each one that has a value, and
    ``memory/index.md``'s when it has one, whether or not it is a core file.

    The frame, a one-line entry for every core file and, when there are
    other files, the list's heading and its longest closing line are
    counted first: they are always there. A core file then loads in full
    in place of its one-line entry if the rest of the budget holds it, in
    order; later files that still fit load. The rest goes to the list.
    """
    sizes = {item.key: item.size for item in listing}
    core = set(core_paths)
    index_text = values.get(INDEX)
    index_text = index_text if isinstance(index_text, str) else None
    others = sorted(
        {
            item.key
            for item in listing
            if not item.ephemeral
            and item.key not in core
            and not (index_text is not None and item.key in index_text)
        }
    )

    header = text.block_header(thread_id, consolidation=consolidation)
    heading = (
        ("\n" if core_paths else "") + text.other_files_heading(has_index=index_text is not None)
        if others
        else ""
    )
    longest_tail = text.more_files_left_out(len(others)) if others else ""

    # Each core file starts as its one-line entry.
    entries = []
    for path in core_paths:
        if path in values:
            value = values[path]
            size = sizes.get(path, _size(value))
            entries.append(
                [text.file_too_large(path, size), text.file_loaded(path, size, _content(value))]
            )
        else:
            entries.append([text.file_not_written(path), None])
    room = budget_bytes - _bytes(header) - _bytes(heading) - _bytes(longest_tail)
    room -= sum(_bytes(line) for line, _ in entries)

    left_out_core = False
    parts = [header]
    for line, full in entries:
        if full is not None and _bytes(full) - _bytes(line) <= room:
            room -= _bytes(full) - _bytes(line)
            parts.append(full)
        else:
            left_out_core = left_out_core or full is not None
            parts.append(line)

    if others:
        parts.append(heading)
        shown = 0
        for path in others[:FILE_LIST_LENGTH]:
            line = text.other_file(path, sizes[path])
            if _bytes(line) > room:
                break
            room -= _bytes(line)
            parts.append(line)
            shown += 1
        if shown < min(len(others), FILE_LIST_LENGTH):
            parts.append(text.more_files_left_out(len(others) - shown))
        elif shown < len(others):
            parts.append(text.more_files_not_listed(len(others) - shown))
    return Block(text="".join(parts).rstrip("\n"), left_out_core=left_out_core)
