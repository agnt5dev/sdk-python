"""Offloading: a tool result or event too large for the prompt is saved
under ``offload/``, and the model gets a pointer to it in its place.

The key comes from the run and the tool call, or the event's item id, so a
retry builds the same key, and the save's change id comes from the key and
the text, so a retry gets the first save's answer and saves nothing again.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, List, Optional, Tuple

from ...exceptions import StateRefusedError
from . import text
from .config import Offload

#: A value holds at most this many bytes of JSON, so a part does too.
VALUE_LIMIT_BYTES = 64 * 1024
#: The most parts one result is saved in.
OFFLOAD_PARTS = 4
PREVIEW_BYTES = 1024

_NOT_A_KEY_CHARACTER = re.compile(r"[^A-Za-z0-9_.-]")
# Room for "offload/", "-", the hash and "/4" within the 200-byte key limit.
_MAX_TOOL_NAME = 150


def _digest(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]


def tool_result_key(tool: str, run_id: str, tool_call_id: str) -> str:
    # A tool's name may hold characters a key can't, so they become "-".
    name = _NOT_A_KEY_CHARACTER.sub("-", tool)[:_MAX_TOOL_NAME] or "tool"
    return f"offload/{name}-{_digest(f'{run_id}/{tool_call_id}')}"


def event_key(item_id: str) -> str:
    return f"offload/event-{_digest(item_id)}"


def _encoded_size(character: str) -> int:
    if character in '"\\' or character < " ":
        return len(json.dumps(character)) - 2
    return len(character.encode("utf-8"))


def _string_result(text_: str) -> str:
    """The string a JSON-encoded string result holds, or the text as it is."""
    if not text_.startswith('"'):
        return text_
    try:
        decoded = json.loads(text_)
    except ValueError:
        return text_
    return decoded if isinstance(decoded, str) else text_


def split_parts(text_: str, *, most: int = OFFLOAD_PARTS) -> Tuple[List[str], int]:
    """Cut ``text_`` at character boundaries into at most ``most`` parts
    whose JSON encodings each fit a value. Returns the parts and the bytes
    of UTF-8 left over."""
    parts: List[str] = []
    start, used = 0, 2  # a JSON string's quotes
    for index, character in enumerate(text_):
        size = _encoded_size(character)
        if used + size > VALUE_LIMIT_BYTES:
            parts.append(text_[start:index])
            start, used = index, 2
            if len(parts) == most:
                break
        used += size
    else:
        parts.append(text_[start:])
        start = len(text_)
    unsaved = len(text_[start:].encode("utf-8")) if len(parts) == most else 0
    return parts, unsaved


def _cut_to(text_: str, limit_bytes: int) -> str:
    return text_.encode("utf-8")[:limit_bytes].decode("utf-8", "ignore")


class Offloader:
    """Offloading for one run."""

    def __init__(self, offload: Offload, ctx: Any, *, run_id: str) -> None:
        self.offload = offload
        self.ctx = ctx
        self.run_id = run_id
        self._unnamed = 0

    async def tool_result(self, tool: str, tool_call_id: Optional[str], text_: str) -> str:
        """The text the model gets for a tool's result."""
        if not self._too_large(text_):
            return text_
        # A tool that returns a string reaches the model JSON-encoded, all on
        # one line. Its own text is saved, so the model can read it by lines.
        saved = _string_result(text_)
        if not self._too_large(saved):
            return text_
        if not tool_call_id:
            # Without a call id, the order of the run's calls names it, which
            # a retry repeats.
            self._unnamed += 1
            tool_call_id = f"#{self._unnamed}"
        key = tool_result_key(tool, self.run_id, tool_call_id)
        return await self._save(key, text.tool_result_what(tool), saved)

    async def event(self, item_id: str, text_: str) -> str:
        """The text the model gets for an event's content."""
        if not self._too_large(text_):
            return text_
        return await self._save(event_key(item_id), text.EVENT_WHAT, text_)

    def _too_large(self, text_: str) -> bool:
        return len(text_.encode("utf-8")) > self.offload.threshold_bytes

    async def _save(self, key: str, what: str, text_: str) -> str:
        size = len(text_.encode("utf-8"))
        durable = self.offload.durable
        if len(json.dumps(text_, ensure_ascii=False).encode("utf-8")) <= VALUE_LIMIT_BYTES:
            pieces, unsaved = [(key, text_)], 0
        else:
            parts, unsaved = split_parts(text_)
            pieces = [(f"{key}/{number}", part) for number, part in enumerate(parts, 1)]
        names = []
        for piece_key, piece in pieces:
            try:
                write = await self.ctx.state.set(piece_key, piece, ephemeral=not durable)
            except StateRefusedError as error:
                return self._refused(error, text_, size)
            version = write.version if durable else None
            names.append(text.part_name(write.key or piece_key, version))
        saved = text.saved_to(names[0]) if len(names) == 1 else text.saved_in_parts(names)
        preview = _cut_to(text_, PREVIEW_BYTES)
        return text.pointer(what, size, saved, durable=durable, unsaved=unsaved, preview=preview)

    def _refused(self, error: StateRefusedError, text_: str, size: int) -> str:
        reasons = {
            "run_change_limit": text.CUT_AT_RUN_LIMIT,
            "total_limit": text.CUT_MEMORY_FULL,
        }
        reason = reasons.get(error.reason)
        if reason is None:
            raise error
        threshold = self.offload.threshold_bytes
        return text.cut(_cut_to(text_, threshold), size, threshold, reason)
