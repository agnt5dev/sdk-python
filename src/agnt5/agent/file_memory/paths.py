"""Paths: which keys the file tools reach, and the key rules in words."""

from __future__ import annotations

import re
from typing import Iterable, Optional

# agent-state's key rules (MEM-22), as the runtime checks them.
_MAX_KEY_BYTES = 200
_KEY_CHARACTERS = re.compile(r"^[A-Za-z0-9_./-]+$")


def under_roots(path: str, roots: Iterable[str]) -> bool:
    """Whether ``path`` is a key under one of ``roots``."""
    return isinstance(path, str) and any(path.startswith(root) for root in roots)


def key_problem(path: str) -> Optional[str]:
    """The key rule ``path`` breaks, in the words a tool result uses, or
    ``None`` when it is a valid key."""
    if len(path.encode("utf-8")) > _MAX_KEY_BYTES:
        return "too long"
    if not path or any(part in ("", ".", "..") for part in path.split("/")):
        return "an empty, '.' or '..' part"
    if not _KEY_CHARACTERS.match(path):
        return "a character that isn't allowed"
    return None


def expand(path: str, thread_id: str) -> str:
    """A core file's path for a run's thread."""
    return path.replace("{thread_id}", thread_id)
