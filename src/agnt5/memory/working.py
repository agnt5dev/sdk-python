"""Working Memory — structured JSON scratchpad persisted across turns.

A single JSON document per scope that agents can read/write/merge.
Backed by CF_STATE with entity_type="working_memory".

Use cases:
- Track conversation context across turns (turn count, current task, etc.)
- Store extracted facts that the agent decides to remember
- Persist structured data that doesn't fit into simple KV pairs
"""

from __future__ import annotations

import copy
import logging
from typing import Any, Dict, Optional

from .._state_adapter import StateLock
from ..exceptions import StateConflictError
from .types import MemoryScope

logger = logging.getLogger(__name__)


class WorkingMemory:
    """Structured JSON scratchpad persisted across turns.

    Working memory stores a single JSON document per scope. It supports
    full replacement (set) and shallow merge (merge) operations.

    Example:
        ```python
        wm = ctx.memory.working

        # First turn — initialize
        await wm.set({"turn_count": 1, "topic": "travel"})

        # Next turn — merge updates
        await wm.merge({"turn_count": 2, "mood": "curious"})
        # Result: {"turn_count": 2, "topic": "travel", "mood": "curious"}

        # Read current state
        data = await wm.get()  # {"turn_count": 2, "topic": "travel", "mood": "curious"}

        # Clear
        await wm.clear()
        ```
    """

    ENTITY_TYPE = "working_memory"
    ENTITY_KEY = "data"

    def __init__(
        self,
        state_adapter,
        scope: MemoryScope,
        scope_id: str,
    ) -> None:
        """Initialize working memory for a given scope.

        Args:
            state_adapter: StateAdapter instance for platform communication
            scope: Memory scope (SESSION, USER, RUN, GLOBAL)
            scope_id: Scope identifier (session_id, user_id, run_id, or "")
        """
        self._state_adapter = state_adapter
        self._scope = scope
        self._scope_id = scope_id

        self._cache: Optional[Dict[str, Any]] = None
        self._cache_loaded = False
        # Version of the stored state the cache was read at. Saves are
        # checked against it, so a write made by someone else after our read
        # is refused rather than overwritten.
        self._version: Optional[int] = None
        self._lock = StateLock()

    async def _ensure_loaded(self) -> None:
        """Lazy-load from runtime on first access."""
        if self._cache_loaded:
            return

        # A failed read raises StateLoadError. Carrying on with an empty map
        # here would erase every stored key on the next save.
        state, version = await self._state_adapter.load_with_version(
            entity_type=self.ENTITY_TYPE,
            entity_key=self.ENTITY_KEY,
            scope=self._scope.value,
            scope_id=self._scope_id,
        )

        self._cache = state if state else {}
        self._version = version
        self._cache_loaded = True

    async def get(self) -> Dict[str, Any]:
        """Get the current working memory document.

        Returns:
            The working memory dict (empty dict if nothing stored yet)

        Example:
            data = await ctx.memory.working.get()
            turn = data.get("turn_count", 0)
        """
        async with self._lock:
            await self._ensure_loaded()
            return copy.deepcopy(self._cache)  # type: ignore[arg-type]

    async def set(self, value: Dict[str, Any]) -> None:
        """Replace the entire working memory document.

        Args:
            value: New working memory content (must be a JSON-serializable dict)

        Example:
            await ctx.memory.working.set({"topic": "AI", "turn_count": 1})
        """
        async with self._lock:
            self._cache = copy.deepcopy(value)
            self._cache_loaded = True
            await self._save()

    async def merge(self, partial: Dict[str, Any]) -> None:
        """Shallow-merge updates into working memory.

        Existing keys not in `partial` are preserved.
        Keys in `partial` with value `None` are deleted.

        Args:
            partial: Dict of keys to update/add/remove

        Example:
            await ctx.memory.working.merge({"turn_count": 2, "old_key": None})
        """
        async with self._lock:
            await self._ensure_loaded()

            for key, value in partial.items():
                if value is None:
                    self._cache.pop(key, None)  # type: ignore[union-attr]
                else:
                    self._cache[key] = value  # type: ignore[index]

            await self._save()

    async def clear(self) -> None:
        """Clear all working memory.

        Example:
            await ctx.memory.working.clear()
        """
        async with self._lock:
            self._cache = {}
            self._cache_loaded = True
            await self._save()

    async def _save(self) -> None:
        """Persist to runtime with optimistic locking."""
        expected_version = self._version
        if expected_version is None:
            # Nothing was read before this write (a whole-document replace),
            # so there is no earlier read for another writer to invalidate.
            _, expected_version = await self._state_adapter.load_with_version(
                entity_type=self.ENTITY_TYPE,
                entity_key=self.ENTITY_KEY,
                scope=self._scope.value,
                scope_id=self._scope_id,
            )

        try:
            self._version = await self._state_adapter.save_state(
                entity_type=self.ENTITY_TYPE,
                entity_key=self.ENTITY_KEY,
                state=self._cache,
                expected_version=expected_version,
                scope=self._scope.value,
                scope_id=self._scope_id,
            )
        except Exception as e:
            # Drop the copy whatever the failure. After a conflict it is stale;
            # after any other failure it holds a change the caller was told
            # was not saved, which a later write must not persist. The next
            # access reloads what is stored.
            self._cache = None
            self._cache_loaded = False
            self._version = None
            if isinstance(e, StateConflictError):
                raise
            logger.error(
                f"Failed to save working memory ({self._scope.value}:{self._scope_id[:8]}...): {e}"
            )
            raise
