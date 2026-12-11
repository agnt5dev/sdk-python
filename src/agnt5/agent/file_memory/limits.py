"""Memory's own state writes at the state's limits.

A starter file or the consolidation bookkeeping value is memory's write,
not the model's, so a refusal at the total limit or the run change limit
mustn't fail a run that has done its work. Memory skips the write, and the
run's log says why. Consolidation, which can free space, still runs.
"""

from __future__ import annotations

import logging
from typing import Any

from ...exceptions import StateRefusedError

logger = logging.getLogger(__name__)

_WHY = {
    "total_limit": "the instance's state is full",
    "run_change_limit": "the run is at its state change limit",
}


def skip_at_limit(ctx: Any, key: str, error: StateRefusedError) -> None:
    """Log the skipped write in the run's log, or raise ``error`` when it is
    any refusal but the state's limits."""
    why = _WHY.get(error.reason)
    if why is None:
        raise error
    run_logger = getattr(ctx, "logger", None) or logger
    run_logger.warning("Memory couldn't save %s: %s", key, why)
