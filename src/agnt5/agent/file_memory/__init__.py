"""File memory for keyed agents: ``Agent(per=..., memory=FileMemory())``.

The agent's model keeps what it learns as files in its instance's durable
state (``ctx.state``), through six tools, and each instance run's prompt
loads the core files.

Preview: these names change without notice, and are importable from here
only until memory is verified.
"""

from .config import DEFAULT_STARTER_FILES, Consolidation, FileMemory, Offload
from .tools import TOOL_NAMES

__all__ = ["DEFAULT_STARTER_FILES", "Consolidation", "FileMemory", "Offload", "TOOL_NAMES"]
