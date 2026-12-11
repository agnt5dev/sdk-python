"""Every string the model sees from memory, in one place.

The wording is behavior: the TypeScript and Go SDKs must match it, through
the fixtures in ``tests/fixtures/file_memory/``, so a wording change is a
fixture change first.
"""

from __future__ import annotations

from typing import Optional, Sequence

from .config import THREAD_SUMMARY, FileMemory

# -- the memory instructions --------------------------------------------------

_SUMMARY_DESCRIPTION = (
    "This conversation's summary: what it is about, what was decided and what is "
    "still open. Keep it current as the conversation goes. The conversation id is at "
    'the top of "Loaded memory".'
)
_CORE_DESCRIPTION = "Loaded at the start of each run."

_TOOLS = """## Tools

- memory_read(path, offset, limit): read a file, or some of its lines.
- memory_edit(path, old_text, new_text): replace one exact piece of text. Use it for small changes.
- memory_append(path, text): add text at the end of a file.
- memory_write(path, content): replace a whole file, or create one.
- memory_list(prefix): list files and their sizes.
- memory_delete(path): delete a file.

Keep files short and current. When you learn something that changes an earlier note, edit that note instead of adding another."""

_SAVED_AT_ONCE = (
    'Read any file with memory_read. Your changes are saved at once, but "Loaded '
    "memory\" doesn't change during this run."
)


def who_for(per: Optional[str], key_name: Optional[str]) -> str:
    """Whom an instance's memory is kept for, from the agent's key kind."""
    if per == "user":
        return "the user"
    if per == "group":
        return "the group"
    if per == "resource":
        return f"the {key_name or 'resource'}"
    if per == "agent":
        return "this agent"
    if per == "task":
        return "the task"
    return "the people"


def _shown(path: str) -> str:
    return path.replace("{thread_id}", "<conversation id>")


def _description(text: str) -> str:
    """A starter file's description: its first line, without a leading ``#``."""
    first = text.splitlines()[0] if text else ""
    return first.lstrip("#").strip()


def _joined(names: Sequence[str]) -> str:
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def memory_instructions(memory: FileMemory, *, who: str) -> str:
    """The memory instructions: the same text for every instance and run of
    one declaration, so they hold no thread id and no state."""
    roots = memory.memory_roots
    starters = dict(memory.starter_files)
    lines = [
        "# Memory",
        "",
        f"You have a memory that lasts between conversations: a set of text files kept for "
        f"{who} you work with, and for no one else. Use it to remember what will help you "
        "later: facts about the people you work for, what they prefer, decisions, "
        "corrections, and work in progress. Don't save what you can look up again, and "
        "never save secrets such as passwords or keys.",
        "",
        "## Files",
        "",
        "Every path starts with one of these folders: " + ", ".join(roots) + ".",
        "",
    ]
    for path, text in starters.items():
        lines.append(f"- {path}: {_description(text)}")
    for path in memory.core_files:
        if path in starters:
            continue
        description = _SUMMARY_DESCRIPTION if path == THREAD_SUMMARY else _CORE_DESCRIPTION
        lines.append(f"- {_shown(path)}: {description}")
    if "memory/index.md" in starters and "memory/notes.md" in starters:
        lines += [
            "",
            "When a topic outgrows memory/notes.md, give it its own file, such as "
            "memory/projects/apollo.md, and add a line for it to memory/index.md.",
        ]
    lines += ["", "## What you see", ""]
    if memory.core_files:
        names = [
            "this conversation's summary" if path == THREAD_SUMMARY else _shown(path)
            for path in memory.core_files
        ]
        lines.append(
            f'At the end of this prompt, "Loaded memory" holds {_joined(names)}, as they were '
            f"when this run started, and lists other files. {_SAVED_AT_ONCE}"
        )
    else:
        lines.append(
            f'At the end of this prompt, "Loaded memory" lists your files. {_SAVED_AT_ONCE}'
        )
    lines += ["", _TOOLS]
    text = "\n".join(lines)
    if memory.instructions:
        text += "\n\n" + memory.instructions
    return text


# -- the loaded block ----------------------------------------------------------


def block_header(thread_id: str, *, consolidation: bool = False) -> str:
    mark = " (consolidation)" if consolidation else ""
    return f"# Loaded memory\n\nConversation id: {thread_id}{mark}\n\n"


def file_loaded(path: str, size: int, content: str) -> str:
    # A file can't close its own tag; memory_read returns it unchanged.
    content = content.replace("</file>", "<\\/file>")
    ending = "" if content.endswith("\n") else "\n"
    return f'<file path="{path}" bytes="{size}">\n{content}{ending}</file>\n'


def file_not_written(path: str) -> str:
    return f'<file path="{path}" status="not written yet"/>\n'


def file_too_large(path: str, size: int) -> str:
    return (
        f'<file path="{path}" bytes="{size}" status="not loaded: too large for this prompt; '
        'read it with memory_read"/>\n'
    )


def other_files_heading(*, has_index: bool) -> str:
    # Without an index, no file is left off the list for being named in it.
    return "Other files, not named in memory/index.md:\n" if has_index else "Other files:\n"


def other_file(path: str, size: int) -> str:
    return f"- {path}, {size:,} bytes\n"


def more_files_not_listed(count: int) -> str:
    return f"{count} more files not listed. Use memory_list to see them.\n"


def more_files_left_out(count: int) -> str:
    return f"{count} more files left out to fit. Use memory_list to see them.\n"


# -- tool descriptions ---------------------------------------------------------

READ_DESCRIPTION = (
    "Read a file from your memory. Returns its text. With offset or limit, returns only "
    "those lines, numbered, and the file's line count."
)
EDIT_DESCRIPTION = (
    "Replace one exact piece of text in a memory file. old_text must appear exactly once; "
    "include enough of the surrounding text to make it unique. To create a file, use "
    "memory_write."
)
APPEND_DESCRIPTION = (
    "Add text at the end of a memory file, or create the file with it. Include the line "
    "breaks you want."
)
WRITE_DESCRIPTION = "Replace a memory file's whole content, or create the file."
LIST_DESCRIPTION = (
    "List the files in your memory under a folder, with their sizes in bytes. Leave prefix "
    "empty to list every file."
)
DELETE_DESCRIPTION = "Delete a file from your memory."

PATH_PARAMETER = "The file's path."
READ_PATH_PARAMETER = "The file's path, such as memory/notes.md."
OFFSET_PARAMETER = "The first line to return, counting from 1."
LIMIT_PARAMETER = "How many lines to return."
OLD_TEXT_PARAMETER = "The exact text to replace."
NEW_TEXT_PARAMETER = "The text to put in its place."
APPEND_TEXT_PARAMETER = "The text to add."
CONTENT_PARAMETER = "The file's new content."
PREFIX_PARAMETER = "A folder, such as memory/ or threads/."

# -- tool results ---------------------------------------------------------------


def read_missing(path: str) -> str:
    return f"{path} doesn't exist. Use memory_list to see your files."


def read_not_text(path: str, encoded: str) -> str:
    return (
        f"{path} isn't text, so memory_edit and memory_append won't work on it. "
        f"Its JSON:\n{encoded}"
    )


def read_empty(path: str) -> str:
    return f"{path} is empty."


def read_lines(path: str, first: int, last: int, total: int, numbered: Sequence[str]) -> str:
    return f"{path}, lines {first} to {last} of {total}:\n" + "\n".join(numbered)


def read_past_end(path: str, total: int) -> str:
    return f"{path} has {total} lines."


def edited(path: str) -> str:
    return f"Edited {path}."


def appended(path: str) -> str:
    return f"Appended to {path}."


def wrote(path: str) -> str:
    return f"Wrote {path}."


def listed_line(path: str, size: int, *, ephemeral: bool) -> str:
    line = f"{path}\t{size:,} bytes"
    return line + "\tephemeral" if ephemeral else line


def no_files(prefix: str) -> str:
    return f"No files under {prefix}."


def deleted(path: str) -> str:
    return f"Deleted {path}."


def delete_missing(path: str) -> str:
    return f"{path} doesn't exist, so nothing was deleted."


def outside_roots(path: str, roots: Sequence[str]) -> str:
    return (
        f"{path} isn't in your memory. Paths start with one of: {', '.join(roots)}. "
        "Nothing changed."
    )


# -- refusals --------------------------------------------------------------------

_NOTHING_CHANGED = " Nothing changed."


def text_not_found(path: str) -> str:
    return (
        f"The text to replace isn't in {path}. The file may have changed: read it again "
        "with memory_read, then retry." + _NOTHING_CHANGED
    )


def text_ambiguous(path: str, count: int) -> str:
    return (
        f"The text to replace appears {count} times in {path}. Include more of the "
        "surrounding text so it appears once." + _NOTHING_CHANGED
    )


def edit_missing(path: str) -> str:
    return f"{path} doesn't exist. Use memory_write to create it." + _NOTHING_CHANGED


def not_text(path: str) -> str:
    return (
        f"{path} isn't text, so it can't be edited or appended to. Use memory_write to "
        "replace it." + _NOTHING_CHANGED
    )


def value_limit(path: str, size: int, limit: int) -> str:
    return (
        f"{path} would be {size:,} bytes, over the limit of {limit:,} bytes for one file. "
        "Shorten the text, or split it into several files." + _NOTHING_CHANGED
    )


def total_limit(limit: int) -> str:
    return (
        f"Memory would be over its limit of {limit:,} bytes in all. Delete or merge files "
        "you no longer need, then retry." + _NOTHING_CHANGED
    )


def run_change_limit(limit: int) -> str:
    return (
        f"This run has made {limit} changes, its limit, so no more memory changes can be "
        "made in this run." + _NOTHING_CHANGED
    )


def key_rule(path: str, rule: str) -> str:
    return (
        f"{path} isn't a valid path: {rule}. Use letters, digits, '-', '_', '.' and '/', at "
        "most 200 bytes, with no empty, '.' or '..' part." + _NOTHING_CHANGED
    )


def outside_create() -> str:
    return (
        "Files under outside/ can't be created: they hold content from outside, saved by "
        "the platform." + _NOTHING_CHANGED
    )


def other_refusal(message: str) -> str:
    # A refusal with no text of its own still tells the model nothing changed.
    message = message.rstrip(".")
    return f"{message[:1].upper()}{message[1:]}." + _NOTHING_CHANGED


# -- pointers ----------------------------------------------------------------------

_READ_IT = "Read it with memory_read; offset and limit read it in parts. It starts:\n\n"


def tool_result_what(tool: str) -> str:
    return f"The result of {tool}"


EVENT_WHAT = "An event's content"


def pointer(
    what: str,
    size: int,
    saved_to: str,
    *,
    durable: bool,
    unsaved: int,
    preview: str,
) -> str:
    """``saved_to`` is the key, or the parts, with their versions when
    durable."""
    text = f"{what} was {size:,} bytes, too large to show here, so it was {saved_to}. "
    if unsaved:
        text += f"The last {unsaved:,} bytes weren't saved. "
    if durable:
        text += "It is kept. "
    else:
        text += "It lasts until this run ends, so save anything worth keeping in a memory file. "
    return text + _READ_IT + preview


def saved_to(name: str) -> str:
    return f"saved to {name}"


def saved_in_parts(parts: Sequence[str]) -> str:
    return f"saved in {len(parts)} parts: " + ", ".join(parts)


def part_name(key: str, version: Optional[int]) -> str:
    return key + (f" (version {version})" if version is not None else "")


CUT_AT_RUN_LIMIT = "this run has made its limit of changes"
CUT_MEMORY_FULL = "memory is full"


def cut(text: str, size: int, threshold: int, reason: str) -> str:
    return (
        f"{text}\n\n[Cut: this result was {size:,} bytes. Only the first {threshold:,} are "
        f"shown, because {reason}.]"
    )
