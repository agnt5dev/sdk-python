"""Decide whether a handler's first parameter is the AGNT5 context.

Functions, steps, scorers, tools, input schemas and serverless invocations all
use this one rule, so a handler is called the same way wherever it runs.
"""

from __future__ import annotations

import inspect
import re
import types
import typing
from typing import Any, Callable, Optional

# Names the first parameter may have to receive the context without an annotation.
CONTEXT_PARAM_NAMES = frozenset({"ctx", "context", "_ctx"})

_UNION_STRING = re.compile(r"(?:typing\.)?(?:Optional|Union)\[(.*)\]", re.DOTALL)


def first_parameter(func: Callable[..., Any]) -> Optional[inspect.Parameter]:
    """The handler's first positional parameter, if it has one."""
    try:
        params = list(inspect.signature(func).parameters.values())
    except (TypeError, ValueError):
        return None
    if not params:
        return None
    first = params[0]
    if first.kind not in (first.POSITIONAL_ONLY, first.POSITIONAL_OR_KEYWORD):
        return None
    return first


def takes_context(func: Callable[..., Any]) -> bool:
    """Whether the handler's first parameter is the context.

    It is when the parameter is annotated with a context type, including
    ``Optional[...]`` or a union holding one, and a string annotation whose last
    dotted part names a context type (for example one imported only under
    ``TYPE_CHECKING``). Without such an annotation it is when the parameter is
    named ``ctx``, ``context`` or ``_ctx``; ``ctx`` always is, but ``context``
    or ``_ctx`` annotated with another type, such as ``context: str``, is input.
    """
    first = first_parameter(func)
    if first is None:
        return False
    annotation = _resolved_annotation(func, first)
    if annotation is not inspect.Parameter.empty and _denotes_context(annotation):
        return True
    if first.name == "ctx":
        return True
    if first.name in CONTEXT_PARAM_NAMES:
        return annotation is inspect.Parameter.empty or annotation is Any
    return False


def context_parameter_name(func: Callable[..., Any]) -> Optional[str]:
    """The name of the parameter that receives the context, or None."""
    if not takes_context(func):
        return None
    first = first_parameter(func)
    return first.name if first is not None else None


def _resolved_annotation(func: Callable[..., Any], param: inspect.Parameter) -> Any:
    annotation = param.annotation
    if annotation is inspect.Parameter.empty:
        return annotation
    if isinstance(annotation, str):
        try:
            return typing.get_type_hints(func).get(param.name, annotation)
        except Exception:
            # Names imported only for type checking do not resolve at runtime.
            return annotation
    return annotation


def _context_type_names() -> set[str]:
    from .context import Context

    names = {"Context"}
    pending = [Context]
    while pending:
        cls = pending.pop()
        for sub in cls.__subclasses__():
            names.add(sub.__name__)
            pending.append(sub)
    return names


def _denotes_context(annotation: Any) -> bool:
    from .context import Context

    if isinstance(annotation, str):
        return _string_denotes_context(annotation)
    if isinstance(annotation, typing.ForwardRef):
        return _string_denotes_context(annotation.__forward_arg__)
    origin = typing.get_origin(annotation)
    if origin is typing.Annotated:
        return _denotes_context(typing.get_args(annotation)[0])
    if origin is typing.Union or origin is types.UnionType:
        return any(_denotes_context(arg) for arg in typing.get_args(annotation))
    return isinstance(annotation, type) and issubclass(annotation, Context)


def _string_denotes_context(text: str) -> bool:
    text = text.strip().strip("'\"").strip()
    match = _UNION_STRING.fullmatch(text)
    parts = re.split(r"[|,]", match.group(1)) if match else text.split("|")
    names = _context_type_names()
    for part in parts:
        part = part.strip().strip("'\"").strip()
        if part and part != "None" and part.rsplit(".", 1)[-1] in names:
            return True
    return False
