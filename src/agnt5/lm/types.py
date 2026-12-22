"""LM types: enums, messages, and configuration dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Sequence, Union

from .._schema_utils import coerce_structured_output, parse_structured_text

_UNSET: Any = object()


class MessageRole(str, Enum):
    """Message role in conversation."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True)
class TextPart:
    """Text in a message's content, beside file parts.

    Attributes:
        text: The text.
    """

    text: str
    type: Literal["text"] = "text"


@dataclass(frozen=True)
class FilePart:
    """A file in a message's content: an image, a PDF or audio.

    The model call checks the part before any provider request and raises
    ``InvalidDataContentError`` for an empty or malformed ``media_type`` or
    ``data`` that isn't valid base64, ``UnsupportedFunctionalityError`` when
    the model, provider or message role can't take the file, and
    ``FileTooLargeError`` over 20 MiB per file or 50 MiB per call. URL data
    is not supported yet and raises ``UnsupportedFunctionalityError``.

    Attributes:
        data: The file's bytes, a base64 string, or a base64 ``data:`` URL.
        media_type: An IANA media type such as ``"image/png"``.
        filename: Sent to providers that take one, such as for PDFs on
            Anthropic and OpenAI.
    """

    data: Union[bytes, str]
    media_type: str
    filename: Optional[str] = None
    type: Literal["file"] = "file"


Content = Union[str, TextPart, FilePart, Sequence[Union[TextPart, FilePart, Dict[str, Any]]]]
"""A message's content: a string, a list of ``TextPart`` and ``FilePart``, or
one part on its own, which is read as a list of one.

A list holds part objects only; a bare string in one raises
``InvalidDataContentError`` at the model call. A part may also be a dict in
the AI SDK's serialized form, ``{"type": "text", "text": ...}`` or
``{"type": "file", "data": ..., "mediaType": ..., "filename": ...}``.
"""


def _content_value(content: Content) -> Union[str, List[Any]]:
    # A string stays a string, so text-only messages are exactly what they
    # were; any other sequence becomes a list the message owns.
    if isinstance(content, str):
        return content
    if isinstance(content, (TextPart, FilePart)):
        return [content]
    if isinstance(content, (bytes, bytearray, memoryview)):
        # Bytes are a sequence of ints, not of parts. A file needs a media
        # type, so it has to be a FilePart.
        from ..exceptions import InvalidDataContentError

        raise InvalidDataContentError(
            "Invalid data content: message content can't be bytes; "
            "pass FilePart(data, media_type) instead",
            content=content,
        )
    return list(content)


@dataclass
class Message:
    """Conversation message.

    ``content`` is a string, or a list of ``TextPart`` and ``FilePart``.
    ``Message.user`` and ``Message.assistant`` also take a single part, which
    they wrap in a list, and raise ``InvalidDataContentError`` for bytes.
    """

    role: MessageRole
    content: Union[str, List[Union[TextPart, FilePart]]]
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None

    @staticmethod
    def system(content: str) -> Message:
        return Message(role=MessageRole.SYSTEM, content=content)

    @staticmethod
    def user(content: Content) -> Message:
        return Message(role=MessageRole.USER, content=_content_value(content))

    @staticmethod
    def assistant(
        content: Content = "",
        tool_calls: Optional[List[Dict[str, Any]]] = None,
    ) -> Message:
        return Message(
            role=MessageRole.ASSISTANT, content=_content_value(content), tool_calls=tool_calls
        )

    @staticmethod
    def tool_result(tool_call_id: str, content: str) -> Message:
        return Message(role=MessageRole.USER, content=content, tool_call_id=tool_call_id)


@dataclass
class ToolDefinition:
    """Tool definition for LLM."""

    name: str
    description: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None


class ToolChoice(str, Enum):
    """Tool choice mode."""

    AUTO = "auto"
    NONE = "none"
    REQUIRED = "required"


class BuiltInTool(str, Enum):
    """Provider-hosted tools enabled via `Agent(built_in_tools=[...])`.

    Each variant maps to one or more provider-side tool names — OpenAI uses
    `web_search_preview`, Anthropic surfaces `web_search` in its tool_use
    blocks, etc. The string value of each variant is the OpenAI name for
    backward compatibility; cross-provider names live in
    `BUILT_IN_TOOL_PROVIDER_NAMES` below.
    """

    WEB_SEARCH = "web_search_preview"
    CODE_INTERPRETER = "code_interpreter"
    FILE_SEARCH = "file_search"
    # Anthropic-only today. OpenAI's web_search_preview already includes
    # fetched content; Gemini has no separate fetch tool. Setting WEB_FETCH
    # on those providers is silently dropped at request build.
    WEB_FETCH = "web_fetch"


# Names a built-in tool may surface as in `response.tool_calls` across providers.
# The Agent dispatch loop uses this set to recognize server-side built-in tool
# calls so it doesn't try to execute them locally.
#
# - OpenAI Responses API uses the same string as the request type
#   (`web_search_preview`, `code_interpreter`, `file_search`).
# - Anthropic's web_search/web_fetch surfaces tool_use blocks named
#   `web_search` / `web_fetch` (the request `name` field).
# - Gemini's `google_search` does NOT surface as tool_calls — it returns
#   grounding metadata, not function calls — so no Gemini name appears here.
BUILT_IN_TOOL_PROVIDER_NAMES: Dict[BuiltInTool, frozenset] = {
    BuiltInTool.WEB_SEARCH: frozenset({"web_search_preview", "web_search"}),
    BuiltInTool.CODE_INTERPRETER: frozenset({"code_interpreter"}),
    BuiltInTool.FILE_SEARCH: frozenset({"file_search"}),
    BuiltInTool.WEB_FETCH: frozenset({"web_fetch"}),
}


def built_in_tool_names(tools) -> "set[str]":
    """Return all provider-side names that should be treated as server-side
    calls for the given list of BuiltInTools."""
    out: set[str] = set()
    for tool in tools:
        out.update(BUILT_IN_TOOL_PROVIDER_NAMES.get(tool, frozenset({tool.value})))
    return out


class ReasoningEffort(str, Enum):
    """How much a reasoning model thinks before answering.

    Models accept different subsets: gpt-6 takes none/low/medium/high and
    rejects minimal; gpt-5 takes minimal/low/medium/high.
    """

    NONE = "none"
    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Modality(str, Enum):
    """Output modalities for multimodal models."""

    TEXT = "text"
    AUDIO = "audio"
    IMAGE = "image"


@dataclass
class ModelConfig:
    """Advanced model configuration for custom endpoints."""

    base_url: Optional[str] = None
    api_key: Optional[str] = None
    timeout: Optional[int] = None
    headers: Optional[Dict[str, str]] = None


@dataclass
class GenerationConfig:
    """LLM generation configuration."""

    # Standard parameters
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    cache: Optional["PromptCache"] = None
    # Deprecated compatibility aliases. Prefer ``cache=PromptCache(...)`` or
    # ``cache=True`` through the helper APIs.
    cache_control: bool = False
    cache_ttl: Optional[str] = None
    google_cached_content: Optional[str] = None

    # Responses API specific
    built_in_tools: List[BuiltInTool] = field(default_factory=list)
    reasoning_effort: Optional[ReasoningEffort] = None
    modalities: Optional[List[Modality]] = None
    store: Optional[bool] = None
    previous_response_id: Optional[str] = None
    recovery_policy: Optional[str] = None


@dataclass
class PromptCache:
    """Provider-neutral prompt-cache policy."""

    enabled: bool = True
    ttl: Optional[str] = None
    key: Optional[str] = None
    retention: Optional[str] = None
    resource: Optional[str] = None


@dataclass
class TokenUsage:
    """Token usage statistics."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    # Input tokens served from the prompt cache (cache hits). Subset of
    # ``prompt_tokens``.
    cached_tokens: int = 0
    # Input tokens written to the prompt cache (cache writes). Anthropic-style
    # providers only.
    cache_creation_tokens: int = 0
    web_search_requests: int = 0


@dataclass(frozen=True)
class Citation:
    """A source the model cited, such as a page found by built-in web search.

    Attributes:
        url: The source's URL. For Gemini this is a Google redirect to the page.
        title: The source's title, or for Gemini usually its domain.
        cited_text: The passage the provider quoted from the source, when it
            sends one.
    """

    url: str
    title: Optional[str] = None
    cited_text: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Citation":
        return cls(
            url=str(data.get("url", "")),
            title=data.get("title"),
            cited_text=data.get("cited_text"),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {"url": self.url, "title": self.title, "cited_text": self.cited_text}


def citations_from_dicts(items: Any) -> List[Citation]:
    """Builds citations from the dicts the native layer and journal carry."""
    if not items:
        return []
    return [
        Citation.from_dict(item) for item in items if isinstance(item, dict) and item.get("url")
    ]


def add_unique_citations(target: List[Citation], citations: List[Citation]) -> None:
    """Appends citations not already in ``target``, keeping their order."""
    for citation in citations:
        if citation not in target:
            target.append(citation)


@dataclass
class GenerateResponse:
    """Response from LLM generation."""

    text: str
    usage: Optional[TokenUsage] = None
    finish_reason: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    response_id: Optional[str] = None
    # Sources the provider cited; empty when it cited none.
    citations: List[Citation] = field(default_factory=list)
    _rust_response: Optional[Any] = field(default=None, repr=False)
    # Structured-output binding (set by LMClient.generate). Never serialized:
    # replay re-derives the parsed value from `text`.
    _response_format: Optional[Any] = field(default=None, repr=False, compare=False)
    _structured_requested: bool = field(default=False, repr=False, compare=False)
    _structured_cache: Any = field(default=_UNSET, init=False, repr=False, compare=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GenerateResponse":
        """Create from dict (for memoization cache)."""
        usage = None
        if data.get("usage"):
            usage = TokenUsage(**data["usage"])
        return cls(
            text=data.get("text", ""),
            usage=usage,
            finish_reason=data.get("finish_reason"),
            tool_calls=data.get("tool_calls"),
            response_id=data.get("response_id"),
            citations=citations_from_dicts(data.get("citations")),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dict (for memoization cache)."""
        result: Dict[str, Any] = {"text": self.text}
        if self.usage:
            result["usage"] = {
                "prompt_tokens": self.usage.prompt_tokens,
                "completion_tokens": self.usage.completion_tokens,
                "total_tokens": self.usage.total_tokens,
                "cached_tokens": self.usage.cached_tokens,
                "cache_creation_tokens": self.usage.cache_creation_tokens,
                "web_search_requests": self.usage.web_search_requests,
            }
        if self.finish_reason:
            result["finish_reason"] = self.finish_reason
        if self.tool_calls:
            result["tool_calls"] = self.tool_calls
        if self.response_id:
            result["response_id"] = self.response_id
        # Kept in the cached result so a replayed call still has its sources.
        if self.citations:
            result["citations"] = [citation.to_dict() for citation in self.citations]
        return result

    @property
    def structured_output(self) -> Optional[Any]:
        """Parsed structured output (Pydantic model, dataclass, or dict).

        Populated when the request asked for structured output
        (``response_format`` / ``response_schema``). Prefers the provider's
        parsed object and falls back to parsing ``text`` as JSON, so it is also
        available after checkpoint replay. Returns ``None`` when the output is
        not valid JSON or fails validation against ``response_format``.
        """
        if self._structured_cache is _UNSET:
            self._structured_cache = self._compute_structured_output()
        return self._structured_cache

    def _bind_structured_output(
        self, response_format: Any = None, *, requested: bool = True
    ) -> "GenerateResponse":
        """Attach the requested output format so ``structured_output`` can be derived."""
        self._response_format = response_format
        self._structured_requested = requested or response_format is not None
        self._structured_cache = _UNSET
        return self

    def _compute_structured_output(self) -> Optional[Any]:
        raw: Any = None
        if self._rust_response is not None:
            raw = getattr(self._rust_response, "object", None)
        if not self._structured_requested:
            # Legacy behavior: surface whatever the provider parsed, untouched.
            return raw
        if isinstance(raw, str):
            raw = parse_structured_text(raw)
        if raw is None:
            raw = parse_structured_text(self.text)
        return coerce_structured_output(raw, self._response_format)

    @property
    def parsed(self) -> Optional[Any]:
        """Alias for structured_output (OpenAI SDK compatibility)."""
        return self.structured_output

    @property
    def object(self) -> Optional[Any]:
        """Alias for structured_output."""
        return self.structured_output


@dataclass
class Prompt:
    """Managed AGNT5 prompt version or environment-bound prompt."""

    id: str
    project_id: Optional[str] = None
    version: Optional[str] = None
    environment_id: Optional[str] = None
    environment_ref: Optional[str] = None
    platform_url: Optional[str] = None
    api_key: Optional[str] = None
    variables: Dict[str, Any] = field(default_factory=dict)
    model: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None


PromptRef = Prompt


@dataclass
class GenerateRequest:
    """Request for LLM generation."""

    model: str
    prompt_ref: Optional[Prompt] = None
    messages: List[Message] = field(default_factory=list)
    system_prompt: Optional[str] = None
    tools: List[ToolDefinition] = field(default_factory=list)
    tool_choice: Optional[ToolChoice] = None
    config: GenerationConfig = field(default_factory=GenerationConfig)
    response_schema: Optional[str] = None
    # Original `response_format` (Pydantic model, dataclass, or schema dict)
    # used to coerce `GenerateResponse.structured_output`. Not sent to providers.
    _response_format: Optional[Any] = field(default=None, repr=False, compare=False)
