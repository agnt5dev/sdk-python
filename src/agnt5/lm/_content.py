"""Message content in the forms the SDK needs besides the provider request.

The native layer gets parts as dicts with raw bytes (``content_to_wire``).
Durable digests and memo keys hash a canonical form that holds a file's
digest and size, never its bytes (``canonical_content``), and traces show a
file's media type, size and filename (``display_content``). A string is the
same string in all three, so text-only calls keep their keys.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
from typing import Any, Dict, List, Optional, Tuple, Union

from .types import FilePart, TextPart

__all__ = ["canonical_content", "content_to_wire", "display_content", "normalize_media_type"]

# The aliases sdk-core maps to the registered names providers accept.
_MEDIA_TYPE_ALIASES = {
    "image/jpg": "image/jpeg",
    "image/pjpeg": "image/jpeg",
    "audio/mp3": "audio/mpeg",
    "audio/mpeg3": "audio/mpeg",
    "audio/x-mp3": "audio/mpeg",
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/vnd.wave": "audio/wav",
}


def normalize_media_type(media_type: Any) -> str:
    """Lower case, no parameters, and aliases mapped, as sdk-core does."""
    if not isinstance(media_type, str):
        return ""
    bare = media_type.split(";", 1)[0].strip().lower()
    return _MEDIA_TYPE_ALIASES.get(bare, bare)


def _as_bytes(data: Any) -> Any:
    if isinstance(data, (bytearray, memoryview)):
        return bytes(data)
    return data


def _part_to_wire(part: Any) -> Any:
    if isinstance(part, TextPart):
        return {"type": "text", "text": part.text}
    if isinstance(part, FilePart):
        wire: Dict[str, Any] = {
            "type": "file",
            "data": _as_bytes(part.data),
            "mediaType": part.media_type,
        }
        if part.filename is not None:
            wire["filename"] = part.filename
        return wire
    if isinstance(part, dict) and isinstance(part.get("data"), (bytearray, memoryview)):
        return {**part, "data": bytes(part["data"])}
    # Anything else goes on unchanged for the native layer to refuse with
    # InvalidDataContentError, so that rule lives in one place.
    return part


def content_to_wire(content: Any) -> Any:
    """Content as the dicts the native layer reads. Bytes stay bytes, so a
    file reaches the core without a base64 round trip."""
    if isinstance(content, (list, tuple)):
        return [_part_to_wire(part) for part in content]
    return content


def _decode_base64(text: str) -> Optional[bytes]:
    """Bytes of standard or URL-safe base64, or None. Strict, as sdk-core is:
    Python's lenient decoder drops characters outside its alphabet and
    ignores stray bits, so two different strings could decode to the same
    bytes and share a digest."""
    compact = "".join(text.split())
    if "-" in compact or "_" in compact:
        if "+" in compact or "/" in compact:
            return None
        compact = compact.translate(str.maketrans("-_", "+/"))
    try:
        decoded = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError):
        return None
    # Re-encoding gives back only the canonical form, which rules out
    # missing padding and non-zero bits under it.
    if base64.b64encode(decoded).decode("ascii") != compact:
        return None
    return decoded


def _read_string_data(data: str) -> Tuple[Union[bytes, str, None], Optional[str], bool]:
    """(bytes or URL, the data URL's media type, whether it is a URL), read
    as sdk-core's ``FilePart::from_string`` reads it."""
    trimmed = data.strip()
    lower = trimmed[:8].lower()
    if lower.startswith(("http://", "https://")):
        return trimmed, None, True
    if lower.startswith("data:"):
        header, _, payload = trimmed[5:].partition(",")
        media_type = header[: -len(";base64")] if header.endswith(";base64") else None
        return _decode_base64(payload), media_type or None, False
    return _decode_base64(trimmed), None, False


def _file_fields(part: Dict[str, Any]) -> Tuple[str, Any, bool]:
    """(normalized media type, bytes or URL or None, is URL) of a wire part.
    The data is None when the call will refuse it: it doesn't decode, or a
    data URL names a media type other than the part's."""
    data = part.get("data")
    media_type = part.get("mediaType") or ""
    if isinstance(data, str):
        read, from_data_url, is_url = _read_string_data(data)
        if from_data_url:
            if not media_type:
                media_type = from_data_url
            elif normalize_media_type(from_data_url) != normalize_media_type(media_type):
                read = None
        return normalize_media_type(media_type), read, is_url
    return normalize_media_type(media_type), data if isinstance(data, bytes) else None, False


def canonical_content(content: Any) -> Any:
    """The form durable digests and memo keys hash.

    A string is returned as it is, so text-only calls hash exactly as before.
    A text part is ``{"type": "text", "text"}``. A file part is
    ``{"type": "file", "mediaType", "sha256", "size"}``, or
    ``{"type": "file", "mediaType", "url"}`` for URL data, with
    ``"filename"`` only when set. Bytes, base64 and a data URL of the same
    file give the same form, and the bytes themselves are never in it.
    """
    wire = content_to_wire(content)
    if not isinstance(wire, list):
        return wire
    out: List[Any] = []
    for part in wire:
        if not isinstance(part, dict):
            # The call refuses this; the key only has to be stable.
            out.append({"type": "invalid", "kind": type(part).__name__})
            continue
        if part.get("type") == "text":
            out.append({"type": "text", "text": part.get("text")})
            continue
        if part.get("type") != "file":
            out.append({"type": "invalid", "kind": str(part.get("type"))})
            continue
        media_type, data, is_url = _file_fields(part)
        if data is None:
            # The call refuses this part, and a memoized call looks its key
            # up before the native layer refuses it, so the key must not
            # match any file the call accepts.
            out.append({"type": "invalid", "kind": "file"})
            continue
        canonical: Dict[str, Any] = {"type": "file", "mediaType": media_type}
        if is_url:
            canonical["url"] = data
        else:
            raw = data
            canonical["sha256"] = hashlib.sha256(raw).hexdigest()
            canonical["size"] = len(raw)
        if part.get("filename") is not None:
            canonical["filename"] = part["filename"]
        out.append(canonical)
    return out


def display_content(content: Any) -> Any:
    """Content as traces and lm.started show it: text as text, and a file as
    its media type, size and filename, never its bytes, as sdk-core's traces
    do."""
    wire = content_to_wire(content)
    if not isinstance(wire, list):
        return wire
    out: List[Any] = []
    for part in wire:
        if isinstance(part, dict) and part.get("type") == "file":
            media_type, data, is_url = _file_fields(part)
            shown: Dict[str, Any] = {"type": "file", "mediaType": media_type}
            if is_url:
                shown["url"] = data
            elif isinstance(data, bytes):
                shown["size"] = len(data)
            if part.get("filename") is not None:
                shown["filename"] = part["filename"]
            out.append(shown)
        elif isinstance(part, dict):
            out.append(part)
        else:
            out.append(repr(part))
    return out
