"""OpenTelemetry integration for Python logging."""

import contextvars
import json
import logging
import warnings
import weakref
from contextlib import contextmanager
from typing import Any, Dict, Iterator, MutableMapping, Optional, Union

# Module-level default log level (set via set_log_level())
_default_log_level: Optional[int] = None
_module_loggers: weakref.WeakKeyDictionary[logging.Logger, Optional[int]] = weakref.WeakKeyDictionary()
_telemetry_initialized = False
_EXECUTION_LOGGER_NAME = "agnt5.execution"

_DEFAULT_SPAN_ATTRIBUTE_VALUE_MAX_CHARS = 8192

# Standard logging kwargs that should NOT be treated as custom attributes
_STANDARD_LOGGING_KWARGS = frozenset({
    'exc_info', 'stack_info', 'stacklevel', 'extra'
})

# Run-scoped correlation id.
#
# ctx.logger records carry run_id on the record itself (ContextLogger.extra),
# but every other application log line -- the dispatcher, the executors, any
# third-party library reaching the root handler -- carried nothing, so the
# control plane could not attribute them to a run (AGNT5-1070). The worker
# binds this once per invocation and every record emitted inside that scope
# inherits it, without each log site having to know the run id.
# Set while the handler sends a record as an event. Sending can log (the
# emitter warns when it has no worker), and that record must not be sent as
# an event again, or each one logs the next until the stack runs out.
_emitting_log_event: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "agnt5_emitting_log_event", default=False
)

_current_run_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "agnt5_current_run_id", default=None
)


def get_current_run_id() -> Optional[str]:
    """Return the run id bound to the current context, if any."""
    return _current_run_id.get()


@contextmanager
def run_scope(run_id: Optional[str]) -> Iterator[None]:
    """Bind ``run_id`` to the current context for the duration of the block.

    A falsy run id is a no-op so callers need not special-case it. The binding
    is task-local: concurrent runs in the same worker keep their own value.
    """
    if not run_id:
        yield
        return
    token = _current_run_id.set(run_id)
    try:
        yield
    finally:
        _current_run_id.reset(token)


class ContextLogger(logging.LoggerAdapter):
    """Logger adapter that allows keyword arguments as log attributes.

    Usage: ctx.logger.info("message", attr1="value1", attr2="value2")
    """

    def __init__(self, logger: logging.Logger, extra: Optional[Dict[str, Any]] = None):
        super().__init__(logger, extra or {})

    def process(
        self, msg: str, kwargs: MutableMapping[str, Any]
    ) -> tuple[str, MutableMapping[str, Any]]:
        """Extract custom attributes from kwargs into extra['agnt5_attrs']."""
        custom_attrs = {}
        standard_kwargs = {}

        for key, value in kwargs.items():
            if key in _STANDARD_LOGGING_KWARGS:
                standard_kwargs[key] = value
            else:
                # Convert non-string values to their string representation
                if isinstance(value, (dict, list)):
                    custom_attrs[key] = json.dumps(value)
                elif not isinstance(value, str):
                    custom_attrs[key] = str(value)
                else:
                    custom_attrs[key] = value

        # Merge with any existing extra dict
        extra = standard_kwargs.get('extra', {})
        if isinstance(extra, dict):
            extra = dict(extra)  # Make a copy
        else:
            extra = {}

        # Add custom attributes and any default extra from adapter
        if custom_attrs:
            extra['agnt5_attrs'] = custom_attrs
        if self.extra:
            extra.update(self.extra)

        standard_kwargs['extra'] = extra
        return msg, standard_kwargs


class OpenTelemetryHandler(logging.Handler):
    """Forwards Python logs to Rust OpenTelemetry system and emits log events for SSE streaming."""

    def __init__(self, level: int = logging.NOTSET, context: Any = None):
        super().__init__(level)
        # Keep only a weak reference. Execution contexts are short-lived and
        # handlers can live on registered loggers for the process lifetime.
        self._ctx_ref = None
        if context is not None:
            try:
                self._ctx_ref = weakref.ref(context)
            except TypeError:
                self._ctx_ref = None
        try:
            from ._core import log_from_python
            self._log_from_python = log_from_python
        except ImportError as e:
            import warnings
            warnings.warn(f"Rust telemetry bridge unavailable: {e}", RuntimeWarning)
            self._log_from_python = None

    def emit(self, record: logging.LogRecord) -> None:
        """Forward log record to Rust and emit log event for SSE streaming."""
        if self._log_from_python is None:
            return

        # Filter gRPC internal logs
        if record.name.startswith(('grpc.', 'h2.', '_grpc_', 'h2-')):
            return

        try:
            message = self.format(record)

            # Include exception traceback if present
            if record.exc_info:
                if self.formatter:
                    exc_text = self.formatter.formatException(record.exc_info)
                else:
                    import traceback
                    exc_text = ''.join(traceback.format_exception(*record.exc_info))
                message = f"{message}\n{exc_text}"

            # Extract correlation IDs. ctx.logger puts these on the record
            # itself; everything else falls back to the run scope the worker
            # bound for the current invocation (AGNT5-1070).
            trace_id = getattr(record, 'trace_id', None)
            span_id = getattr(record, 'span_id', None)
            run_id = getattr(record, 'run_id', None) or _current_run_id.get()
            attributes = getattr(record, 'agnt5_attrs', None)

            # Forward to OTLP for observability storage
            self._log_from_python(
                level=record.levelname,
                message=message,
                target=record.name,
                module_path=record.module,
                filename=record.pathname,
                line=record.lineno,
                trace_id=trace_id,
                span_id=span_id,
                run_id=run_id,
                attributes=attributes,
            )

            # Also emit as event for SSE streaming (if we have an active context),
            # unless this record was logged while sending another one.
            if _emitting_log_event.get():
                return
            emitting = _emitting_log_event.set(True)
            try:
                import time

                from .events import EventEnvelope

                # Prefer context bound to the log record. This preserves SSE
                # emission for ctx.logger calls from executor threads without
                # making the handler retain the per-run context.
                ctx = self._ctx_ref() if self._ctx_ref is not None else None
                if ctx is None:
                    record_ctx_ref = getattr(record, '_agnt5_context_ref', None)
                    if isinstance(record_ctx_ref, weakref.ReferenceType):
                        ctx = record_ctx_ref()
                    else:
                        ctx = record_ctx_ref
                if ctx is None:
                    from .context import get_current_context
                    ctx = get_current_context()

                if ctx is not None and hasattr(ctx, 'emit'):
                    log_event_data = {
                        "event_type": f"log.{record.levelname.lower()}",
                        "name": record.name,
                        "correlation_id": ctx._correlation_id if hasattr(ctx, '_correlation_id') else "",
                        "parent_correlation_id": ctx._parent_correlation_id if hasattr(ctx, '_parent_correlation_id') else "",
                        "timestamp_ns": time.time_ns(),
                        "level": record.levelname,
                        "message": message,
                        "target": record.name,
                        "module_path": record.module,
                        "filename": record.pathname,
                        "line": record.lineno,
                        "metadata": {},
                    }

                    if attributes:
                        log_event_data["attributes"] = attributes

                    emitter = ctx._get_emitter() if hasattr(ctx, '_get_emitter') else None
                    if emitter:
                        envelope = EventEnvelope(
                            event_type=log_event_data["event_type"],
                            data=log_event_data,
                            source_timestamp_ns=log_event_data["timestamp_ns"],
                            content_index=0,
                            metadata=log_event_data.get("metadata"),
                        )
                        emitter._queue_event(
                            envelope,
                            log_event_data["correlation_id"],
                            log_event_data["parent_correlation_id"],
                        )
            except Exception:
                pass
            finally:
                _emitting_log_event.reset(emitting)

        except Exception:
            self.handleError(record)


def init_sdk_telemetry(service_name: str, service_version: str) -> bool:
    """Initialize Rust OTEL telemetry early for Python worker startup logs."""
    global _telemetry_initialized

    if _telemetry_initialized:
        return True

    try:
        from ._core import init_telemetry
    except ImportError as e:
        warnings.warn(f"Rust telemetry init unavailable: {e}", RuntimeWarning)
        return False

    try:
        init_telemetry(service_name, service_version)
        _telemetry_initialized = True
        return True
    except Exception as e:
        warnings.warn(f"Failed to initialize SDK telemetry: {e}", RuntimeWarning)
        return False


def ensure_root_otel_handler() -> bool:
    """Attach a non-invasive OTEL handler to the root logger once.

    This preserves user console/file handlers configured via logging.basicConfig()
    while also forwarding records to the Rust OTEL bridge.
    """
    root_logger = logging.getLogger()

    for handler in root_logger.handlers:
        if isinstance(handler, OpenTelemetryHandler):
            return True

    otel_handler = OpenTelemetryHandler()
    otel_handler.setLevel(logging.DEBUG)
    otel_handler.setFormatter(logging.Formatter('%(message)s'))
    root_logger.addHandler(otel_handler)

    # Leave the logger's level untouched so we don't widen the user's local output.
    return True


def _is_debug_enabled() -> bool:
    """Check if AGNT5_DEBUG is enabled."""
    import os
    debug_val = os.environ.get("AGNT5_DEBUG", "").lower()
    return debug_val in ("1", "true", "yes")


def set_log_level(level: Union[int, str]) -> None:
    """Set the default log level for context loggers.

    Call this in your app.py to control what log levels appear in console output.

    Args:
        level: Log level as int (e.g., logging.DEBUG) or string (e.g., "DEBUG", "INFO")

    Example:
        import agnt5
        import logging

        agnt5.set_log_level(logging.DEBUG)  # Show all logs
        agnt5.set_log_level("INFO")         # Show INFO and above
    """
    global _default_log_level

    if isinstance(level, str):
        level_map = {
            "DEBUG": logging.DEBUG,
            "INFO": logging.INFO,
            "WARNING": logging.WARNING,
            "WARN": logging.WARNING,
            "ERROR": logging.ERROR,
            "CRITICAL": logging.CRITICAL,
        }
        level_upper = level.upper()
        if level_upper not in level_map:
            raise ValueError(f"Invalid log level: {level}. Use DEBUG, INFO, WARNING, ERROR, or CRITICAL.")
        _default_log_level = level_map[level_upper]
    else:
        _default_log_level = level
    # SDK modules are commonly imported before the application configures logging.
    for logger, override in list(_module_loggers.items()):
        effective_level = _effective_context_log_level(override)
        logger.setLevel(effective_level)
        for handler in logger.handlers:
            if not isinstance(handler, OpenTelemetryHandler):
                handler.setLevel(effective_level)


def _span_attribute_value_max_chars() -> int:
    """Resolve max chars retained for large string span attributes."""
    import os

    raw = os.environ.get("AGNT5_SPAN_ATTRIBUTE_VALUE_MAX_CHARS")
    if raw is None:
        return _DEFAULT_SPAN_ATTRIBUTE_VALUE_MAX_CHARS
    try:
        return max(0, int(raw))
    except ValueError:
        return _DEFAULT_SPAN_ATTRIBUTE_VALUE_MAX_CHARS


def truncate_span_attribute_value(value: str) -> str:
    """Bound large span attribute values while preserving size visibility."""
    max_chars = _span_attribute_value_max_chars()
    if len(value) <= max_chars:
        return value
    return f"{value[:max_chars]}...[truncated, original_chars={len(value)}]"


def _effective_context_log_level(log_level: Optional[int] = None) -> int:
    """Resolve the console log level for AGNT5 context/module loggers."""
    if log_level is not None:
        return log_level
    if _default_log_level is not None:
        return _default_log_level
    if _is_debug_enabled():
        return logging.DEBUG
    return logging.INFO


def setup_context_logger(logger: logging.Logger, log_level: Optional[int] = None, context: Any = None) -> None:
    """Configure a Context logger with OpenTelemetry and console handlers.

    Args:
        context: Optional Context instance stored directly on the OTel handler,
                 so log events can be emitted for SSE streaming even from
                 run_in_executor threads where contextvars don't propagate.
    """
    logger.handlers.clear()

    effective_level = _effective_context_log_level(log_level)

    # OpenTelemetry handler (forwards to Rust + SSE streaming)
    otel_handler = OpenTelemetryHandler(context=context)
    otel_handler.setLevel(logging.DEBUG)  # Always forward to OTel
    otel_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(otel_handler)

    # Console handler - respects AGNT5_DEBUG
    console_handler = logging.StreamHandler()
    console_handler.setLevel(effective_level)
    console_handler.setFormatter(logging.Formatter('[%(levelname)s] %(message)s'))
    logger.addHandler(console_handler)

    logger.setLevel(logging.DEBUG)  # Let handlers filter
    logger.propagate = False


def get_execution_logger(log_level: Optional[int] = None) -> logging.Logger:
    """Return the shared logger used by per-run ContextLogger adapters.

    The logger name is stable so the logging registry does not grow with run
    IDs. Per-run fields are attached by ContextLogger.extra on each record.
    """
    logger = logging.getLogger(_EXECUTION_LOGGER_NAME)
    effective_level = _effective_context_log_level(log_level)

    otel_handler = None
    console_handler = None
    for handler in logger.handlers:
        if getattr(handler, "_agnt5_execution_otel", False):
            otel_handler = handler
        elif getattr(handler, "_agnt5_execution_console", False):
            console_handler = handler

    if otel_handler is None:
        otel_handler = OpenTelemetryHandler()
        otel_handler.setLevel(logging.DEBUG)
        otel_handler.setFormatter(logging.Formatter('%(message)s'))
        otel_handler._agnt5_execution_otel = True
        logger.addHandler(otel_handler)

    if console_handler is None:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter('[%(levelname)s] %(message)s'))
        console_handler._agnt5_execution_console = True
        logger.addHandler(console_handler)

    # This runs for every run. Logger.setLevel clears the level cache of every
    # logger in the process even when the level is unchanged, which cost a
    # busy worker about 8% of its CPU, so set each level only when it differs.
    if console_handler.level != effective_level:
        console_handler.setLevel(effective_level)
    if logger.level != logging.DEBUG:
        logger.setLevel(logging.DEBUG)
    logger.propagate = False
    return logger


def setup_module_logger(module_name: str, log_level: Optional[int] = None) -> logging.Logger:
    """Create and configure a logger for a module."""
    logger = logging.getLogger(module_name)
    effective_level = _effective_context_log_level(log_level)
    setup_context_logger(logger, effective_level)
    # Internal diagnostics must be filtered before the telemetry handler creates
    # and queues a record, rather than only hiding it from the console.
    logger.setLevel(effective_level)
    _module_loggers[logger] = log_level
    return logger


def get_logger(name: str) -> logging.Logger:
    """Get a logger with AGNT5-consistent formatting.

    Use this to get a logger that follows AGNT5 conventions:
    - Respects AGNT5_DEBUG environment variable
    - Uses consistent [LEVEL] format
    - Integrates with OpenTelemetry when running in a worker

    Args:
        name: Logger name (typically __name__ or your service name)

    Returns:
        Configured logger instance

    Example:
        from agnt5 import get_logger

        logger = get_logger(__name__)
        logger.info("Starting worker...")
    """
    logger = logging.getLogger(name)
    # Application DEBUG telemetry stays enabled even when the console hides it.
    # Source-level diagnostic filtering is reserved for internal module loggers.
    console_level = logging.DEBUG if _is_debug_enabled() else logging.INFO
    setup_context_logger(logger, console_level)
    return logger
