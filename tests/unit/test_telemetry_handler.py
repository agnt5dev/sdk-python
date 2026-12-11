"""The log handler that sends records to the runtime and as run events."""

import logging

from agnt5._telemetry import OpenTelemetryHandler


class _Context:
    _correlation_id = "run-correlation"
    _parent_correlation_id = ""

    def __init__(self, emitter):
        self._emitter = emitter

    def emit(self, event):  # pragma: no cover - the handler checks it exists
        pass

    def _get_emitter(self):
        return self._emitter


class _EmitterWithoutWorker:
    """Logs a warning for every event, as the emitter does with no worker."""

    def __init__(self, logger):
        self.logger = logger
        self.queued = 0

    def _queue_event(self, envelope, correlation_id, parent_correlation_id):
        self.queued += 1
        self.logger.warning("No worker set, dropping event")


def test_a_record_logged_while_sending_an_event_is_not_sent_again():
    logger = logging.getLogger("agnt5.tests.telemetry_handler")
    logger.propagate = False
    emitter = _EmitterWithoutWorker(logger)
    context = _Context(emitter)
    forwarded = []
    handler = OpenTelemetryHandler(context=context)
    handler._log_from_python = lambda **record: forwarded.append(record["message"])
    logger.addHandler(handler)
    try:
        logger.warning("tool failed")
    finally:
        logger.removeHandler(handler)

    # The emitter's own warning reaches the runtime's logs once, and is not
    # sent as an event, which would log it again without end.
    assert emitter.queued == 1
    assert forwarded == ["tool failed", "No worker set, dropping event"]
