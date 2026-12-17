"""trace_scorer checks the events it is given, however they are written."""

from types import SimpleNamespace

import pytest

from agnt5.eval import ScorerInput, TraceAssertion, TraceEvent, trace_scorer

EVENTS = [
    TraceEvent("lm.started", "1", "a", timestamp_ns=0),
    TraceEvent(
        "lm.completed",
        "2",
        "a",
        timestamp_ns=1_000_000_000,
        data={"usage": {"tokens_in": 400, "tokens_out": 100}},
    ),
]
BROKEN_LIMITS = [
    TraceAssertion.max_tokens(100),
    TraceAssertion.max_lm_calls(0),
    TraceAssertion.duration_under(1),
]
KEPT_LIMITS = [
    TraceAssertion.max_tokens(1000),
    TraceAssertion.max_lm_calls(1),
    TraceAssertion.duration_under(5000),
]


@pytest.mark.parametrize(
    "trace", [EVENTS, [e.to_dict() for e in EVENTS]], ids=["TraceEvent", "dict"]
)
def test_limits_are_checked_against_the_events(trace):
    broken = trace_scorer(ScorerInput(output="done", trace=trace), BROKEN_LIMITS)
    assert (broken.passed, broken.score) == (False, 0.0)
    assert "Token usage: 500" in broken.explanation
    assert trace_scorer(ScorerInput(output="done", trace=trace), KEPT_LIMITS).passed


@pytest.mark.parametrize(
    "event", ["lm.completed", SimpleNamespace(event_type="lm.completed"), None]
)
def test_an_event_it_cannot_read_is_an_error(event):
    with pytest.raises(TypeError, match="trace events must be TraceEvent objects or dicts"):
        ScorerInput(output="done", trace=[*EVENTS, event])


def test_a_missing_trace_fails():
    result = trace_scorer(ScorerInput(output="done"), KEPT_LIMITS)
    assert not result.passed
    assert "No trace provided" in result.explanation
