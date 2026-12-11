"""Every approval request expires.

An agent says how long its requests are good for with ``approval_expiry``,
registered for the runtime to fix each request's expiry. A call from your own
code whose request, or whose approval, expired raises ``ApprovalExpiredError``.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

import agnt5
from agnt5 import Agent
from agnt5.activation import (
    ActivationDecision,
    ActivationDecisionKind,
    ActivationKind,
    ActivationRecoveryPolicy,
    BeginActivationRequest,
    policy_denial,
)
from agnt5.agent import AgentRegistry
from agnt5.exceptions import (
    ApprovalExpiredError,
    ApprovalRejectedError,
    ConfigurationError,
    ToolPolicyError,
)
from agnt5.serverless import serve
from agnt5.worker._core import Worker


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch):
    monkeypatch.delenv("AGNT5_WORKER_MODE", raising=False)
    AgentRegistry.clear()
    yield
    AgentRegistry.clear()


def agent(name: str, **kwargs) -> Agent:
    return Agent(name=name, model="openai/gpt-test", instructions="Help", **kwargs)


# The setting


def test_requests_expire_after_72_hours_by_default():
    assert agent("support", per="user").approval_expiry == timedelta(hours=72)


def test_an_agent_sets_its_own_expiry():
    assert agent("support", approval_expiry=timedelta(minutes=5)).approval_expiry == timedelta(
        minutes=5
    )


def test_one_minute_is_the_shortest_expiry():
    assert agent("support", approval_expiry=timedelta(minutes=1)).approval_expiry == timedelta(
        minutes=1
    )


@pytest.mark.parametrize(
    "expiry",
    [
        timedelta(seconds=59),
        timedelta(seconds=59, microseconds=999999),
        timedelta(0),
        timedelta(minutes=-5),
    ],
)
def test_an_expiry_under_a_minute_is_a_configuration_error(expiry):
    with pytest.raises(ConfigurationError, match="approval_expiry"):
        agent("support", approval_expiry=expiry)


@pytest.mark.parametrize("expiry", [60, 3600.0, "72h", None])
def test_an_expiry_that_isnt_a_timedelta_is_a_type_error(expiry):
    with pytest.raises(TypeError, match="timedelta"):
        agent("support", approval_expiry=expiry)


# The registration


def registered_config(*agents: Agent) -> dict[str, dict[str, str]]:
    worker = Worker(service_name="assistants", agents=list(agents))
    return {
        component.name: dict(component.config)
        for component in worker._discover_components()
        if component.component_type == "agent"
    }


def test_the_worker_registers_the_default_expiry_in_seconds():
    config = registered_config(agent("support", per="user"))["support"]
    assert config["approval_expiry_s"] == "259200"


def test_the_worker_registers_an_agents_own_expiry_in_whole_seconds():
    config = registered_config(
        agent("support", per="user", approval_expiry=timedelta(minutes=2, microseconds=500))
    )["support"]
    assert config["approval_expiry_s"] == "120"


def test_the_expiry_joins_the_existing_config():
    config = registered_config(agent("support"))["support"]
    assert config == {
        "model": "openai/gpt-test",
        "max_iterations": "10",
        "approval_expiry_s": "259200",
    }


def test_the_serverless_manifest_registers_the_expiry():
    support = agent("support", per="user", approval_expiry=timedelta(hours=24))
    app = serve(allow_unsigned=True, functions=[], workflows=[], tools=[], agents=[support])
    [component] = app.manifest()["components"]
    assert component["config"] == {"approval_expiry_s": "86400"}


# The error from your own code


def denial(result: bytes, reason: str = "expired") -> ToolPolicyError:
    request = BeginActivationRequest(
        project_id="project-1",
        run_id="run-1",
        parent_activation_id="parent-1",
        kind=ActivationKind.TOOL,
        stable_key="call-1",
        input_digest=b"",
        definition_digest=b"",
        recovery_policy=ActivationRecoveryPolicy.IDEMPOTENT_RETRY,
        worker_session_id="worker-1",
        run_authority=b"",
        lease_authority=b"",
        display_name="comment",
    )
    decision = ActivationDecision(
        kind=ActivationDecisionKind.DENIED,
        activation_id="step-1",
        attempt=0,
        accepted_journal_offset=0,
        policy_result=result,
        policy_reason=reason,
    )
    return policy_denial(request, decision)


@pytest.mark.parametrize("reason", ["expired", "approval_expired", ""])
def test_an_expired_request_raises_approval_expired_error(reason):
    error = denial(b'{"error":"expired"}', reason)
    assert type(error) is ApprovalExpiredError
    assert isinstance(error, ToolPolicyError)
    assert error.code == "expired"
    assert error.retryable is False
    assert error.tool == "comment"
    assert error.step_id == "step-1"
    assert error.result == {"error": "expired"}
    assert "expired" in str(error)


@pytest.mark.parametrize("reason", ["expired", "approval_expired", ""])
def test_an_approval_that_expired_before_its_call_ran_raises_approval_expired_error(reason):
    error = denial(b'{"error":"expired","reason":"approval_expired"}', reason)
    assert type(error) is ApprovalExpiredError
    assert error.code == "expired"
    assert error.result == {"error": "expired", "reason": "approval_expired"}
    assert "approved" in str(error)


def test_a_rejection_still_raises_approval_rejected_error():
    assert type(denial(b'{"error":"rejected"}', "rejected")) is ApprovalRejectedError


def test_a_denial_is_still_a_plain_tool_policy_error():
    error = denial(b'{"error":"denied","rule":"r1"}', "denied")
    assert type(error) is ToolPolicyError
    assert error.code == "denied"


def test_approval_expired_error_is_exported_from_agnt5():
    assert agnt5.ApprovalExpiredError is ApprovalExpiredError
    assert "ApprovalExpiredError" in agnt5.__all__
