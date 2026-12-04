"""The tool policy's begin outcomes and wait commit, across the native binding.

The runtime decides a keyed agent's confirmation tool before it runs: it holds
the call for a person's approval, or refuses it with a result the call returns.
These tests check that both outcomes, and the call that commits the wait, keep
their fields from the native client to the Python types.
"""

import pytest

from agnt5 import _core
from agnt5.activation import (
    ActivationClient,
    ActivationDecisionKind,
    ActivationKind,
    ActivationRecoveryPolicy,
    ApprovalWaitReceipt,
    BeginActivationRequest,
    NativeActivationTransport,
    activation_id,
)
from agnt5.exceptions import ActivationError


def tool_request() -> BeginActivationRequest:
    return BeginActivationRequest(
        project_id="project-1",
        run_id="run-1",
        parent_activation_id="",
        kind=ActivationKind.TOOL,
        stable_key="tool:request_review:call-1",
        input_digest=b"\x07" * 32,
        definition_digest=b"\x02" * 32,
        recovery_policy=ActivationRecoveryPolicy.UNKNOWN_OUTCOME,
        worker_session_id="session-1",
        run_authority=b"run-authority",
        lease_authority=b"lease-authority",
        display_name="request_review",
    )


def expected_activation_id(request: BeginActivationRequest) -> str:
    return activation_id(
        request.project_id,
        request.run_id,
        request.parent_activation_id,
        request.kind,
        request.stable_key,
    )


class NativeDecision:
    """The fields the compiled binding's decision object exposes."""

    def __init__(self, kind, activation, **fields):
        self.kind = kind
        self.activation_id = activation
        self.attempt = 0
        self.accepted_journal_offset = 0
        self.fence_token = []
        self.replay_output = None
        self.message = ""
        self.request_id = fields.get("request_id", "")
        self.policy_result = fields.get("policy_result")
        self.policy_reason = fields.get("policy_reason", "")


class NativeWaitReceipt:
    def __init__(self, wait_id, offset, replayed):
        self.wait_id = wait_id
        self.accepted_journal_offset = offset
        self.replayed = replayed


class NativeClient:
    def __init__(self, decision=None, receipt=None):
        self.decision = decision
        self.receipt = receipt
        self.commit_args = None

    async def begin_activation(self, *_args):
        return self.decision

    async def commit_approval_wait(self, *args):
        self.commit_args = args
        return self.receipt


def test_the_compiled_binding_exposes_the_outcomes_and_the_commit():
    assert hasattr(_core, "PyApprovalWaitReceipt")
    client = _core.PyActivationClient("http://127.0.0.1:1")
    assert callable(client.commit_approval_wait)
    for field in ("request_id", "policy_result", "policy_reason"):
        assert hasattr(_core.PyActivationDecision, field)


@pytest.mark.asyncio
async def test_approval_required_reaches_python_with_its_request_id():
    request = tool_request()
    native = NativeClient(
        NativeDecision(
            "APPROVAL_REQUIRED", expected_activation_id(request), request_id="request-1"
        )
    )
    decision = await ActivationClient(NativeActivationTransport(native)).begin(request)
    assert decision.kind is ActivationDecisionKind.APPROVAL_REQUIRED
    assert decision.request_id == "request-1"
    assert decision.fence_token == b""


@pytest.mark.asyncio
async def test_denied_reaches_python_with_the_result_the_call_returns():
    request = tool_request()
    native = NativeClient(
        NativeDecision(
            "DENIED",
            expected_activation_id(request),
            policy_result=list(b'{"error":"rejected"}'),
            policy_reason="rejected",
        )
    )
    decision = await ActivationClient(NativeActivationTransport(native)).begin(request)
    assert decision.kind is ActivationDecisionKind.DENIED
    assert decision.policy_result == b'{"error":"rejected"}'
    assert decision.policy_reason == "rejected"


@pytest.mark.asyncio
async def test_an_outcome_missing_its_receipt_is_refused():
    request = tool_request()
    for native_decision in (
        NativeDecision("APPROVAL_REQUIRED", expected_activation_id(request)),
        NativeDecision("DENIED", expected_activation_id(request)),
    ):
        client = ActivationClient(NativeActivationTransport(NativeClient(native_decision)))
        with pytest.raises(ActivationError):
            await client.begin(request)


@pytest.mark.asyncio
async def test_a_wait_commit_round_trips_through_the_binding():
    native = NativeClient(receipt=NativeWaitReceipt("wait-1", 41, True))
    client = ActivationClient(NativeActivationTransport(native))

    receipt = await client.commit_approval_wait(
        project_id="project-1",
        run_id="run-1",
        worker_session_id="session-1",
        run_authority=b"run-authority",
        lease_authority=b"lease-authority",
        request_ids=("request-1", "request-2"),
    )

    assert receipt == ApprovalWaitReceipt(wait_id="wait-1", accepted_journal_offset=41, replayed=True)
    assert native.commit_args == (
        "project-1",
        "run-1",
        "session-1",
        list(b"run-authority"),
        list(b"lease-authority"),
        ["request-1", "request-2"],
    )


@pytest.mark.asyncio
async def test_a_wait_commit_needs_a_request_and_a_wait_id():
    client = ActivationClient(
        NativeActivationTransport(NativeClient(receipt=NativeWaitReceipt("", 0, False)))
    )
    authority = dict(
        project_id="project-1",
        run_id="run-1",
        worker_session_id="session-1",
        run_authority=b"run-authority",
        lease_authority=b"lease-authority",
    )
    with pytest.raises(ValueError):
        await client.commit_approval_wait(**authority, request_ids=())
    with pytest.raises(ActivationError):
        await client.commit_approval_wait(**authority, request_ids=("request-1",))
