"""`run.started` committed before user code, checked against a real runtime.

The native worker does this, so these tests need an sdk-core that has it. They
start by themselves when the pin in Cargo.toml moves past 0.7.3.
"""

from __future__ import annotations

import tomllib
import uuid
from pathlib import Path

import httpx
import pytest

MANIFEST = tomllib.loads((Path(__file__).parents[2] / "Cargo.toml").read_text())

pytestmark = [
    pytest.mark.runtime,
    pytest.mark.skipif(
        MANIFEST["dependencies"]["agnt5-sdk-core"] == "0.7.3",
        reason="sdk-core 0.7.3 doesn't commit run.started on receipt",
    ),
]


@pytest.fixture(autouse=True)
def committed_starts(monkeypatch):
    monkeypatch.setenv("AGNT5_RUN_STARTED_ON_RECEIPT", "enabled")


def test_a_run_has_one_start_ahead_of_its_workflow(agnt5_runtime, workers):
    workers.start()
    client = agnt5_runtime.client()
    submitted = client.submit("refund_order", {"order_id": "1"}, component_type="workflow")

    result = client.wait_for_result(submitted.run_id, timeout=60)

    assert result.is_success, result.error
    events = agnt5_runtime.event_types(submitted.run_id)
    assert events.count("run.started") == 1, events
    assert events.index("run.started") < events.index("workflow.started"), events


def test_a_resumed_run_commits_a_start_for_its_new_attempt(agnt5_runtime, workers):
    worker = workers.start()
    client = agnt5_runtime.client()
    run_key = uuid.uuid4().hex[:8]
    submitted = client.submit("ask_for_approval", {"run_key": run_key}, component_type="workflow")
    agnt5_runtime.wait_until(
        lambda: agnt5_runtime.status(submitted.run_id) == "paused",
        timeout=30,
        what="the run to pause",
        on_timeout=worker.log_tail,
    )
    assert agnt5_runtime.event_types(submitted.run_id).count("run.started") == 1

    resumed = httpx.post(
        f"{agnt5_runtime.http_url}/v1/runs/{submitted.run_id}/resume",
        json={"user_response": "approved"},
        timeout=10,
    )
    assert resumed.status_code == 200, resumed.text
    result = client.wait_for_result(submitted.run_id, timeout=60)

    assert result.is_success, f"{result.error}\n{worker.log_tail()}"
    events = agnt5_runtime.event_types(submitted.run_id)
    # One for each lease the run was given: the first attempt and the resume.
    assert events.count("run.started") == 2, events
    assert workers.effects().count(f"after_pause:{run_key}") == 1
