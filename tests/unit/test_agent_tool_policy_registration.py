"""An agent's registered definition says which of its tools need confirmation.

The runtime decides a keyed agent's confirmation tool before it runs, reading
the tool's care from the registration rather than from each call, so the
registered definition must carry it for every tool.
"""

import json

import pytest

from agnt5 import Agent, Context, tool
from agnt5.agent import AgentRegistry
from agnt5.tool import ToolRegistry
from agnt5.worker._core import Worker


@pytest.fixture(autouse=True)
def isolated_registries(monkeypatch):
    monkeypatch.delenv("AGNT5_WORKER_MODE", raising=False)
    AgentRegistry.clear()
    ToolRegistry.clear()
    yield
    AgentRegistry.clear()
    ToolRegistry.clear()


def test_each_tool_in_an_agents_definition_says_whether_it_needs_confirmation():
    @tool(confirmation=True)
    async def request_review(ctx: Context, pr: int) -> str:
        """Ask for a review."""
        return "requested"

    @tool
    async def read_pr(ctx: Context, pr: int) -> str:
        """Read a pull request."""
        return "read"

    agent = Agent(
        name="pr-followup",
        model="openai/gpt-4o-mini",
        instructions="Follow up.",
        tools=[request_review, read_pr],
    )
    worker = Worker(service_name="py-worker", agents=[agent])

    [registered] = [
        component
        for component in worker._discover_components()
        if component.component_type == "agent"
    ]
    tools = {entry["name"]: entry for entry in json.loads(registered.definition)["tools"]}
    assert tools["request_review"]["requires_confirmation"] is True
    assert tools["read_pr"]["requires_confirmation"] is False
