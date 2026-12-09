"""Triggers on agents: webhooks and events reaching an agent's instances."""

import pytest

from agnt5 import Agent, event, webhook
from agnt5.agent import AgentRegistry
from agnt5.worker._core import Worker


@pytest.fixture(autouse=True)
def isolated_registries(monkeypatch):
    monkeypatch.delenv("AGNT5_WORKER_MODE", raising=False)
    AgentRegistry.clear()
    yield
    AgentRegistry.clear()


def reviewer(**kwargs) -> Agent:
    return Agent(name="reviewer", model="openai/gpt-test", instructions="Review", **kwargs)


def test_webhook_and_event_carry_key_mapping_and_thread():
    trigger = webhook(
        "GitHub",
        event="pull_request.opened",
        key="sender.login",
        mapping="GitHub",
        thread="pull_request.id",
    )
    assert trigger.event_name == "github.pull_request.opened"
    assert (trigger.key_field, trigger.mapping_provider, trigger.thread_field) == (
        "sender.login",
        "github",
        "pull_request.id",
    )
    backend = event("signup.done", key="user_id")
    assert (backend.key_field, backend.mapping_provider, backend.thread_field) == (
        "user_id",
        "",
        "",
    )


def test_a_workflow_trigger_names_no_routing_fields():
    # Must not regress: a workflow's webhook() keeps its name and fields.
    trigger = webhook("sentry", event="issue.created")
    assert trigger.event_name == "sentry.issue.created"
    assert (trigger.key_field, trigger.mapping_provider, trigger.thread_field) == ("", "", "")


# EVT-20: the worker registers an agent's triggers with its component, as it
# does a workflow's, and they carry the routing fields.
def test_agent_registers_its_triggers(fake_native_core):
    agent = reviewer(
        per="user",
        triggers=[
            webhook(
                "github",
                event="pull_request.opened",
                key="sender.login",
                mapping="github",
                thread="pull_request.id",
            ),
            event("signup.done", key="user_id"),
        ],
    )
    worker = Worker(service_name="reviews", agents=[agent])

    [component] = [c for c in worker._discover_components() if c.component_type == "agent"]
    assert component.metadata == {"per": "user"}
    registered = [
        (t.trigger_type, t.event_name, t.key_field, t.mapping_provider, t.thread_field)
        for t in component.triggers
    ]
    assert registered == [
        ("event", "github.pull_request.opened", "sender.login", "github", "pull_request.id"),
        ("event", "signup.done", "user_id", "", ""),
    ]


def test_an_agent_without_triggers_registers_none(fake_native_core):
    worker = Worker(service_name="reviews", agents=[reviewer()])
    [component] = [c for c in worker._discover_components() if c.component_type == "agent"]
    assert component.triggers == []


def test_a_user_agents_webhook_trigger_needs_a_mapping():
    with pytest.raises(ValueError, match="has no mapping"):
        reviewer(
            per="user",
            triggers=[webhook("github", event="pull_request.opened", key="sender.login")],
        )


def test_a_user_agents_trigger_needs_a_key():
    with pytest.raises(ValueError, match="names no user"):
        reviewer(per="user", triggers=[event("signup.done")])


def test_a_key_needs_an_agent_per_user():
    with pytest.raises(ValueError, match="keeps no instance per user"):
        reviewer(triggers=[event("signup.done", key="user_id")])


# EVT-23: a resource agent's key comes straight from the payload, from a
# webhook or the backend, and names a thing, never a person.
def test_a_resource_agent_routes_by_a_payload_field(fake_native_core):
    agent = reviewer(
        per="resource",
        key_name="repo",
        triggers=[
            webhook("github", event="issues.opened", key="repository.full_name"),
            event("issue.opened", key="repository.full_name", thread="issue.number"),
        ],
    )
    worker = Worker(service_name="reviews", agents=[agent])
    [component] = [c for c in worker._discover_components() if c.component_type == "agent"]
    assert [(t.key_field, t.mapping_provider) for t in component.triggers] == [
        ("repository.full_name", ""),
        ("repository.full_name", ""),
    ]


def test_a_resource_agents_trigger_needs_a_key():
    with pytest.raises(ValueError, match="names no key"):
        reviewer(per="resource", key_name="repo", triggers=[event("issue.opened")])
    with pytest.raises(ValueError, match="names no key"):
        reviewer(
            per="resource", key_name="repo", triggers=[webhook("github", event="issues.opened")]
        )


def test_a_resource_trigger_cannot_name_a_mapping():
    with pytest.raises(ValueError, match="mapping"):
        reviewer(
            per="resource",
            key_name="repo",
            triggers=[
                webhook(
                    "github", event="issues.opened", key="repository.full_name", mapping="github"
                )
            ],
        )


def test_a_mapping_needs_a_key():
    with pytest.raises(ValueError, match="no key"):
        reviewer(per="user", triggers=[webhook("github", event="push", mapping="github")])


# A webhook's key is resolved through its own provider's mappings only: a
# mapping from another provider would let one sender name another's users.
def test_a_webhook_mapping_must_be_its_own_provider():
    with pytest.raises(ValueError, match="mapping"):
        webhook("standard", event="pull_request.opened", key="sender.login", mapping="github")
    assert webhook(
        "GitHub", event="push", key="sender.login", mapping="github"
    ).mapping_provider == ("github")


# The serverless manifest carries an agent trigger's routing fields, as the
# worker's registration does; a workflow trigger's payload is unchanged.
def test_the_serverless_manifest_carries_routing_fields():
    from agnt5.serverless import WorkerlessComponent, _manifest_component, _trigger_payload

    agent = reviewer(
        per="user",
        triggers=[
            webhook(
                "github",
                event="pull_request.opened",
                key="sender.login",
                mapping="github",
                thread="pull_request.id",
            )
        ],
    )
    manifest = _manifest_component(WorkerlessComponent("reviewer", "agent", agent))
    (trigger,) = manifest["triggers"]
    assert trigger["event_name"] == "github.pull_request.opened"
    assert (trigger["key_field"], trigger["mapping_provider"], trigger["thread_field"]) == (
        "sender.login",
        "github",
        "pull_request.id",
    )
    plain = _trigger_payload(webhook("sentry", event="issue.created"))
    assert not {"key_field", "mapping_provider", "thread_field"} & plain.keys()
