"""``{{context}}`` in an ``llm_judge`` prompt template holds the run's trace."""

import json
from importlib import import_module
from types import SimpleNamespace

import pytest

from agnt5.eval.types import ScorerRequest

scorer_module = import_module("agnt5.scorer")
llm_judge_module = import_module("agnt5.eval.llm_judge")


def step(index, tool_name, **fields):
    """A step as the runtime sends it: every field, most of them empty."""
    empty = dict.fromkeys(
        ("role", "summary_safe", "error_code", "error_safe", "result_hash", "arguments_ref"), ""
    )
    return {
        **empty,
        "index": index,
        "kind": "tool",
        "tool_name": tool_name,
        "status": "completed",
        "duration_ms": 0,
        "tokens": None,
        "flags": [],
        **fields,
    }


def trace(*steps):
    return {
        "schema_version": "v1",
        "root_run_id": "run-1",
        "evidence_refs": ["ref"] * 50,
        "redaction_policy_snapshot": {"blocked_keys": ["arguments"]},
        "plan": {"steps": []},
        "execution_steps": list(steps),
        "features": {"tool_call_count": len(steps), "error_count": 0},
    }


RUN = trace(
    step(0, "lookup_order", arguments_ref="s3://bucket/args", arguments_hash="h1"),
    step(1, "refund", status="failed", error_code="TIMEOUT"),
)


async def prompt_for(monkeypatch, config, trace_eval_context=RUN):
    prompts = []

    async def generate(**kwargs):
        prompts.append(kwargs["messages"][-1]["content"])
        return SimpleNamespace(text='{"label": "Pass", "explanation": "ok"}')

    monkeypatch.setattr(llm_judge_module, "_get_generate", lambda: generate)
    scorer_module.register_builtin_scorer_handlers()
    handler = scorer_module.get_builtin_judge_scorer_config("llm_judge").handler
    request = ScorerRequest(
        output="refunded",
        input="refund O-1",
        config={"model": "openai/gpt-5-mini", "choice_scores": {"Pass": 1, "Fail": 0}, **config},
        trace_eval_context=trace_eval_context,
    )
    await handler(None, request)
    return prompts[0]


def context_in(prompt):
    return json.loads(prompt.split("TRACE:")[1].split("\n\n## Output")[0])


@pytest.mark.asyncio
async def test_context_is_the_runs_steps_without_empty_fields(monkeypatch):
    context = context_in(await prompt_for(monkeypatch, {"prompt_template": "TRACE:{{context}}"}))
    assert context == {
        "execution_steps": [
            {
                "index": 0,
                "kind": "tool",
                "tool_name": "lookup_order",
                "status": "completed",
                "duration_ms": 0,
                "arguments_hash": "h1",
            },
            {
                "index": 1,
                "kind": "tool",
                "tool_name": "refund",
                "status": "failed",
                "duration_ms": 0,
                "error_code": "TIMEOUT",
            },
        ],
        "features": {"tool_call_count": 2, "error_count": 0},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["context", "context_data"])
async def test_a_configured_context_is_used_first(monkeypatch, key):
    prompt = await prompt_for(
        monkeypatch, {"prompt_template": "TRACE:{{ context }}", key: {"policy": "30 days"}}
    )
    assert context_in(prompt) == {"policy": "30 days"}


@pytest.mark.asyncio
async def test_an_empty_configured_context_does_not_hide_the_trace(monkeypatch):
    prompt = await prompt_for(monkeypatch, {"prompt_template": "TRACE:{{context}}", "context": ""})
    assert len(context_in(prompt)["execution_steps"]) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config", [{"prompt_template": "Judge {{output}}"}, {"criteria": "Judge the output"}]
)
async def test_a_judge_that_does_not_ask_for_the_trace_is_not_sent_it(monkeypatch, config):
    assert await prompt_for(monkeypatch, config) == await prompt_for(monkeypatch, config, None)


@pytest.mark.asyncio
async def test_a_template_can_pick_one_field(monkeypatch):
    prompt = await prompt_for(
        monkeypatch, {"prompt_template": "TRACE:{{context.execution_steps.1.error_code}}."}
    )
    assert "TRACE:TIMEOUT." in prompt


@pytest.mark.asyncio
async def test_a_long_run_is_cut(monkeypatch):
    long_run = trace(*(step(i, "search") for i in range(2000)))
    prompt = await prompt_for(monkeypatch, {"prompt_template": "TRACE:{{context}}"}, long_run)
    context = context_in(prompt)
    assert context["truncated"] is True
    assert len(context["evidence_excerpt"]) == 20000


@pytest.mark.asyncio
async def test_picking_a_field_does_not_change_the_context(monkeypatch):
    long_run = trace(*(step(i, "search", arguments_ref=f"s3://bucket/{i}") for i in range(2000)))
    for run in (RUN, long_run):
        alone = await prompt_for(monkeypatch, {"prompt_template": "TRACE:{{context}}"}, run)
        both = await prompt_for(
            monkeypatch,
            {"prompt_template": "{{context.features.tool_call_count}} TRACE:{{context}}"},
            run,
        )
        assert both == f"{len(run['execution_steps'])} {alone}"
        assert "s3://" not in both


@pytest.mark.asyncio
async def test_a_long_picked_field_is_cut(monkeypatch):
    long_run = trace(*(step(i, "search") for i in range(2000)))
    template = "{{context.execution_steps.1999.index}} TRACE:{{context.execution_steps}}"
    prompt = await prompt_for(
        monkeypatch, {"prompt_template": template, "max_evidence_chars": 5000}, long_run
    )
    context = context_in(prompt)
    assert prompt.startswith("1999 ")
    assert context["truncated"] is True
    assert len(context["evidence_excerpt"]) == 5000


@pytest.mark.asyncio
async def test_a_missing_field_is_a_configuration_error(monkeypatch):
    with pytest.raises(ValueError, match="variable not found.*context.nope"):
        await prompt_for(monkeypatch, {"prompt_template": "{{context}} {{context.nope}}"})


@pytest.mark.asyncio
async def test_a_run_without_a_trace_still_renders(monkeypatch):
    prompt = await prompt_for(monkeypatch, {"prompt_template": "TRACE:{{context}}"}, None)
    assert context_in(prompt) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value, shown", [("", ""), ([], "[]"), ({}, "{}"), (0, "0"), (False, "false")]
)
async def test_an_empty_context_still_shows_in_a_criteria_judge(monkeypatch, value, shown):
    prompt = await prompt_for(monkeypatch, {"criteria": "Judge the output", "context": value})
    assert f"## Context\n{shown}\n\n" in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [0, False])
async def test_a_configured_zero_or_false_is_a_context(monkeypatch, value):
    config = {"prompt_template": "TRACE:{{context}}", "context": value}
    assert context_in(await prompt_for(monkeypatch, config)) is value


@pytest.mark.asyncio
@pytest.mark.parametrize("template", ["TRACE:{{{context}}}", 'TRACE:{{"run": {{context}}}}'])
async def test_braces_around_the_placeholder_do_not_hide_the_trace(monkeypatch, template):
    prompt = await prompt_for(monkeypatch, {"prompt_template": template})
    assert "lookup_order" in prompt
