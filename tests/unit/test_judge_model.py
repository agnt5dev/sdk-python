"""A built-in judge asks for its model as ``provider/model``, naming the provider once."""

from importlib import import_module
from types import SimpleNamespace

import pytest

from agnt5.eval.types import ScorerRequest

# Both packages export a function with the same name as the module.
scorer_module = import_module("agnt5.scorer")
llm_judge_module = import_module("agnt5.eval.llm_judge")


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"model": "openai/gpt-5-mini"}, "openai/gpt-5-mini"),
        ({"provider": "openai", "model": "openai/gpt-5-mini"}, "openai/gpt-5-mini"),
        ({"provider": None, "model": "openai/gpt-5-mini"}, "openai/gpt-5-mini"),
        ({"provider": "", "model": "anthropic/claude-sonnet-5"}, "anthropic/claude-sonnet-5"),
        ({"provider": "OpenAI", "model": "openai/gpt-5-mini"}, "openai/gpt-5-mini"),
        ({"provider": "openai", "model": "gpt-5-mini"}, "openai/gpt-5-mini"),
        ({"provider": "anthropic", "model": "claude-sonnet-5"}, "anthropic/claude-sonnet-5"),
        ({"model": "gpt-5-mini"}, "openai/gpt-5-mini"),
        ({"provider": None, "model": "gpt-5-mini"}, "openai/gpt-5-mini"),
        ({}, "openai/gpt-4o-mini"),
        # With no provider, Claude is the one name that isn't OpenAI's.
        ({"model": "claude-sonnet-5"}, "anthropic/claude-sonnet-5"),
        ({"provider": "", "model": "Claude-Sonnet-5"}, "anthropic/Claude-Sonnet-5"),
        ({"provider": "bedrock", "model": "claude-sonnet-5"}, "bedrock/claude-sonnet-5"),
        # The provider's own name for a model can hold another vendor's.
        ({"provider": "groq", "model": "openai/gpt-oss-120b"}, "groq/openai/gpt-oss-120b"),
        ({"provider": "groq", "model": "groq/openai/gpt-oss-120b"}, "groq/openai/gpt-oss-120b"),
        ({"provider": "openrouter", "model": "openai/gpt-4"}, "openrouter/openai/gpt-4"),
        # These look like provider/model but are whole model IDs.
        ({"provider": "groq", "model": "groq/compound"}, "groq/groq/compound"),
        ({"provider": "openrouter", "model": "openrouter/auto"}, "openrouter/openrouter/auto"),
        # A model on an OpenAI-compatible endpoint.
        ({"model": "acme/house-model"}, "openai/acme/house-model"),
        ({"provider": "gemini", "model": "gemini/gemini-2.5-flash"}, "google/gemini-2.5-flash"),
    ],
)
def test_judge_model_names_the_provider_once(config, expected):
    assert scorer_module._judge_model(config) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("name", scorer_module.BUILTIN_JUDGE_SCORER_NAMES)
@pytest.mark.parametrize("provider", [{}, {"provider": "openai"}])
async def test_every_built_in_judge_uses_it(monkeypatch, name, provider):
    asked = []

    async def fake_llm_judge(*args, **kwargs):
        config = kwargs.get("config") or args[1]
        asked.append(config.model)
        return SimpleNamespace(score=1.0, passed=True, label="pass", explanation="", metadata={})

    monkeypatch.setattr(llm_judge_module, "llm_judge", fake_llm_judge)
    scorer_module.register_builtin_scorer_handlers()
    handler = scorer_module._BUILTIN_JUDGE_SCORER_REGISTRY[name].handler
    config = {
        "criteria": "Is it right?",
        "model": "openai/gpt-5-mini",
        "context_fields": ["input.context"],
        **provider,
    }
    await handler(
        None, ScorerRequest(output="4", input={"context": "2+2=4"}, expected="4", config=config)
    )
    assert asked == ["openai/gpt-5-mini"]
