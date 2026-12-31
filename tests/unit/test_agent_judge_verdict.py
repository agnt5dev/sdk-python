"""agent_judge asks for a 0 to 1 score and refuses any other scale."""

import importlib
import json
from types import SimpleNamespace

import pytest

from agnt5.eval.llm_judge import LLMJudgeConfig, llm_judge
from agnt5.eval.types import ScorerRequest

# `agnt5.scorer` is also the decorator, so import the module by name.
scorer_mod = importlib.import_module("agnt5.scorer")


@pytest.fixture
def judge(monkeypatch):
    """Runs a built-in judge on a scripted reply. Returns the result and the system prompt."""

    async def run(reply, name="agent_judge", **config):
        captured = {}

        async def generate(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(text=json.dumps(reply))

        module = importlib.import_module("agnt5.eval.llm_judge")
        monkeypatch.setattr(module, "_get_generate", lambda: generate)
        scorer_mod.register_builtin_scorer_handlers()
        handler = scorer_mod.get_builtin_judge_scorer_config(name).handler
        request = ScorerRequest(input={"context": "A refund."}, output="Refunded.", config=config)
        result = await handler(None, request)
        return result, captured["messages"][0]["content"]

    return run


async def test_prompt_names_the_fields_and_the_scale(judge):
    result, system_prompt = await judge(
        {"score": 0.2, "passed": False, "explanation": "Only one charge exists."}
    )
    assert '"score": a number between 0.0 and 1.0' in system_prompt
    assert '"passed"' in system_prompt and '"explanation"' in system_prompt
    assert (result.score, result.passed) == (0.2, False)
    assert result.explanation == "Only one charge exists."


@pytest.mark.parametrize("score", [2, 1.01, -1, 85])
@pytest.mark.parametrize("extra", [{}, {"passed": True}, {"passed": False}])
async def test_score_outside_the_scale_is_an_error(judge, score, extra):
    with pytest.raises(ValueError, match=f"between 0 and 1, got {score}"):
        await judge({"score": score, "verdict": "fail", **extra})


@pytest.mark.parametrize(("score", "passed"), [(0, False), (0.7, True), (1, True)])
async def test_scores_on_the_scale_still_count(judge, score, passed):
    result, _ = await judge({"score": score})
    assert (result.score, result.passed) == (score, passed)


async def test_custom_system_prompt_is_used_as_written(judge):
    _, system_prompt = await judge({"score": 1}, system_prompt="Judge refunds only.")
    assert system_prompt == "Judge refunds only."


async def test_choice_scores_ask_for_a_label_only(judge):
    scores = {"Bad": 0, "Good": 1}
    result, system_prompt = await judge({"label": "Bad", "score": 4}, choice_scores=scores)
    assert '"score"' not in system_prompt and '"label"' in system_prompt
    assert (result.score, result.label) == (0, "Bad")


async def test_choice_scores_can_still_be_read_from_passed(judge):
    scores = {"Bad": 0, "Good": 1}
    result, _ = await judge({"passed": False, "score": 4}, choice_scores=scores)
    assert (result.score, result.label, result.passed) == (0, "Bad", False)


@pytest.mark.parametrize("name", ["llm_judge", "goal_success", "faithfulness"])
async def test_other_judges_still_cap_the_score(judge, name):
    config = {"criteria": "Is it right?", "context_fields": ["input.context"]}
    result, _ = await judge({"score": 4}, name=name, **config)
    assert (result.score, result.passed) == (1, True)


async def test_direct_llm_judge_still_caps_the_score(monkeypatch):
    async def generate(**kwargs):
        return SimpleNamespace(text='{"score": 4}')

    module = importlib.import_module("agnt5.eval.llm_judge")
    monkeypatch.setattr(module, "_get_generate", lambda: generate)
    assert (await llm_judge("x", LLMJudgeConfig(criteria="Is it right?"))).score == 1
