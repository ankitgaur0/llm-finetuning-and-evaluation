from llm_finetuning.projects.p03_tax_reasoning_grpo.rewards import build_rewards
from llm_finetuning.rewards import exact_match_reward, format_reward, length_penalty, parse_answer


def test_parse_answer_strict():
    assert parse_answer("steps...\n<answer>412.37</answer>") == 412.37
    assert parse_answer("<answer>$1,234.50</answer>") == 1234.5
    assert parse_answer("<ANSWER> 12 </ANSWER>") == 12.0
    assert parse_answer("no tag here 412.37") is None
    assert parse_answer("<answer>1</answer> or maybe <answer>2</answer>") is None
    assert parse_answer("<answer>twelve</answer>") is None
    assert parse_answer("") is None


def test_numeric_reward_handles_strings_and_conversational_completions():
    reward = exact_match_reward()
    completions = ["<answer>84.62</answer>", [{"role": "assistant", "content": "<answer>84.61</answer>"}], "nothing"]
    assert reward(completions, truth=[84.62, 84.62, 84.62]) == [1.0, 1.0, 0.0]
    assert reward.__name__ == "numeric_exact"


def test_format_and_length_rewards():
    assert format_reward()(["<answer>1</answer>", "x"]) == [1.0, 0.0]
    penalty = length_penalty(max_chars=5)
    assert penalty(["123456", "12"]) == [-0.5, 0.0]
    assert penalty.__name__ == "length_penalty"


def test_build_rewards_respects_ablation_config():
    cfg = {"rewards": {"enabled": ["numeric", "length"], "weights": {"numeric": 1.0, "format": 0.2}}}
    funcs, weights = build_rewards(cfg)
    assert [f.__name__ for f in funcs] == ["numeric_exact", "length_penalty"]
    assert weights == [1.0, 1.0]


def test_build_rewards_rejects_unknown():
    import pytest

    with pytest.raises(ValueError):
        build_rewards({"rewards": {"enabled": ["bleu"]}})
