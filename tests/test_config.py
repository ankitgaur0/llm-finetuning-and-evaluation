from common import apply_overrides, get, load_config


def test_dotted_overrides_are_yaml_typed(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("grpo: {learning_rate: 1.0e-6, num_generations: 8}\nrewards: {enabled: [numeric]}\n")
    cfg = load_config(path, ["grpo.learning_rate=5e-5", "grpo.beta=0.04", "rewards.enabled=[numeric,format]", "model.name=Qwen/Qwen3-0.6B"])
    assert cfg["grpo"]["learning_rate"] == 5e-5
    assert cfg["grpo"]["beta"] == 0.04
    assert cfg["rewards"]["enabled"] == ["numeric", "format"]
    assert get(cfg, "model.name") == "Qwen/Qwen3-0.6B"
    assert get(cfg, "missing.key", "d") == "d"


def test_bad_override():
    import pytest

    with pytest.raises(ValueError):
        apply_overrides({}, ["novalue"])
