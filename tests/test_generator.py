import json
import random
import re
import string

from llm_finetuning.projects.p03_tax_reasoning_grpo.generator import build
from llm_finetuning.projects.p03_tax_reasoning_grpo.scenarios import sample_scenarios
from llm_finetuning.projects.p03_tax_reasoning_grpo.templates import TEMPLATES, phrases, render

REQUIRED_INFO = {"status", "wages", "freq", "step2", "credit", "other_income", "deductions", "extra"}
MIX = {"easy": 0.4, "mid": 0.4, "hard": 0.2}


def _fields(template_text: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(template_text) if name}


def test_every_template_exposes_every_w4_input():
    for t in TEMPLATES:
        fields = _fields(t.text)
        covered = {
            "status": {"status", "status_key"} & fields,
            "wages": {"wages"} & fields,
            "freq": {"freq", "freq_word"} & fields,
            "step2": {"step2", "step2_sentence"} & fields,
            "credit": {"credit", "credit_sentence"} & fields,
            "other_income": {"other_income", "step4ab_sentence"} & fields,
            "deductions": {"deductions", "step4ab_sentence"} & fields,
            "extra": {"extra", "extra_sentence"} & fields,
        }
        missing = {k for k, v in covered.items() if not v}
        assert not missing, f"{t.id} missing {missing}"
    assert len({t.id for t in TEMPLATES}) == len(TEMPLATES)


def test_sampling_is_deterministic_and_unique():
    a = sample_scenarios(50, seed=1, mix=MIX)
    b = sample_scenarios(50, seed=1, mix=MIX)
    assert a == b
    assert len({s for s, _ in a}) == 50


def test_render_mentions_wages_and_has_no_unfilled_placeholders():
    rng = random.Random(0)
    for scenario, _ in sample_scenarios(10, seed=3, mix=MIX):
        for t in TEMPLATES:
            text = render(t, scenario, rng)
            assert "{" not in text and "}" not in text
            assert f"${scenario.wages_per_period:,.2f}" in text
    assert set(phrases(scenario, rng)) >= {"name", "status", "wages"}


def test_build_writes_disjoint_splits(tmp_path):
    cfg = {
        "seed": 7,
        "data": {"dir": str(tmp_path), "n_train": 40, "n_heldout": 12, "heldout_template_fraction": 0.2, "difficulty_mix": MIX},
    }
    stats = build(cfg)
    assert stats["template_overlap"] == 0
    assert not set(stats["train_templates"]) & set(stats["heldout_templates"])
    assert len(stats["heldout_templates"]) == 4
    rows = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    assert len(rows) == 40
    assert rows[0]["prompt"][0]["role"] == "system" and rows[0]["prompt"][1]["role"] == "user"
    assert re.search(r"STANDARD schedule", rows[0]["prompt"][1]["content"])
    assert isinstance(rows[0]["truth"], float)
