"""Build train/heldout JSONL with a template-disjoint split and a stats.json for the validation gate."""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from common import get, get_logger, load_config, set_seed, write_jsonl
from llm_finetuning.data import assert_disjoint, group_split
from llm_finetuning.projects.p03_tax_reasoning_grpo import PROJECT
from llm_finetuning.projects.p03_tax_reasoning_grpo.calculator import Scenario, withholding
from llm_finetuning.projects.p03_tax_reasoning_grpo.prompts import build_messages
from llm_finetuning.projects.p03_tax_reasoning_grpo.scenarios import sample_scenarios
from llm_finetuning.projects.p03_tax_reasoning_grpo.templates import TEMPLATES, Template, render

log = get_logger(f"{PROJECT}.generator")


def make_records(pairs: list[tuple[Scenario, str]], templates: list[Template], split: str, seed: int) -> list[dict]:
    rng = random.Random(seed)
    records = []
    for i, (scenario, difficulty) in enumerate(pairs):
        template = templates[i % len(templates)]
        records.append(
            {
                "id": f"{split}-{i:05d}",
                "split": split,
                "template_id": template.id,
                "difficulty": difficulty,
                "prompt": build_messages(render(template, scenario, rng), scenario.filing_status),
                "truth": float(withholding(scenario)),
                "scenario": scenario.to_dict(),
            }
        )
    return records


def build(cfg: dict) -> dict:
    seed = get(cfg, "seed", 42)
    set_seed(seed)
    data_dir = Path(get(cfg, "data.dir"))
    mix = get(cfg, "data.difficulty_mix")
    train_templates, heldout_templates, heldout_ids = group_split(
        TEMPLATES, key=lambda t: t.id, heldout_fraction=get(cfg, "data.heldout_template_fraction", 0.2), seed=seed
    )
    train = make_records(sample_scenarios(get(cfg, "data.n_train"), seed, mix), train_templates, "train", seed)
    heldout = make_records(sample_scenarios(get(cfg, "data.n_heldout"), seed + 1, mix), heldout_templates, "heldout", seed + 1)
    assert_disjoint(train, heldout, key=lambda r: r["template_id"])
    shared_scenarios = {json.dumps(r["scenario"], sort_keys=True) for r in train} & {
        json.dumps(r["scenario"], sort_keys=True) for r in heldout
    }
    if shared_scenarios:
        log.warning("%d identical scenarios appear in both splits (different templates)", len(shared_scenarios))

    write_jsonl(data_dir / "train.jsonl", train)
    write_jsonl(data_dir / "heldout.jsonl", heldout)
    stats = {
        "n_train": len(train),
        "n_heldout": len(heldout),
        "train_templates": sorted(t.id for t in train_templates),
        "heldout_templates": sorted(heldout_ids),
        "template_overlap": 0,
        "scenario_overlap": len(shared_scenarios),
        "difficulty_train": dict(Counter(r["difficulty"] for r in train)),
        "difficulty_heldout": dict(Counter(r["difficulty"] for r in heldout)),
        "truth_train": _summary([r["truth"] for r in train]),
        "truth_heldout": _summary([r["truth"] for r in heldout]),
        "seed": seed,
    }
    (data_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    log.info("wrote %s (%d) and %s (%d)", data_dir / "train.jsonl", len(train), data_dir / "heldout.jsonl", len(heldout))
    log.info("heldout templates: %s", stats["heldout_templates"])
    return stats


def _summary(values: list[float]) -> dict:
    values = sorted(values)
    return {
        "min": values[0],
        "median": values[len(values) // 2],
        "max": values[-1],
        "zero_fraction": sum(v == 0 for v in values) / len(values),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*", help="dotted overrides, e.g. data.n_train=200")
    args = parser.parse_args(argv)
    try:
        build(load_config(args.config, args.overrides))
    except Exception:
        log.exception("data generation failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
