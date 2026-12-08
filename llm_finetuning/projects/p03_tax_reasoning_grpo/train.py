"""Train a LoRA adapter with GRPO (verifiable rewards) or SFT (rejection-sampled traces).

Usage: python -m llm_finetuning.projects.p03_tax_reasoning_grpo.train --config <yaml> --method grpo [k.sub=v ...]
"""

import argparse
import sys
from pathlib import Path

from datasets import load_dataset

from common import RunTracker, get, get_logger, load_config, set_seed
from llm_finetuning.core import build_grpo_trainer, build_sft_trainer
from llm_finetuning.projects.p03_tax_reasoning_grpo import PROJECT
from llm_finetuning.projects.p03_tax_reasoning_grpo.rewards import build_rewards

GRPO_COLUMNS = {"prompt", "truth", "template_id", "difficulty"}


def run(cfg: dict, method: str, name: str, resume: str | None = None) -> Path:
    set_seed(get(cfg, "seed", 42))
    tracker = RunTracker(PROJECT, name=f"{method}_{name}")
    log = get_logger(f"{PROJECT}.train", run_dir=tracker.run_dir)
    tracker.save_config({**cfg, "method": method})
    tracker.save_git_info()
    data_dir = Path(get(cfg, "data.dir"))

    if method == "grpo":
        dataset = load_dataset("json", data_files=str(data_dir / "train.jsonl"), split="train")
        dataset = dataset.remove_columns([c for c in dataset.column_names if c not in GRPO_COLUMNS])
        reward_funcs, weights = build_rewards(cfg)
        log.info("rewards: %s weights=%s", [f.__name__ for f in reward_funcs], weights)
        trainer = build_grpo_trainer(cfg, dataset, reward_funcs, weights, output_dir=str(tracker.run_dir / "checkpoints"))
    elif method == "sft":
        dataset = load_dataset("json", data_files=str(data_dir / "sft_traces.jsonl"), split="train")
        thinking = {"enable_thinking": get(cfg, "eval.enable_thinking", False)}   # same template as eval
        dataset = dataset.map(lambda _: {"chat_template_kwargs": thinking})
        trainer = build_sft_trainer(cfg, dataset, output_dir=str(tracker.run_dir / "checkpoints"))
    else:
        raise ValueError(f"method must be grpo or sft, got {method!r}")

    log.info("model=%s rows=%d run_dir=%s resume=%s", get(cfg, "model.name"), len(dataset), tracker.run_dir, resume)
    trainer.train(resume_from_checkpoint=resume)

    for entry in trainer.state.log_history:
        step = entry.get("step")
        for key, value in entry.items():
            if isinstance(value, (int, float)) and key != "step":
                tracker.log_metric(key, value, step=step)
    adapter_dir = tracker.run_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    trainer.processing_class.save_pretrained(adapter_dir)
    tracker.update({"adapter_dir": str(adapter_dir), "train_rows": len(dataset)})
    log.info("saved adapter to %s", adapter_dir)
    return tracker.run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", choices=["grpo", "sft"], default="grpo")
    parser.add_argument("--name", default="run")
    parser.add_argument("--resume", default=None, help="checkpoint dir, e.g. runs/.../checkpoints/checkpoint-100")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    log = get_logger(f"{PROJECT}.train")
    try:
        run(load_config(args.config, args.overrides), args.method, args.name, args.resume)
    except Exception:
        log.exception("training failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
