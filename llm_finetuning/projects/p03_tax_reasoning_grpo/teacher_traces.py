"""Rejection-sampled SFT data: sample k traces per train prompt, keep the shortest calculator-correct one."""

import argparse
import sys
from pathlib import Path

from common import RunTracker, get, get_logger, load_config, read_jsonl, set_seed, write_jsonl
from llm_finetuning.core import generate_chat, load_model_and_tokenizer
from llm_finetuning.projects.p03_tax_reasoning_grpo import PROJECT
from llm_finetuning.rewards import parse_answer


def run(cfg: dict) -> dict:
    set_seed(get(cfg, "seed", 42))
    tracker = RunTracker(PROJECT, name="teacher_traces")
    log = get_logger(f"{PROJECT}.teacher", run_dir=tracker.run_dir)
    tracker.save_config(cfg)
    data_dir = Path(get(cfg, "data.dir"))
    records = list(read_jsonl(data_dir / "train.jsonl", limit=get(cfg, "teacher.max_prompts")))
    k = get(cfg, "teacher.samples_per_prompt", 4)
    teacher_cfg = {**cfg, "model": {**cfg["model"], "name": get(cfg, "teacher.name") or get(cfg, "model.name")}}
    model, tokenizer = load_model_and_tokenizer(teacher_cfg)
    log.info("teacher=%s prompts=%d samples/prompt=%d", get(teacher_cfg, "model.name"), len(records), k)

    kept, attempts = [], 0
    for sample_idx in range(k):
        pending = [r for r in records if r["id"] not in {x["id"] for x in kept}]
        if not pending:
            break
        completions = generate_chat(
            model, tokenizer, [r["prompt"] for r in pending],
            max_new_tokens=get(cfg, "eval.max_new_tokens", 768),
            batch_size=get(cfg, "eval.batch_size", 8),
            temperature=get(cfg, "teacher.temperature", 0.7),
            enable_thinking=get(cfg, "teacher.enable_thinking", False),
        )
        attempts += len(completions)
        for record, text in zip(pending, completions, strict=True):
            value = parse_answer(text)
            if value is not None and abs(value - record["truth"]) <= 0.01:
                kept.append({"id": record["id"], "prompt": record["prompt"], "completion": [{"role": "assistant", "content": text}]})
        log.info("round %d: kept %d / %d prompts so far", sample_idx + 1, len(kept), len(records))

    write_jsonl(data_dir / "sft_traces.jsonl", kept)
    stats = {"prompts": len(records), "kept": len(kept), "attempts": attempts, "keep_rate": len(kept) / max(1, len(records))}
    tracker.update(stats)
    log.info("wrote %s: %s", data_dir / "sft_traces.jsonl", stats)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    log = get_logger(f"{PROJECT}.teacher")
    try:
        run(load_config(args.config, args.overrides))
    except Exception:
        log.exception("teacher trace generation failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
