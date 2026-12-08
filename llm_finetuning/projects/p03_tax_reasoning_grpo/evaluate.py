"""Held-out pass@1 (greedy) plus deterministic failure-mode labels for base or base+adapter.

Usage: python -m ...evaluate --config <yaml> [--adapter runs/.../adapter] [--limit 50] [--name grpo]
       [--samples 8 --temperature 1.0 --split train]   # pass@k: is there GRPO signal at all?
"""

import argparse
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from common import RunTracker, get, get_logger, load_config, read_jsonl, set_seed, write_jsonl
from llm_finetuning.core import generate_chat, load_model_and_tokenizer
from llm_finetuning.projects.p03_tax_reasoning_grpo import PROJECT
from llm_finetuning.projects.p03_tax_reasoning_grpo.calculator import Scenario, classify_error
from llm_finetuning.rewards import parse_answer


def score(records: list[dict], completions: list[str]) -> tuple[dict, list[dict]]:
    rows, by_difficulty, modes = [], defaultdict(list), Counter()
    for record, text in zip(records, completions, strict=True):
        predicted = parse_answer(text)
        label = classify_error(Scenario.from_dict(record["scenario"]), predicted, Decimal(str(record["truth"])))
        correct = label == "correct"
        by_difficulty[record["difficulty"]].append(correct)
        modes[label] += 1
        rows.append({**{k: record[k] for k in ("id", "template_id", "difficulty", "truth")},
                     "predicted": predicted, "label": label, "completion": text})
    n = len(rows)
    metrics = {
        "n": n,
        "pass_at_1": sum(r["label"] == "correct" for r in rows) / n,
        "format_rate": sum(r["predicted"] is not None for r in rows) / n,
        "mean_completion_chars": sum(len(r["completion"]) for r in rows) / n,
        "pass_at_1_by_difficulty": {k: sum(v) / len(v) for k, v in sorted(by_difficulty.items())},
        "failure_modes": dict(modes.most_common()),
    }
    return metrics, rows


def pass_at_k(rows: list[dict], k: int) -> dict:
    """Group k samples per prompt. A prompt with mixed correct/wrong samples is the only kind GRPO learns from."""
    per_prompt = defaultdict(list)
    for row in rows:
        per_prompt[row["id"]].append(row["label"] == "correct")
    hits = [sum(v) for v in per_prompt.values()]
    n = len(hits)
    return {
        "k": k,
        "prompts": n,
        f"pass_at_{k}": sum(h > 0 for h in hits) / n,
        "sample_accuracy": sum(hits) / (n * k),
        "frac_prompts_mixed": sum(0 < h < k for h in hits) / n,
        "frac_prompts_all_wrong": sum(h == 0 for h in hits) / n,
        "hits_histogram": dict(sorted(Counter(hits).items())),
    }


def run(cfg: dict, adapter: str | None, limit: int | None, name: str,
        samples: int = 1, temperature: float = 0.0, split: str = "heldout") -> dict:
    if samples > 1 and temperature <= 0:
        raise ValueError("--samples > 1 needs --temperature > 0 (greedy samples are identical)")
    set_seed(get(cfg, "seed", 42))
    tracker = RunTracker(PROJECT, name=f"eval_{name}")
    log = get_logger(f"{PROJECT}.evaluate", run_dir=tracker.run_dir)
    tracker.save_config({**cfg, "adapter": adapter, "limit": limit, "samples": samples,
                         "temperature": temperature, "split": split})
    tracker.save_git_info()
    records = list(read_jsonl(Path(get(cfg, "data.dir")) / f"{split}.jsonl", limit=limit))
    model, tokenizer = load_model_and_tokenizer(cfg, adapter=adapter)
    log.info("model=%s adapter=%s split=%s prompts=%d samples=%d T=%.2f",
             get(cfg, "model.name"), adapter, split, len(records), samples, temperature)
    expanded = [r for r in records for _ in range(samples)]
    completions = generate_chat(
        model, tokenizer, [r["prompt"] for r in expanded],
        max_new_tokens=get(cfg, "eval.max_new_tokens", 768),
        batch_size=get(cfg, "eval.batch_size", 8),
        temperature=temperature,
        enable_thinking=get(cfg, "eval.enable_thinking", False),
    )
    metrics, rows = score(expanded, completions)
    if samples > 1:
        metrics["pass_at_k"] = pass_at_k(rows, samples)
        log.info("pass@k: %s", metrics["pass_at_k"])
    write_jsonl(tracker.run_dir / "predictions.jsonl", rows)
    tracker.update(metrics)
    log.info("per-sample acc=%.3f format=%.3f chars=%.0f modes=%s", metrics["pass_at_1"], metrics["format_rate"],
             metrics["mean_completion_chars"], metrics["failure_modes"])
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--name", default="base")
    parser.add_argument("--samples", type=int, default=1, help="completions per prompt (pass@k)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--split", choices=["heldout", "train"], default="heldout")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    log = get_logger(f"{PROJECT}.evaluate")
    try:
        run(load_config(args.config, args.overrides), args.adapter, args.limit, args.name,
            args.samples, args.temperature, args.split)
    except Exception:
        log.exception("evaluation failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
