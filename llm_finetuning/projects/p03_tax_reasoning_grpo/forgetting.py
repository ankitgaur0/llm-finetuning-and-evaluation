"""Forgetting check: GSM8K + IFEval through lm-evaluation-harness, base vs base+adapter.

Requires `pip install "lm_eval[hf]"`. Usage: python -m ...forgetting --config <yaml> [--adapter <dir>] [--limit 200]
"""

import argparse
import json
import shutil
import subprocess
import sys

from common import RunTracker, get, get_logger, load_config
from llm_finetuning.projects.p03_tax_reasoning_grpo import PROJECT


def run(cfg: dict, adapter: str | None, tasks: str, limit: int | None) -> dict:
    tracker = RunTracker(PROJECT, name=f"forgetting_{'adapter' if adapter else 'base'}")
    log = get_logger(f"{PROJECT}.forgetting", run_dir=tracker.run_dir)
    tracker.save_config({**cfg, "adapter": adapter, "tasks": tasks, "limit": limit})
    if shutil.which("lm_eval") is None:
        raise RuntimeError('lm_eval not found: install with  uv pip install "lm_eval[hf]"')
    model_args = f"pretrained={get(cfg, 'model.name')},dtype={get(cfg, 'model.torch_dtype', 'bfloat16')}"
    if adapter:
        model_args += f",peft={adapter}"
    out_dir = tracker.run_dir / "lm_eval"
    cmd = ["lm_eval", "--model", "hf", "--model_args", model_args, "--tasks", tasks, "--batch_size", "auto",
           "--apply_chat_template", "--output_path", str(out_dir)]
    if limit:
        cmd += ["--limit", str(limit)]
    log.info("running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    results = {}
    for path in out_dir.rglob("results_*.json"):
        for task, values in json.loads(path.read_text())["results"].items():
            results[task] = {k: v for k, v in values.items() if isinstance(v, (int, float))}
    tracker.update({"tasks": results})
    log.info("results: %s", json.dumps(results, indent=1))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--tasks", default="gsm8k,ifeval")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    log = get_logger(f"{PROJECT}.forgetting")
    try:
        run(load_config(args.config, args.overrides), args.adapter, args.tasks, args.limit)
    except Exception:
        log.exception("forgetting check failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
