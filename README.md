# LLM Fine-tuning Workbench

Fine-tune open LLMs with different techniques (LoRA SFT, GRPO / RLVR, more to come) and benchmark
them honestly: template-disjoint held-out sets, verifiable rewards, forgetting checks, tracked runs.

## Projects

| # | project | method | status |
|---|---------|--------|--------|
| p03 | [Tax withholding reasoning (GRPO / RLVR)](llm_finetuning/projects/p03_tax_reasoning_grpo/) | Qwen3-4B, GRPO + LoRA r16, composite verifiable reward vs prompt-only / SFT | pipeline complete, full run pending GPU |

## Layout

```text
common/                 config (YAML + dotted overrides), logging, seed, JSONL I/O, RunTracker
llm_finetuning/
  core/                 base.py (dtype / 4-bit / LoRA / model loading)  grpo.py  sft.py  generate.py
  rewards/              numeric.py (strict <answer> parsing, exact match)  format.py (format, length)
  data/                 splits.py (group_split: leakage-safe)
  projects/<pNN_name>/  calculator / generator / configs / train / evaluate / README per project
benchmarking/           harness + suites (shared evaluation, WIP)
notebooks/              analysis notebooks (no training inside)
reports/templates/      model_card.md, experiment_report.md
tests/                  pytest; the calculator tests are the ground-truth gate
runs/                   gitignored: runs/<project>/<timestamp>_<name>/{config.json,git_commit.txt,metrics.json,log.txt}
docs/internal/          gitignored: implementation plans and source notes
.claude/skills/         Claude Code runbooks (tax-grpo-pipeline)
```

## Setup

```bash
uv sync                               # core deps (torch, transformers, trl, peft, datasets)
uv pip install -e ".[dev]"            # pytest, jupyter, ruff
uv pip install -e ".[quant]"          # bitsandbytes, for 4-bit on small GPUs
uv pip install -e ".[eval]"           # lm_eval[hf], for GSM8K / IFEval forgetting checks
cp .env.example .env                  # HF_TOKEN etc.
make test
```

## Conventions

- **Config**: one YAML per run profile; any key overridable on the CLI as `section.key=value`
  (`grpo.learning_rate=5e-5`, `rewards.enabled=[numeric]`). `common.config.load_config` returns a plain dict.
- **Tracking**: every script creates `RunTracker(project, name)` → run folder with config snapshot, git
  commit (+dirty flag), `metrics.json` (`final` + per-step `history`), `log.txt`. Numbers quoted anywhere
  come from those files, never from memory.
- **Logging**: `common.logging.get_logger(name, run_dir)`; scripts return non-zero and log the traceback on failure.
- **Trainers**: thin builders over TRL (`build_grpo_trainer`, `build_sft_trainer`); config sections `grpo:` /
  `sft:` map 1:1 onto `GRPOConfig` / `SFTConfig`, `lora:` onto `LoraConfig`, `model.load_in_4bit` onto bitsandbytes.
- **Rewards**: functions with the TRL signature `(completions, **columns) -> list[float]`; dataset columns
  (e.g. `truth`) arrive as keyword lists.
- **Splits**: `group_split` holds out whole groups (templates); `assert_disjoint` is called by generators.

## Quick example

```python
from common import load_config, RunTracker, get_logger
from llm_finetuning.core import build_grpo_trainer
from llm_finetuning.rewards import exact_match_reward, format_reward
from datasets import load_dataset

cfg = load_config("llm_finetuning/projects/p03_tax_reasoning_grpo/configs/smoke.yaml", ["grpo.max_steps=5"])
tracker = RunTracker("demo", "grpo")
log = get_logger("demo", tracker.run_dir)
ds = load_dataset("json", data_files=cfg["data"]["dir"] + "/train.jsonl", split="train")
trainer = build_grpo_trainer(cfg, ds, [exact_match_reward(), format_reward()], [1.0, 0.2], str(tracker.run_dir))
trainer.train()
```

## Make targets

```text
make test | lint | format | clean
make p03-data            # generate train/heldout JSONL for p03 (full config)
make p03-eval-base       # prompt-only baseline on 100 held-out prompts
make p03-smoke           # Qwen3-0.6B smoke run: proves the pipeline, not a result
```

## Hardware notes

Local dev GPU is 4 GB: run tests, data generation, and `smoke.yaml` (set `model.load_in_4bit=true`).
Qwen3-4B GRPO with 8 rollouts needs ≥24 GB (A100 / L4 on Colab or Kaggle).

## Author

Ankit Gaur — [github.com/ankitgaur0](https://github.com/ankitgaur0) — MIT License
