---
name: tax-grpo-pipeline
description: Runbook and validation gates for the p03 tax-withholding GRPO/RLVR project (data generation, calculator checks, SFT/GRPO training, evaluation, forgetting checks, release). Use when working on anything under llm_finetuning/projects/p03_tax_reasoning_grpo or when asked to run, extend, debug or report on the tax reasoning fine-tune.
---

# tax-grpo-pipeline

Project root: `llm_finetuning/projects/p03_tax_reasoning_grpo/` (P03 below). Run everything with
`uv run` from the repo root. Plan and sources live in `docs/internal/` (gitignored); read
`IMPLEMENTATION_PLAN.md` first if the task touches design.

## Non-negotiables

1. Ground truth is `P03/calculator.py` (IRS Pub 15-T 2025, Worksheet 1A). Never change tax
   numbers in `tax_tables.py` without citing the publication page. If the tax year changes,
   add a new table module; do not edit the old one.
2. Held-out templates never appear in training. `generator.py` asserts zero overlap; if it
   fails, fix the split, never the assertion.
3. Never invent metrics. Report only numbers found in `runs/p03_tax_reasoning_grpo/*/metrics.json`.
   If a number is missing, say it is missing.
4. Every script logs through `common.logging.get_logger` and tracks through `common.tracking.RunTracker`.
   No bare `print` in scripts (notebooks are fine).
5. Keep the reward strict: only one well-formed `<answer>…</answer>` tag counts.

## Stages and gates

| stage | command | gate before moving on |
|---|---|---|
| 0 tests | `uv run pytest tests/ -q` | all green |
| 1 data | `uv run python -m llm_finetuning.projects.p03_tax_reasoning_grpo.generator --config P03/configs/full.yaml` | `data/stats.json`: `template_overlap == 0`, sizes match config |
| 2 baseline | `uv run python -m ...p03_tax_reasoning_grpo.evaluate --config ... --limit 50` | runs end-to-end; pass@1 + failure modes written |
| 3 SFT data | `uv run python -m ...p03_tax_reasoning_grpo.teacher_traces --config ...` | `kept/total` ratio logged; kept traces all calculator-correct |
| 4 train | `uv run python -m ...p03_tax_reasoning_grpo.train --config P03/configs/smoke.yaml method=grpo` | reward mean rises over steps; completions logged |
| 5 full | same with `configs/full.yaml` on a ≥24 GB GPU (Colab/Kaggle notebook) | adapter saved under run dir |
| 6 ablate | `train.py ... rewards.enabled=[numeric]` etc. | one run dir per ablation |
| 7 forget | `uv run python -m ...p03_tax_reasoning_grpo.forgetting --adapter <dir>` | GSM8K + IFEval before/after deltas in metrics.json |
| 8 release | fill `reports/templates/model_card.md` | real numbers only; "not tax advice" present |

Dotted CLI overrides work on every script: `key.subkey=value` (YAML-typed).

## Hardware reality

Local GPU is an RTX 3050 4 GB: use it for tests, data generation, and `configs/smoke.yaml`
with `model.load_in_4bit=true`. Qwen3-4B GRPO needs ≥24 GB (A100/L4). Do not pretend a
local run is a result.

## When extending

- New reward: add to `llm_finetuning/rewards/`, register by name in `P03/rewards.py`, add a
  test in `tests/test_rewards.py`, add to `rewards.enabled` default list only if the ablation
  shows it helps.
- New failure mode: add a counterfactual in `calculator.py::counterfactuals()` so it is
  deterministic, then it appears in `evaluate.py` automatically.
- New template: append to `templates.py` with a new id; rerun stage 1 (split is by id).
