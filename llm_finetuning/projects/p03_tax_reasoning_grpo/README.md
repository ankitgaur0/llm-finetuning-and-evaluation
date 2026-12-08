# p03 — Reasoning LLM Fine-Tuning for Tax Withholding (GRPO / RLVR)

Teach a small open model (Qwen3-4B) to compute per-paycheck US federal income tax withholding from a
W-4 scenario, using RL with a **verifiable** reward: a deterministic IRS Pub 15-T calculator checks the
final number. Compared against prompt-only and SFT baselines on a **template-disjoint** held-out set.

Not tax advice. Federal income tax only (no FICA/state), tax year 2025, percentage method for automated
payroll systems, Step 2 handled via the checkbox.

## Pipeline

```
scenarios.py ──> calculator.py (truth) ──> templates.py ──> generator.py ──> data/{train,heldout}.jsonl
                                                                                 │
   teacher_traces.py (rejection-sampled SFT data) <──────────────────────────────┤
   train.py --method sft  |  train.py --method grpo (rewards.py)  <──────────────┘
   evaluate.py (pass@1 + failure modes)   forgetting.py (GSM8K / IFEval via lm_eval)
```

| file | role |
|---|---|
| `tax_tables.py` | 2025 Pub 15-T Worksheet 1A constants and the six annual rate schedules (cited, frozen) |
| `calculator.py` | `Scenario`, `compute()`, `withholding()`, `counterfactuals()`, `classify_error()` — Decimal, cents, ROUND_HALF_UP |
| `scenarios.py` | stratified sampler; `hard` places wages within $500 of a bracket edge |
| `templates.py` | 20 phrasing templates with stable ids (split unit) |
| `prompts.py` | system prompt (method) + the two schedules for the filing status; `<answer>…</answer>` contract |
| `generator.py` | writes JSONL + `stats.json`; asserts zero template overlap |
| `rewards.py` | `numeric` (exact to the cent), `format`, `length`; `rewards.enabled` drives ablations |
| `train.py` | GRPO or SFT with LoRA via TRL; saves adapter + metrics under `runs/` |
| `evaluate.py` | greedy pass@1 on held-out; failure modes from calculator counterfactuals |
| `forgetting.py` | `lm_eval` wrapper for GSM8K + IFEval, base vs adapter |

## Run

```bash
uv run pytest tests/ -q
P=llm_finetuning.projects.p03_tax_reasoning_grpo
C=llm_finetuning/projects/p03_tax_reasoning_grpo/configs

uv run python -m $P.generator      --config $C/full.yaml
uv run python -m $P.evaluate       --config $C/full.yaml --name prompt_only --limit 100
uv run python -m $P.teacher_traces --config $C/full.yaml
uv run python -m $P.train          --config $C/full.yaml --method sft  --name baseline
uv run python -m $P.train          --config $C/full.yaml --method grpo --name composite
uv run python -m $P.train          --config $C/full.yaml --method grpo --name ablate_numeric_only rewards.enabled=[numeric]
uv run python -m $P.evaluate       --config $C/full.yaml --adapter runs/p03_tax_reasoning_grpo/<run>/adapter --name grpo
uv run python -m $P.forgetting     --config $C/full.yaml --adapter runs/p03_tax_reasoning_grpo/<run>/adapter
```

Any key can be overridden on the command line: `grpo.learning_rate=1e-5 data.n_train=1000`.
`configs/smoke.yaml` (Qwen3-0.6B) proves the pipeline on a small GPU; it is not a result.

## Design decisions

- **Verifiable reward over RLHF**: the answer is checkable by code; no human labels, no learned reward model to game.
- **GRPO over PPO/DPO**: no critic (memory), no preference pairs; group-relative advantages from 8 rollouts.
- **`loss_type=dapo`, `beta=0.04`**: token-level aggregation avoids GRPO's length bias; a small KL keeps the
  adapter near the base on a narrow domain.
- **Template-disjoint split**: random splits leak phrasing; held-out templates are never trained on.
- **Strict parsing**: exactly one `<answer>` tag counts; the format reward is a helper (weight 0.2), the length
  penalty is soft (−0.5 past 2,500 chars) because hard length shaping hurts reasoning.
- **Calculator stays in production**: the model's value is parsing messy inputs, choosing steps, and explaining.

## Outputs

`runs/p03_tax_reasoning_grpo/<timestamp>_<name>/` with `config.json`, `git_commit.txt`, `metrics.json`,
`log.txt`, `predictions.jsonl` (eval) or `adapter/` (train). Fill `reports/templates/model_card.md` only
with numbers from those files.
