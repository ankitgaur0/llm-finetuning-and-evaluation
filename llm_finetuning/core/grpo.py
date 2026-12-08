"""GRPO trainer builder (TRL). Config keys: model.*, lora.*, grpo.* map 1:1 onto GRPOConfig."""

from collections.abc import Callable
from typing import Any

from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

from common.config import get
from llm_finetuning.core.base import lora_config, quant_config

GRPO_DEFAULTS: dict[str, Any] = {
    "learning_rate": 5e-5,
    "num_generations": 8,
    "max_completion_length": 768,
    "beta": 0.04,
    "loss_type": "dapo",
    "scale_rewards": "group",
    "mask_truncated_completions": True,
    "temperature": 1.0,
    "per_device_train_batch_size": 8,
    "gradient_accumulation_steps": 1,
    "bf16": True,
    "gradient_checkpointing": True,
    "logging_steps": 1,
    "log_completions": True,
    "num_completions_to_print": 2,
    "save_strategy": "steps",
    "save_steps": 50,
    "report_to": "none",
}


def build_grpo_trainer(
    cfg: dict[str, Any],
    train_dataset: Dataset,
    reward_funcs: list[Callable],
    reward_weights: list[float] | None,
    output_dir: str,
) -> GRPOTrainer:
    # Rollouts must use the same chat template as eval. Qwen3 defaults to thinking mode, which TRL
    # would otherwise apply silently (train in <think> mode, eval without it).
    template_kwargs = {"enable_thinking": get(cfg, "eval.enable_thinking", False)}
    args = GRPOConfig(
        output_dir=output_dir,
        seed=get(cfg, "seed", 42),
        reward_weights=reward_weights,
        **{**GRPO_DEFAULTS, "chat_template_kwargs": template_kwargs, **get(cfg, "grpo", {})},
    )
    effective = args.per_device_train_batch_size * args.gradient_accumulation_steps
    if effective % args.num_generations:
        raise ValueError(
            f"effective batch {effective} must be divisible by num_generations={args.num_generations}"
        )
    return GRPOTrainer(
        model=get(cfg, "model.name"),
        reward_funcs=reward_funcs,
        args=args,
        train_dataset=train_dataset,
        peft_config=lora_config(cfg),
        quantization_config=quant_config(cfg),
    )
