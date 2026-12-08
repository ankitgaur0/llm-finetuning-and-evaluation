"""SFT trainer builder (TRL), prompt-completion format, loss on completion tokens only."""

from typing import Any

from datasets import Dataset
from trl import SFTConfig, SFTTrainer

from common.config import get
from llm_finetuning.core.base import lora_config, quant_config

SFT_DEFAULTS: dict[str, Any] = {
    "learning_rate": 2e-5,
    "num_train_epochs": 2,
    "max_length": 2048,
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "bf16": True,
    "gradient_checkpointing": True,
    "logging_steps": 5,
    "save_strategy": "epoch",
    "report_to": "none",
}


def build_sft_trainer(cfg: dict[str, Any], train_dataset: Dataset, output_dir: str) -> SFTTrainer:
    args = SFTConfig(output_dir=output_dir, seed=get(cfg, "seed", 42), **{**SFT_DEFAULTS, **get(cfg, "sft", {})})
    return SFTTrainer(
        model=get(cfg, "model.name"),
        args=args,
        train_dataset=train_dataset,
        peft_config=lora_config(cfg),
        quantization_config=quant_config(cfg),
    )
