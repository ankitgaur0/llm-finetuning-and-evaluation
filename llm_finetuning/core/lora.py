"""LoRA (Low-Rank Adaptation) fine-tuning trainer."""

from typing import Optional

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, Trainer

from llm_finetuning.core.base import BaseTrainer


class LoRATrainer(BaseTrainer):
    """Trainer for LoRA fine-tuning."""

    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: list[str] = None

    def __post_init__(self):
        """Initialize default target modules if not provided."""
        if self.target_modules is None:
            self.target_modules = ["q_proj", "v_proj"]

    def prepare_model(self):
        """Load model and apply LoRA adapters."""
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map=self.device,
        )

        lora_config = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=self.target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )

        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        return model

    def train(self, train_dataset, eval_dataset=None) -> None:
        """Train the model with LoRA."""
        model = self.prepare_model()
        training_args = self.get_training_args()

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
        )

        trainer.train()
        model.save_pretrained(f"{self.output_dir}/final_model")
