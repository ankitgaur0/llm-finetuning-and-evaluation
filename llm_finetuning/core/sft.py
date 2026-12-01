"""Supervised Fine-Tuning (SFT) trainer."""

import torch
from transformers import AutoModelForCausalLM, Trainer

from llm_finetuning.core.base import BaseTrainer


class SFTTrainer(BaseTrainer):
    """Trainer for Supervised Fine-Tuning."""

    use_lora: bool = False

    def prepare_model(self):
        """Load model for SFT."""
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map=self.device,
        )

        if self.use_lora:
            from peft import LoraConfig, get_peft_model

            lora_config = LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                target_modules=["q_proj", "v_proj"],
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()

        return model

    def train(self, train_dataset, eval_dataset=None) -> None:
        """Train the model with SFT."""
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
