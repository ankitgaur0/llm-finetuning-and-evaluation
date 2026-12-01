"""Base trainer class with common functionality."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import torch
from transformers import PreTrainedModel, Trainer, TrainingArguments


@dataclass
class BaseTrainer(ABC):
    """Abstract base trainer for all fine-tuning approaches."""

    model_name_or_path: str
    output_dir: str
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    learning_rate: float = 2e-4
    warmup_steps: int = 500
    weight_decay: float = 0.01
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    @abstractmethod
    def prepare_model(self) -> PreTrainedModel:
        """Load and prepare model for training."""
        pass

    @abstractmethod
    def train(self, train_dataset, eval_dataset=None) -> None:
        """Train the model."""
        pass

    def get_training_args(self, **kwargs) -> TrainingArguments:
        """Create TrainingArguments with defaults."""
        return TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=self.num_train_epochs,
            per_device_train_batch_size=self.per_device_train_batch_size,
            per_device_eval_batch_size=self.per_device_eval_batch_size,
            learning_rate=self.learning_rate,
            warmup_steps=self.warmup_steps,
            weight_decay=self.weight_decay,
            seed=self.seed,
            save_strategy="epoch",
            logging_steps=10,
            **kwargs,
        )
