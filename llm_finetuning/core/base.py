"""Shared model-loading pieces for every trainer: dtype, 4-bit quantization, LoRA."""

from typing import Any

import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from common.config import get


def torch_dtype(cfg: dict[str, Any]) -> torch.dtype:
    name = get(cfg, "model.torch_dtype", "bfloat16")
    return getattr(torch, name)


def quant_config(cfg: dict[str, Any]):
    if not get(cfg, "model.load_in_4bit", False):
        return None
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch_dtype(cfg),
    )


def lora_config(cfg: dict[str, Any]) -> LoraConfig:
    return LoraConfig(
        r=get(cfg, "lora.r", 16),
        lora_alpha=get(cfg, "lora.alpha", 32),
        lora_dropout=get(cfg, "lora.dropout", 0.05),
        target_modules=get(cfg, "lora.target_modules", "all-linear"),
        bias="none",
        task_type="CAUSAL_LM",
    )


def load_model_and_tokenizer(
    cfg: dict[str, Any], adapter: str | None = None
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    name = get(cfg, "model.name")
    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        name,
        dtype=torch_dtype(cfg),
        quantization_config=quant_config(cfg),
        device_map="auto",
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tokenizer
