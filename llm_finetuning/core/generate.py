"""Batch inference and generation utilities."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def generate_batch(
    model_name_or_path: str,
    prompts: list[str],
    max_length: int = 128,
    temperature: float = 0.7,
    top_p: float = 0.9,
    num_return_sequences: int = 1,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> list[str]:
    """Generate completions for a batch of prompts."""
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=temperature,
            top_p=top_p,
            num_return_sequences=num_return_sequences,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    generations = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    return generations
