"""Batched chat generation for base or base+adapter models."""

from collections.abc import Iterable

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase


@torch.no_grad()
def generate_chat(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    conversations: Iterable[list[dict[str, str]]],
    max_new_tokens: int = 768,
    batch_size: int = 8,
    temperature: float = 0.0,
    enable_thinking: bool = False,
) -> list[str]:
    conversations = list(conversations)
    outputs: list[str] = []
    for start in range(0, len(conversations), batch_size):
        batch = conversations[start : start + batch_size]
        texts = [
            tokenizer.apply_chat_template(
                c, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
            for c in batch
        ]
        encoded = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_tokens = generated[:, encoded["input_ids"].shape[1] :]
        outputs.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    return outputs
