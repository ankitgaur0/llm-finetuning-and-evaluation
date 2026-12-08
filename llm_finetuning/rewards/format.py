"""Helper rewards: parseable output and a soft cap on rambling."""

from collections.abc import Callable

from llm_finetuning.rewards.numeric import completion_text, parse_answer


def format_reward() -> Callable:
    def format_valid(completions, **kwargs) -> list[float]:
        return [1.0 if parse_answer(completion_text(c)) is not None else 0.0 for c in completions]

    return format_valid


def length_penalty(max_chars: int = 2000, penalty: float = -0.5) -> Callable:
    def length_penalty_fn(completions, **kwargs) -> list[float]:
        return [penalty if len(completion_text(c)) > max_chars else 0.0 for c in completions]

    length_penalty_fn.__name__ = "length_penalty"
    return length_penalty_fn
