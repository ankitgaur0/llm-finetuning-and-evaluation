"""Verifiable numeric reward: the tagged final answer must match ground truth to the cent."""

import re
from collections.abc import Callable

ANSWER_RE = re.compile(r"<answer>\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?|-?\.\d+)\s*</answer>", re.IGNORECASE)


def completion_text(completion) -> str:
    if isinstance(completion, list):
        return completion[-1]["content"] if completion else ""
    return completion


def parse_answer(text: str) -> float | None:
    """Strict: exactly one well-formed answer tag, otherwise None (reward-hacking guard)."""
    matches = ANSWER_RE.findall(text or "")
    if len(matches) != 1:
        return None
    try:
        return float(matches[0].replace(",", ""))
    except ValueError:
        return None


def exact_match_reward(truth_key: str = "truth", tolerance: float = 0.01) -> Callable:
    def numeric_exact(completions, **kwargs) -> list[float]:
        truths = kwargs[truth_key]
        rewards = []
        for completion, truth in zip(completions, truths, strict=True):
            value = parse_answer(completion_text(completion))
            hit = value is not None and abs(value - float(truth)) <= tolerance + 1e-9
            rewards.append(1.0 if hit else 0.0)
        return rewards

    return numeric_exact
