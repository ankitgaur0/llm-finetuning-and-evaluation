"""Reward registry for this project; `rewards.enabled` in the config drives ablations."""

from collections.abc import Callable

from common.config import get
from llm_finetuning.rewards import exact_match_reward, format_reward, length_penalty

REGISTRY: dict[str, Callable[[dict], Callable]] = {
    "numeric": lambda cfg: exact_match_reward(truth_key="truth", tolerance=get(cfg, "rewards.tolerance", 0.01)),
    "format": lambda cfg: format_reward(),
    "length": lambda cfg: length_penalty(max_chars=get(cfg, "rewards.length_max_chars", 2500)),
}


def build_rewards(cfg: dict) -> tuple[list[Callable], list[float]]:
    enabled = get(cfg, "rewards.enabled", list(REGISTRY))
    unknown = set(enabled) - set(REGISTRY)
    if unknown:
        raise ValueError(f"unknown rewards {sorted(unknown)}; known: {sorted(REGISTRY)}")
    weights = get(cfg, "rewards.weights", {})
    return [REGISTRY[name](cfg) for name in enabled], [float(weights.get(name, 1.0)) for name in enabled]
