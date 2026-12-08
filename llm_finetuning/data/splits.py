"""Leakage-safe splitting: hold out whole groups (e.g. templates), never individual rows."""

import random
from collections.abc import Callable, Hashable, Iterable


def group_split[T](
    items: Iterable[T],
    key: Callable[[T], Hashable],
    heldout_fraction: float,
    seed: int = 42,
    min_heldout_groups: int = 1,
) -> tuple[list[T], list[T], set[Hashable]]:
    """Return (train, heldout, heldout_keys). Every key lands entirely on one side."""
    items = list(items)
    keys = sorted({key(item) for item in items}, key=repr)
    if len(keys) < 2:
        raise ValueError("group_split needs at least two groups")
    n_heldout = max(min_heldout_groups, round(len(keys) * heldout_fraction))
    if n_heldout >= len(keys):
        raise ValueError(f"heldout_fraction={heldout_fraction} leaves no training groups")
    rng = random.Random(seed)
    heldout_keys = set(rng.sample(keys, n_heldout))
    train = [item for item in items if key(item) not in heldout_keys]
    heldout = [item for item in items if key(item) in heldout_keys]
    return train, heldout, heldout_keys


def assert_disjoint[T](train: Iterable[T], heldout: Iterable[T], key: Callable[[T], Hashable]) -> None:
    overlap = {key(x) for x in train} & {key(x) for x in heldout}
    if overlap:
        raise AssertionError(f"group leakage between train and heldout: {sorted(map(repr, overlap))[:5]}")
