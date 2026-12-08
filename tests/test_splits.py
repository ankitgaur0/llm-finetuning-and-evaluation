import pytest

from llm_finetuning.data import assert_disjoint, group_split


def test_group_split_keeps_groups_whole():
    items = [(f"t{i % 10:02d}", i) for i in range(100)]
    train, heldout, keys = group_split(items, key=lambda x: x[0], heldout_fraction=0.2, seed=0)
    assert len(keys) == 2 and len(heldout) == 20 and len(train) == 80
    assert_disjoint(train, heldout, key=lambda x: x[0])


def test_group_split_is_seeded():
    items = [(f"t{i % 10:02d}", i) for i in range(100)]
    a = group_split(items, key=lambda x: x[0], heldout_fraction=0.3, seed=5)[2]
    b = group_split(items, key=lambda x: x[0], heldout_fraction=0.3, seed=5)[2]
    assert a == b


def test_group_split_guards():
    with pytest.raises(ValueError):
        group_split([("a", 1)], key=lambda x: x[0], heldout_fraction=0.5)
    with pytest.raises(ValueError):
        group_split([("a", 1), ("b", 2)], key=lambda x: x[0], heldout_fraction=1.0)
    with pytest.raises(AssertionError):
        assert_disjoint([("a", 1)], [("a", 2)], key=lambda x: x[0])
