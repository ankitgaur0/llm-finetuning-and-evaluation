"""Test reproducibility utilities."""

import numpy as np
import torch

from common.seed import set_seed


def test_set_seed_reproducibility():
    """Test that seed setting produces reproducible results."""
    set_seed(42)
    rand1 = np.random.rand(5)
    torch_rand1 = torch.rand(5)

    set_seed(42)
    rand2 = np.random.rand(5)
    torch_rand2 = torch.rand(5)

    assert np.allclose(rand1, rand2)
    assert torch.allclose(torch_rand1, torch_rand2)
