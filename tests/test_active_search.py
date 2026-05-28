#!/usr/bin/env python3
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from active_search import active_search_one
from models.pointer_network import PointerNetwork


def test_active_search_improves_or_equal():
    torch.manual_seed(0)
    model = PointerNetwork(hidden_dim=32)
    base = {k: v.clone() for k, v in model.state_dict().items()}
    coords = torch.rand(1, 8, 2)
    res = active_search_one(
        model, coords, base, n_steps=5, samples_per_step=4, lr=1e-3, temperature=1.0, grad_clip=1.0
    )
    assert res["active_search_length"] <= res["greedy_length"] + 1e-4


if __name__ == "__main__":
    test_active_search_improves_or_equal()
    print("active search test passed")
