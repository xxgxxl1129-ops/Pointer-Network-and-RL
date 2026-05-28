#!/usr/bin/env python3
"""Pointer Network 单元测试：mask、合法 tour、前向传播。"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.pointer_network import PointerNetwork
from utils.tsp import canonicalize_tour, is_valid_tour, tour_length_from_coords


def test_mask_no_repeat():
    torch.manual_seed(0)
    model = PointerNetwork(hidden_dim=32, num_layers=1)
    coords = torch.rand(4, 10, 2)
    out = model(coords, ref_tour=None)
    tour = out["tour"]
    assert is_valid_tour(tour, 10), f"invalid tour: {tour}"


def test_teacher_forcing_loss():
    model = PointerNetwork(hidden_dim=32)
    coords = torch.rand(2, 8, 2)
    ref = torch.stack(
        [torch.randperm(8) for _ in range(2)]
    )
    out = model(coords, ref_tour=ref)
    assert out["loss"].ndim == 0
    assert torch.isfinite(out["loss"])


def test_tour_length():
    coords = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]])
    tour = torch.tensor([[0, 1, 2, 3]])
    length = tour_length_from_coords(coords, tour)
    expected = 4.0
    assert abs(length.item() - expected) < 1e-4


def test_canonicalize_tour():
    tour = np.array([3, 1, 4, 0, 2], dtype=np.int64)
    canon = canonicalize_tour(tour)
    assert canon[0] == 0
    assert len(canon) == len(tour)
    assert set(canon.tolist()) == set(tour.tolist())
    rev = canonicalize_tour(tour[::-1])
    assert rev.tolist() == canon.tolist()


def test_beam_search_valid():
    torch.manual_seed(1)
    model = PointerNetwork(hidden_dim=32, num_layers=1)
    coords = torch.rand(2, 8, 2)
    out = model.beam_search(coords, beam_width=3)
    assert is_valid_tour(out["tour"], 8)
    assert out["tour_length"].shape == (2,)


def test_sample_returns_valid_tours():
    torch.manual_seed(2)
    model = PointerNetwork(hidden_dim=32)
    coords = torch.rand(4, 10, 2)
    out = model.sample(coords, num_samples=8)
    assert is_valid_tour(out["tour"], 10)
    assert torch.isfinite(out["tour_length"]).all()


if __name__ == "__main__":
    test_mask_no_repeat()
    test_teacher_forcing_loss()
    test_tour_length()
    test_canonicalize_tour()
    test_beam_search_valid()
    test_sample_returns_valid_tours()
    print("all tests passed")
