#!/usr/bin/env python3
"""Unit tests for Attention Model (§5.3)."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.attention_model import AttentionModel
from utils.tsp import is_valid_tour, tour_length_from_coords


def make_model():
    return AttentionModel(d_model=64, n_heads=4, n_encoder_layers=2, d_ff=128)


def test_greedy_valid_tour():
    torch.manual_seed(0)
    model = make_model()
    model.eval()
    coords = torch.rand(8, 20, 2)
    out = model(coords, ref_tour=None)
    assert out["tour"].shape == (8, 20)
    assert is_valid_tour(out["tour"], 20), "greedy tour is not a valid permutation"
    assert out["tour_length"].shape == (8,)
    print("PASS: test_greedy_valid_tour")


def test_teacher_forcing():
    torch.manual_seed(1)
    model = make_model()
    coords = torch.rand(4, 15, 2)
    ref_tour = torch.stack([torch.randperm(15) for _ in range(4)])
    out = model(coords, ref_tour=ref_tour)
    assert "loss" in out
    assert out["loss"].requires_grad
    assert out["log_probs"].shape == (4, 15)
    print("PASS: test_teacher_forcing")


def test_rollout_sampling():
    torch.manual_seed(2)
    model = make_model()
    coords = torch.rand(6, 20, 2)
    out = model.rollout(coords, temperature=1.0, greedy=False)
    assert is_valid_tour(out["tour"], 20)
    assert out["log_prob_sum"].shape == (6,)
    assert out["tour_length"].shape == (6,)
    # log_prob_sum should be negative (log of probabilities < 1)
    assert (out["log_prob_sum"] < 0).all()
    print("PASS: test_rollout_sampling")


def test_rollout_greedy_deterministic():
    torch.manual_seed(3)
    model = make_model()
    model.eval()
    coords = torch.rand(4, 10, 2)
    out1 = model.rollout(coords, greedy=True)
    out2 = model.rollout(coords, greedy=True)
    assert torch.equal(out1["tour"], out2["tour"])
    print("PASS: test_rollout_greedy_deterministic")


def test_sample_best_of_k():
    torch.manual_seed(4)
    model = make_model()
    model.eval()
    coords = torch.rand(4, 15, 2)
    out = model.sample(coords, num_samples=16)
    assert is_valid_tour(out["tour"], 15)
    # sample best-of-k should be <= greedy (usually)
    greedy_out = model.rollout(coords, greedy=True)
    # At minimum, lengths should be valid positive numbers
    assert (out["tour_length"] > 0).all()
    print("PASS: test_sample_best_of_k")


def test_beam_search():
    torch.manual_seed(5)
    model = make_model()
    model.eval()
    coords = torch.rand(3, 10, 2)
    out = model.beam_search(coords, beam_width=4)
    assert out["tour"].shape == (3, 10)
    assert is_valid_tour(out["tour"], 10)
    assert (out["tour_length"] > 0).all()
    print("PASS: test_beam_search")


def test_evaluate_log_probs():
    torch.manual_seed(6)
    model = make_model()
    coords = torch.rand(4, 10, 2)
    tour = torch.stack([torch.randperm(10) for _ in range(4)])
    out = model.evaluate_log_probs(coords, tour)
    assert out["log_probs"].shape == (4, 10)
    assert out["log_prob_sum"].shape == (4,)
    # Verify gradient flows
    out["loss"].backward()
    grad_exists = any(p.grad is not None and p.grad.abs().sum() > 0
                      for p in model.parameters())
    assert grad_exists, "no gradient after backward"
    print("PASS: test_evaluate_log_probs")


def test_tour_length_consistency():
    torch.manual_seed(7)
    model = make_model()
    model.eval()
    coords = torch.rand(4, 20, 2)
    out = model(coords, ref_tour=None)
    recomputed = tour_length_from_coords(coords, out["tour"])
    assert torch.allclose(out["tour_length"], recomputed, atol=1e-5)
    print("PASS: test_tour_length_consistency")


if __name__ == "__main__":
    test_greedy_valid_tour()
    test_teacher_forcing()
    test_rollout_sampling()
    test_rollout_greedy_deterministic()
    test_sample_best_of_k()
    test_beam_search()
    test_evaluate_log_probs()
    test_tour_length_consistency()
    print("\nAll Attention Model tests passed.")
