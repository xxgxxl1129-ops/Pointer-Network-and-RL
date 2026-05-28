#!/usr/bin/env python3
"""RL 组件单元测试：rollout、evaluate_log_probs、critic、PPO loss。"""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.critic import TSPCritic
from models.pointer_network import PointerNetwork
from train_rl import ppo_loss, reinforce_loss, train_step_ppo


def test_rollout_grad():
    model = PointerNetwork(hidden_dim=32)
    coords = torch.rand(2, 8, 2, requires_grad=False)
    out = model.rollout(coords, temperature=1.0, greedy=False)
    loss = out["log_prob_sum"].sum()
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())


def test_evaluate_matches_rollout_tour():
    torch.manual_seed(0)
    model = PointerNetwork(hidden_dim=32)
    coords = torch.rand(2, 6, 2)
    out = model.rollout(coords, greedy=True)
    eval_out = model.evaluate_log_probs(coords, out["tour"])
    assert torch.allclose(
        eval_out["log_prob_sum"], out["log_prob_sum"], atol=1e-5
    )


def test_critic_forward():
    critic = TSPCritic(hidden_dim=32)
    coords = torch.rand(4, 10, 2)
    v = critic(coords)
    assert v.shape == (4,)
    assert torch.isfinite(v).all()


def test_ppo_loss_finite():
    lp_new = torch.randn(3, 5)
    lp_old = lp_new.detach() + 0.1 * torch.randn(3, 5)
    adv = torch.randn(3)
    loss = ppo_loss(lp_new, lp_old, adv, clip_eps=0.2)
    assert torch.isfinite(loss)


def test_train_step_smoke():
    model = PointerNetwork(hidden_dim=32)
    critic = TSPCritic(hidden_dim=32)
    actor_opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)

    class Args:
        algo = "ppo"
        temperature = 1.0
        ppo_epochs = 2
        ppo_clip = 0.2
        value_coef = 0.5
        entropy_coef = 1e-3
        grad_clip = 1.0

    coords = torch.rand(4, 8, 2)
    metrics = train_step_ppo(model, critic, actor_opt, critic_opt, coords, Args())
    assert metrics["policy_loss"] == metrics["policy_loss"]  # not nan
    assert metrics["avg_tour_length"] > 0


if __name__ == "__main__":
    test_rollout_grad()
    test_evaluate_matches_rollout_tour()
    test_critic_forward()
    test_ppo_loss_finite()
    test_train_step_smoke()
    print("all RL tests passed")
