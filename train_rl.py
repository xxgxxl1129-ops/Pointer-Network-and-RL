#!/usr/bin/env python3
"""
Pointer Network + RL fine-tuning（Bello et al., 2016）。

支持：
- 从 SFT checkpoint 初始化 actor（推荐）或随机初始化（对照）
- PPO（默认）或 REINFORCE + critic baseline
- 验证集 greedy 解码与相对参考解的 optimality gap
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.critic import TSPCritic
from models.pointer_network import PointerNetwork
from utils.data import TSPDataset, collate_tsp
from utils.eval_decode import evaluate_all_decodes


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model_kwargs(args, ckpt_args: Optional[dict] = None) -> dict:
    src = ckpt_args or {}
    return {
        "hidden_dim": src.get("hidden_dim", args.hidden_dim),
        "num_layers": src.get("num_layers", args.num_layers),
        "dropout": src.get("dropout", args.dropout),
        "tanh_clipping": src.get("tanh_clipping", args.tanh_clipping),
    }


def load_sft_checkpoint(
    path: Path, model: PointerNetwork, device: torch.device
) -> dict:
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    return ckpt.get("args", {})


@torch.no_grad()
def evaluate_greedy(
    model: PointerNetwork,
    loader: DataLoader,
    device: torch.device,
    ref_lengths: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    model.eval()
    total_len = 0.0
    n_samples = 0

    for coords, _ in loader:
        coords = coords.to(device)
        out = model(coords, ref_tour=None)
        total_len += out["tour_length"].sum().item()
        n_samples += coords.size(0)

    avg_len = total_len / max(n_samples, 1)
    gap = None
    if ref_lengths is not None and len(ref_lengths) >= n_samples:
        ref_mean = float(ref_lengths[:n_samples].mean())
        gap = (avg_len - ref_mean) / ref_mean * 100.0
    return {"avg_tour_length": avg_len, "optimality_gap_pct": gap}


def ppo_loss(
    log_probs_new: torch.Tensor,
    log_probs_old: torch.Tensor,
    advantage: torch.Tensor,
    clip_eps: float,
) -> torch.Tensor:
    """逐步 PPO clipped objective，advantage 为 [B]。"""
    adv = advantage.unsqueeze(1)
    ratio = torch.exp(log_probs_new - log_probs_old)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    return -torch.min(surr1, surr2).mean()


def reinforce_loss(
    log_prob_sum: torch.Tensor, advantage: torch.Tensor
) -> torch.Tensor:
    return -(advantage.detach() * log_prob_sum).mean()


def train_step_ppo(
    model: PointerNetwork,
    critic: TSPCritic,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    coords: torch.Tensor,
    args,
) -> Dict[str, float]:
    model.train()
    critic.train()

    with torch.no_grad():
        rollout = model.rollout(coords, temperature=args.temperature, greedy=False)
        old_log_probs = rollout["log_probs"]
        tour = rollout["tour"]
        tour_lengths = rollout["tour_length"]

    metrics_accum = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "entropy": 0.0,
        "avg_tour_length": tour_lengths.mean().item(),
        "avg_reward": (-tour_lengths).mean().item(),
    }

    for _ in range(args.ppo_epochs):
        actor_opt.zero_grad()
        critic_opt.zero_grad()

        pred_len = critic(coords)
        advantage = pred_len.detach() - tour_lengths.detach()

        eval_out = model.evaluate_log_probs(coords, tour)
        log_probs_new = eval_out["log_probs"]

        policy_loss = ppo_loss(
            log_probs_new, old_log_probs, advantage, args.ppo_clip
        )
        value_loss = F.mse_loss(pred_len, tour_lengths.detach())

        if args.entropy_coef > 0:
            entropy = -(torch.exp(log_probs_new) * log_probs_new).sum(dim=-1).mean()
            policy_loss = policy_loss - args.entropy_coef * entropy
            metrics_accum["entropy"] += entropy.item()
        else:
            entropy = torch.tensor(0.0)

        loss = policy_loss + args.value_coef * value_loss
        loss.backward()

        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), args.grad_clip)

        actor_opt.step()
        critic_opt.step()

        metrics_accum["policy_loss"] += policy_loss.item()
        metrics_accum["value_loss"] += value_loss.item()

    n_epochs = args.ppo_epochs
    metrics_accum["policy_loss"] /= n_epochs
    metrics_accum["value_loss"] /= n_epochs
    if args.entropy_coef > 0:
        metrics_accum["entropy"] /= n_epochs
    return metrics_accum


def train_step_reinforce(
    model: PointerNetwork,
    critic: TSPCritic,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    coords: torch.Tensor,
    args,
) -> Dict[str, float]:
    model.train()
    critic.train()

    actor_opt.zero_grad()
    critic_opt.zero_grad()

    rollout = model.rollout(coords, temperature=args.temperature, greedy=False)
    tour_lengths = rollout["tour_length"]
    log_prob_sum = rollout["log_prob_sum"]

    pred_len = critic(coords)
    advantage = pred_len.detach() - tour_lengths.detach()

    policy_loss = reinforce_loss(log_prob_sum, advantage)
    value_loss = F.mse_loss(pred_len, tour_lengths.detach())
    loss = policy_loss + args.value_coef * value_loss
    loss.backward()

    if args.grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        torch.nn.utils.clip_grad_norm_(critic.parameters(), args.grad_clip)

    actor_opt.step()
    critic_opt.step()

    return {
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "avg_tour_length": tour_lengths.mean().item(),
        "avg_reward": (-tour_lengths).mean().item(),
        "entropy": 0.0,
    }


def train(args):
    set_seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    print(f"device: {device}, algo: {args.algo}, init: {args.init}")

    data_dir = Path(args.data_dir) if args.data_dir else ROOT / "dataset"
    train_ds = TSPDataset(
        args.problem, "train", data_dir, shuffle_cities=args.shuffle_cities
    )
    val_ds = TSPDataset(args.problem, "val", data_dir, shuffle_cities=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_tsp,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_tsp,
        pin_memory=device.type == "cuda",
    )

    ref_val_lens = np.load(data_dir / f"{args.problem}_val_ref_lengths.npy")

    ckpt_args = {}
    if args.init == "sft":
        if not args.sft_checkpoint:
            raise ValueError("--init sft 需要指定 --sft-checkpoint")
        sft_path = Path(args.sft_checkpoint)
        if not sft_path.is_file():
            raise FileNotFoundError(f"SFT checkpoint not found: {sft_path}")
        ckpt_args = torch.load(sft_path, map_location="cpu").get("args", {})
        print(f"will load SFT checkpoint: {sft_path}")
    elif args.init != "scratch":
        raise ValueError(f"unknown init mode: {args.init}")

    model_kw = build_model_kwargs(args, ckpt_args)
    model = PointerNetwork(**model_kw).to(device)

    if args.init == "sft":
        load_sft_checkpoint(Path(args.sft_checkpoint), model, device)
    else:
        print("actor initialized from scratch (RL from scratch)")

    critic = TSPCritic(
        hidden_dim=model_kw["hidden_dim"],
        num_layers=model_kw["num_layers"],
        dropout=model_kw["dropout"],
    ).to(device)

    actor_opt = torch.optim.Adam(model.parameters(), lr=args.actor_lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.critic_lr)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    step_fn = train_step_ppo if args.algo == "ppo" else train_step_reinforce

    best_val_len = float("inf")
    history = []

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        epoch_metrics = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "avg_tour_length": 0.0,
            "avg_reward": 0.0,
            "entropy": 0.0,
        }
        n_batches = 0

        for coords, _ in train_loader:
            coords = coords.to(device)
            batch_metrics = step_fn(
                model, critic, actor_opt, critic_opt, coords, args
            )
            for k in epoch_metrics:
                if k in batch_metrics:
                    epoch_metrics[k] += batch_metrics[k]
            n_batches += 1
            global_step += 1

        for k in epoch_metrics:
            epoch_metrics[k] /= max(n_batches, 1)

        val_metrics = evaluate_greedy(model, val_loader, device, ref_val_lens)

        row = {
            "epoch": epoch,
            "global_step": global_step,
            **{f"train_{k}": v for k, v in epoch_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
            "actor_lr": actor_opt.param_groups[0]["lr"],
            "critic_lr": critic_opt.param_groups[0]["lr"],
        }
        history.append(row)

        gap_str = (
            f", gap={val_metrics['optimality_gap_pct']:.2f}%"
            if val_metrics["optimality_gap_pct"] is not None
            else ""
        )
        print(
            f"epoch {epoch:03d} | train_len={epoch_metrics['avg_tour_length']:.4f} "
            f"| train_reward={epoch_metrics['avg_reward']:.4f} "
            f"| policy_loss={epoch_metrics['policy_loss']:.4f} "
            f"| val_len={val_metrics['avg_tour_length']:.4f}{gap_str}"
        )

        if val_metrics["avg_tour_length"] < best_val_len:
            best_val_len = val_metrics["avg_tour_length"]
            ckpt = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "critic_state": critic.state_dict(),
                "actor_optimizer_state": actor_opt.state_dict(),
                "critic_optimizer_state": critic_opt.state_dict(),
                "args": vars(args),
                "best_val_len": best_val_len,
                "sft_checkpoint": args.sft_checkpoint,
            }
            torch.save(ckpt, save_dir / "best.pt")
            print(f"  -> saved best RL checkpoint (val_len={best_val_len:.4f})")

    with open(save_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    test_ds = TSPDataset(args.problem, "test", data_dir, shuffle_cities=False)
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_tsp,
    )
    ref_test_lens = np.load(data_dir / f"{args.problem}_test_ref_lengths.npy")

    ckpt = torch.load(save_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    test_greedy = evaluate_greedy(model, test_loader, device, ref_test_lens)
    test_decode = evaluate_all_decodes(
        model,
        test_loader,
        device,
        ref_test_lens,
        num_samples=args.test_num_samples,
        beam_width=args.test_beam_width,
    )
    test_metrics = {
        "greedy": test_greedy,
        "decoding": test_decode,
        "init": args.init,
        "algo": args.algo,
        "sft_checkpoint": args.sft_checkpoint,
    }
    print("test:", test_metrics)
    with open(save_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)


def parse_args():
    p = argparse.ArgumentParser(description="Pointer Network RL fine-tuning on TSP")
    p.add_argument("--problem", type=str, default="tsp20", choices=["tsp20", "tsp50", "tsp100"])
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--save-dir", type=str, default="checkpoints/rl_tsp20_from_sft")
    p.add_argument(
        "--init",
        type=str,
        default="sft",
        choices=["sft", "scratch"],
        help="sft: 从 SFT checkpoint 初始化; scratch: 随机初始化对照",
    )
    p.add_argument(
        "--sft-checkpoint",
        type=str,
        default="checkpoints/sft_tsp20/best.pt",
        help="SFT best.pt 路径（init=sft 时必填）",
    )
    p.add_argument("--algo", type=str, default="ppo", choices=["ppo", "reinforce"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--actor-lr", type=float, default=1e-4)
    p.add_argument("--critic-lr", type=float, default=1e-3)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--num-layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--tanh-clipping", type=float, default=10.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--ppo-clip", type=float, default=0.2)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--entropy-coef", type=float, default=1e-3)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--shuffle-cities", action="store_true", default=True)
    p.add_argument("--no-shuffle-cities", action="store_false", dest="shuffle_cities")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--test-num-samples", type=int, default=128)
    p.add_argument("--test-beam-width", type=int, default=5)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
