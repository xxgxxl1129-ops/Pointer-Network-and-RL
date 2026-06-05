#!/usr/bin/env python3
"""
Attention Model training with REINFORCE + Greedy Rollout Baseline (Kool et al., 2019).

Baseline strategy: a frozen copy of the model decodes greedily. If the current model
significantly outperforms the baseline on validation (paired t-test, p < 0.05),
the baseline is updated to the current model's parameters.
"""

import argparse
import copy
import json
import random
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from scipy import stats
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.attention_model import AttentionModel
from utils.data import TSPDataset, collate_tsp
from utils.tsp import tour_length_from_coords


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


PROBLEM_SIZES = {"tsp20": 20, "tsp50": 50, "tsp100": 100}


def online_batches(n_cities: int, batch_size: int, n_batches: int,
                   device: torch.device):
    """Generate fresh random uniform TSP instances on-the-fly (paper recipe)."""
    for _ in range(n_batches):
        coords = torch.rand(batch_size, n_cities, 2, device=device)
        yield coords


@torch.no_grad()
def greedy_rollout(model: AttentionModel, coords: torch.Tensor) -> torch.Tensor:
    """Greedy decode, returns tour lengths [B]."""
    model.eval()
    return model.rollout(coords, greedy=True)["tour_length"]


@torch.no_grad()
def validate(model: AttentionModel, loader: DataLoader, device: torch.device,
             ref_lengths: Optional[np.ndarray] = None) -> Dict[str, float]:
    model.eval()
    total_len, n = 0.0, 0
    for coords_b, _ in loader:
        coords_b = coords_b.to(device)
        lengths = model.rollout(coords_b, greedy=True)["tour_length"]
        total_len += lengths.sum().item()
        n += coords_b.size(0)
    avg_len = total_len / max(n, 1)
    gap = None
    if ref_lengths is not None and len(ref_lengths) >= n:
        ref_mean = float(ref_lengths[:n].mean())
        gap = (avg_len - ref_mean) / ref_mean * 100.0
    return {"avg_tour_length": avg_len, "optimality_gap_pct": gap}


def should_update_baseline(model: AttentionModel, baseline_model: AttentionModel,
                           loader: DataLoader, device: torch.device,
                           alpha: float = 0.05) -> bool:
    """Paired t-test: is current model significantly better than baseline?"""
    model.eval()
    baseline_model.eval()
    model_lengths, bl_lengths = [], []
    for coords_b, _ in loader:
        coords_b = coords_b.to(device)
        ml = model.rollout(coords_b, greedy=True)["tour_length"]
        bl = baseline_model.rollout(coords_b, greedy=True)["tour_length"]
        model_lengths.append(ml.cpu())
        bl_lengths.append(bl.cpu())
    model_lengths = torch.cat(model_lengths).numpy()
    bl_lengths = torch.cat(bl_lengths).numpy()
    # one-sided: model < baseline means improvement
    _, p_value = stats.ttest_rel(model_lengths, bl_lengths)
    return float(model_lengths.mean()) < float(bl_lengths.mean()) and p_value < alpha


def train_batch(model: AttentionModel, baseline_model: AttentionModel,
                optimizer: torch.optim.Optimizer, coords: torch.Tensor,
                grad_clip: float) -> Dict[str, float]:
    model.train()
    baseline_model.eval()

    # Sample from current policy
    rollout_out = model.rollout(coords, temperature=1.0, greedy=False)
    tour_lengths = rollout_out["tour_length"]
    log_prob_sum = rollout_out["log_prob_sum"]

    # Baseline: greedy from frozen model
    with torch.no_grad():
        bl_lengths = baseline_model.rollout(coords, greedy=True)["tour_length"]

    # REINFORCE loss
    advantage = tour_lengths.detach() - bl_lengths
    loss = (advantage * log_prob_sum).mean()

    optimizer.zero_grad()
    loss.backward()
    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()

    return {
        "loss": loss.item(),
        "avg_tour_length": tour_lengths.mean().item(),
        "avg_baseline": bl_lengths.mean().item(),
    }


def evaluate_all_decodes_am(model: AttentionModel, loader: DataLoader,
                            device: torch.device, ref_lengths: Optional[np.ndarray],
                            num_samples: int, beam_width: int) -> Dict[str, dict]:
    model.eval()
    results = {}
    for mode in ("greedy", "sample", "beam"):
        total_len, n = 0.0, 0
        for coords_b, _ in loader:
            coords_b = coords_b.to(device)
            if mode == "greedy":
                out = model.rollout(coords_b, greedy=True)
            elif mode == "sample":
                out = model.sample(coords_b, num_samples=num_samples)
            else:
                out = model.beam_search(coords_b, beam_width=beam_width)
            total_len += out["tour_length"].sum().item()
            n += coords_b.size(0)
        avg_len = total_len / max(n, 1)
        gap = None
        if ref_lengths is not None and len(ref_lengths) >= n:
            ref_mean = float(ref_lengths[:n].mean())
            gap = (avg_len - ref_mean) / ref_mean * 100.0
        results[mode] = {
            "avg_tour_length": avg_len,
            "optimality_gap_pct": gap,
            "num_samples": num_samples if mode == "sample" else None,
            "beam_width": beam_width if mode == "beam" else None,
        }
    return results


def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"device: {device}")

    data_dir = Path(args.data_dir) if args.data_dir else ROOT / "dataset"
    n_cities = PROBLEM_SIZES[args.problem]
    val_ds = TSPDataset(args.problem, "val", data_dir, shuffle_cities=False)
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_tsp,
        pin_memory=device.type == "cuda",
    )

    if args.online_data:
        train_loader = None
        n_train_batches = args.online_batches_per_epoch
        print(f"using on-the-fly data: {n_train_batches} batches/epoch "
              f"× {args.batch_size} = {n_train_batches * args.batch_size} fresh instances/epoch")
    else:
        train_ds = TSPDataset(args.problem, "train", data_dir, shuffle_cities=False)
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, collate_fn=collate_tsp,
            pin_memory=device.type == "cuda",
        )
        n_train_batches = len(train_loader)
        print(f"using fixed dataset: {len(train_ds)} instances, {n_train_batches} batches/epoch")

    ref_val_lens = np.load(data_dir / f"{args.problem}_val_ref_lengths.npy")

    model_kw = dict(
        d_model=args.d_model, n_heads=args.n_heads,
        n_encoder_layers=args.n_encoder_layers, d_ff=args.d_ff,
        tanh_clipping=args.tanh_clipping,
    )
    model = AttentionModel(**model_kw).to(device)
    baseline_model = copy.deepcopy(model).to(device)
    for p in baseline_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda ep: args.lr_decay ** ep
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Warmup baseline: use exponential moving average for first epoch
    # (paper trick — random init makes greedy baseline noisy at start)
    warmup_bl = None
    warmup_beta = args.warmup_beta

    best_val_len = float("inf")
    history = []
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        epoch_metrics = {"loss": 0.0, "avg_tour_length": 0.0, "avg_baseline": 0.0}
        n_batches = 0

        if args.online_data:
            batch_iter = online_batches(n_cities, args.batch_size,
                                        args.online_batches_per_epoch, device)
        else:
            batch_iter = (c.to(device) for c, _ in train_loader)

        for coords in batch_iter:

            if epoch <= args.warmup_epochs:
                # Exponential moving average baseline during warmup
                model.train()
                rollout_out = model.rollout(coords, temperature=1.0, greedy=False)
                tour_lengths = rollout_out["tour_length"]
                log_prob_sum = rollout_out["log_prob_sum"]

                cur_mean = tour_lengths.mean().detach().item()
                if warmup_bl is None:
                    warmup_bl = cur_mean
                else:
                    warmup_bl = warmup_beta * warmup_bl + (1 - warmup_beta) * cur_mean

                advantage = tour_lengths.detach() - warmup_bl
                loss = (advantage * log_prob_sum).mean()

                optimizer.zero_grad()
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

                bm = {"loss": loss.item(),
                      "avg_tour_length": tour_lengths.mean().item(),
                      "avg_baseline": warmup_bl}
            else:
                bm = train_batch(model, baseline_model, optimizer, coords, args.grad_clip)

            for k in epoch_metrics:
                epoch_metrics[k] += bm[k]
            n_batches += 1
            global_step += 1

        for k in epoch_metrics:
            epoch_metrics[k] /= max(n_batches, 1)

        val_metrics = validate(model, val_loader, device, ref_val_lens)
        scheduler.step()

        # Update baseline (after warmup)
        baseline_updated = False
        if epoch >= args.warmup_epochs:
            if epoch == args.warmup_epochs:
                # End of warmup: initialize baseline_model = current model
                baseline_model.load_state_dict(model.state_dict())
                baseline_updated = True
                print(f"  -> baseline initialized from current model after warmup")
            elif should_update_baseline(model, baseline_model, val_loader, device,
                                        alpha=args.bl_alpha):
                baseline_model.load_state_dict(model.state_dict())
                baseline_updated = True
                print(f"  -> baseline updated (current model significantly better)")

        row = {
            "epoch": epoch, "global_step": global_step,
            **{f"train_{k}": v for k, v in epoch_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
            "lr": optimizer.param_groups[0]["lr"],
            "baseline_updated": baseline_updated,
        }
        history.append(row)

        gap_str = (f", gap={val_metrics['optimality_gap_pct']:.2f}%"
                   if val_metrics['optimality_gap_pct'] is not None else "")
        print(f"epoch {epoch:03d} | train_len={epoch_metrics['avg_tour_length']:.4f} "
              f"| baseline={epoch_metrics['avg_baseline']:.4f} "
              f"| loss={epoch_metrics['loss']:.4f} "
              f"| val_len={val_metrics['avg_tour_length']:.4f}{gap_str}")

        if val_metrics["avg_tour_length"] < best_val_len:
            best_val_len = val_metrics["avg_tour_length"]
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "baseline_state": baseline_model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "args": vars(args),
                "best_val_len": best_val_len,
            }, save_dir / "best.pt")
            print(f"  -> saved best AM checkpoint (val_len={best_val_len:.4f})")

    with open(save_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    # Final test
    test_ds = TSPDataset(args.problem, "test", data_dir, shuffle_cities=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=collate_tsp)
    ref_test_lens = np.load(data_dir / f"{args.problem}_test_ref_lengths.npy")

    ckpt = torch.load(save_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    test_decode = evaluate_all_decodes_am(
        model, test_loader, device, ref_test_lens,
        num_samples=args.test_num_samples, beam_width=args.test_beam_width,
    )
    test_metrics = {"decoding": test_decode, "model": "attention_model"}
    print("test:", test_metrics)
    with open(save_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)


def parse_args():
    p = argparse.ArgumentParser(description="Attention Model training on TSP")
    p.add_argument("--problem", type=str, default="tsp20",
                   choices=["tsp20", "tsp50", "tsp100"])
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--save-dir", type=str, default="checkpoints/am_tsp20_online")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-decay", type=float, default=0.99)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--n-encoder-layers", type=int, default=3)
    p.add_argument("--d-ff", type=int, default=512)
    p.add_argument("--tanh-clipping", type=float, default=10.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-epochs", type=int, default=1,
                   help="epochs using EMA baseline before switching to greedy rollout baseline")
    p.add_argument("--warmup-beta", type=float, default=0.8)
    p.add_argument("--bl-alpha", type=float, default=0.05,
                   help="t-test significance level for baseline update")
    p.add_argument("--online-data", action="store_true",
                   help="generate fresh random TSP instances each batch (paper recipe)")
    p.add_argument("--online-batches-per-epoch", type=int, default=500,
                   help="batches per epoch when --online-data is set")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--test-num-samples", type=int, default=128)
    p.add_argument("--test-beam-width", type=int, default=5)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
