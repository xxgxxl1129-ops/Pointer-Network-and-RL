#!/usr/bin/env python3
"""Pointer Network 监督微调（SFT），使用参考 tour 做交叉熵训练。"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.pointer_network import PointerNetwork
from utils.data import TSPDataset, collate_tsp
from utils.eval_decode import evaluate_all_decodes


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device, ref_lengths=None):
    model.eval()
    total_loss = 0.0
    total_len = 0.0
    n_batches = 0
    offset = 0

    for coords, ref_tour in loader:
        coords = coords.to(device)
        ref_tour = ref_tour.to(device)
        bsz = coords.size(0)

        out_tf = model(coords, ref_tour=ref_tour)
        out_dec = model(coords, ref_tour=None)

        total_loss += out_tf["loss"].item()
        total_len += out_dec["tour_length"].sum().item()
        n_batches += 1
        offset += bsz

    avg_loss = total_loss / max(n_batches, 1)
    avg_len = total_len / max(offset, 1)
    gap = None
    if ref_lengths is not None and len(ref_lengths) >= offset:
        ref_mean = float(ref_lengths[:offset].mean())
        gap = (avg_len - ref_mean) / ref_mean * 100.0
    return {"loss": avg_loss, "avg_tour_length": avg_len, "optimality_gap_pct": gap}


def train(args):
    set_seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    print(f"device: {device}")

    train_ds = TSPDataset(
        args.problem, "train", args.data_dir, shuffle_cities=args.shuffle_cities
    )
    val_ds = TSPDataset(args.problem, "val", args.data_dir, shuffle_cities=False)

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

    ref_val_lens = np.load(
        Path(args.data_dir or ROOT / "dataset") / f"{args.problem}_val_ref_lengths.npy"
    )

    model = PointerNetwork(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        tanh_clipping=args.tanh_clipping,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_val_len = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        n_batches = 0

        for coords, ref_tour in train_loader:
            coords = coords.to(device)
            ref_tour = ref_tour.to(device)

            optimizer.zero_grad()
            out = model(coords, ref_tour=ref_tour)
            loss = out["loss"]
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            train_loss += loss.item()
            n_batches += 1

        train_metrics = {
            "loss": train_loss / max(n_batches, 1),
        }
        val_metrics = evaluate(model, val_loader, device, ref_val_lens)
        scheduler.step(val_metrics["avg_tour_length"])

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            **{f"val_{k}": v for k, v in val_metrics.items()},
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        gap_str = (
            f", gap={val_metrics['optimality_gap_pct']:.2f}%"
            if val_metrics["optimality_gap_pct"] is not None
            else ""
        )
        print(
            f"epoch {epoch:03d} | train_loss={train_metrics['loss']:.4f} "
            f"| val_loss={val_metrics['loss']:.4f} "
            f"| val_len={val_metrics['avg_tour_length']:.4f}{gap_str}"
        )

        if val_metrics["avg_tour_length"] < best_val_len:
            best_val_len = val_metrics["avg_tour_length"]
            ckpt = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "args": vars(args),
                "best_val_len": best_val_len,
            }
            torch.save(ckpt, save_dir / "best.pt")
            print(f"  -> saved best checkpoint (val_len={best_val_len:.4f})")

    with open(save_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    # 测试集评估
    test_ds = TSPDataset(args.problem, "test", args.data_dir, shuffle_cities=False)
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_tsp,
    )
    ref_test_lens = np.load(
        Path(args.data_dir or ROOT / "dataset") / f"{args.problem}_test_ref_lengths.npy"
    )
    ckpt = torch.load(save_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])

    test_metrics = evaluate(model, test_loader, device, ref_test_lens)
    print("test (teacher forcing + greedy):", test_metrics)

    decode_metrics = evaluate_all_decodes(
        model,
        test_loader,
        device,
        ref_test_lens,
        num_samples=args.test_num_samples,
        beam_width=args.test_beam_width,
    )
    print("test decoding comparison:", decode_metrics)

    full_test = {"teacher_forcing_greedy": test_metrics, "decoding": decode_metrics}
    with open(save_dir / "test_metrics.json", "w") as f:
        json.dump(full_test, f, indent=2)


def parse_args():
    p = argparse.ArgumentParser(description="Pointer Network SFT on TSP")
    p.add_argument("--problem", type=str, default="tsp20", choices=["tsp20", "tsp50", "tsp100"])
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--save-dir", type=str, default="checkpoints/sft_tsp20")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--num-layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--tanh-clipping", type=float, default=10.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--shuffle-cities", action="store_true", default=True)
    p.add_argument("--no-shuffle-cities", action="store_false", dest="shuffle_cities")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--test-num-samples", type=int, default=128, help="测试集 sample 解码采样次数")
    p.add_argument("--test-beam-width", type=int, default=5, help="测试集 beam search 宽度")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
