#!/usr/bin/env python3
"""为已有 RL/SFT checkpoint 补充 test 集三种解码指标，写回 test_metrics.json。"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from eval_checkpoint import load_actor
from train_rl import evaluate_greedy
from utils.data import TSPDataset, collate_tsp
from utils.eval_decode import evaluate_all_decodes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint-dir", type=str, required=True)
    p.add_argument("--problem", type=str, required=True)
    p.add_argument("--num-samples", type=int, default=128)
    p.add_argument("--beam-width", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_path = ckpt_dir / "best.pt"
    data_dir = ROOT / "dataset"

    test_ds = TSPDataset(args.problem, "test", data_dir, shuffle_cities=False)
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_tsp
    )
    ref_test_lens = np.load(data_dir / f"{args.problem}_test_ref_lengths.npy")

    model = load_actor(ckpt_path, device)
    greedy = evaluate_greedy(model, test_loader, device, ref_test_lens)
    decoding = evaluate_all_decodes(
        model,
        test_loader,
        device,
        ref_test_lens,
        num_samples=args.num_samples,
        beam_width=args.beam_width,
    )

    metrics_path = ckpt_dir / "test_metrics.json"
    existing = {}
    if metrics_path.is_file():
        with open(metrics_path) as f:
            existing = json.load(f)

    if "init" in existing:
        out = {
            "greedy": greedy,
            "decoding": decoding,
            "init": existing.get("init"),
            "algo": existing.get("algo"),
            "sft_checkpoint": existing.get("sft_checkpoint"),
        }
    else:
        out = {
            "teacher_forcing_greedy": existing.get("teacher_forcing_greedy", greedy),
            "decoding": decoding,
        }
        if "teacher_forcing_greedy" not in existing and "loss" in existing:
            out["teacher_forcing_greedy"] = {
                "loss": existing.get("loss"),
                "avg_tour_length": existing.get("avg_tour_length"),
                "optimality_gap_pct": existing.get("optimality_gap_pct"),
            }

    with open(metrics_path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
