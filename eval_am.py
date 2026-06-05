#!/usr/bin/env python3
"""评估 Attention Model checkpoint：greedy / sample×128 / beam×5。"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from models.attention_model import AttentionModel
from utils.data import TSPDataset, collate_tsp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--problem", default="tsp20", choices=["tsp20", "tsp50", "tsp100"])
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--num-samples", type=int, default=128)
    p.add_argument("--beam-width", type=int, default=5)
    args = p.parse_args()

    device = torch.device("cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    a = ckpt.get("args", {})
    model = AttentionModel(d_model=a.get("d_model", 128), n_heads=a.get("n_heads", 8),
                           n_encoder_layers=a.get("n_encoder_layers", 3),
                           d_ff=a.get("d_ff", 512),
                           tanh_clipping=a.get("tanh_clipping", 10.0)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    ds = TSPDataset(args.problem, args.split, ROOT / "dataset", shuffle_cities=False)
    loader = DataLoader(ds, batch_size=256, shuffle=False, collate_fn=collate_tsp)
    ref = np.load(ROOT / "dataset" / f"{args.problem}_{args.split}_ref_lengths.npy")

    out = {}
    for mode in ("greedy", "sample", "beam"):
        total, n = 0.0, 0
        for coords, _ in loader:
            coords = coords.to(device)
            if mode == "greedy":
                r = model.rollout(coords, greedy=True)
            elif mode == "sample":
                r = model.sample(coords, num_samples=args.num_samples)
            else:
                r = model.beam_search(coords, beam_width=args.beam_width)
            total += r["tour_length"].sum().item(); n += coords.size(0)
        avg = total / n
        out[mode] = {"avg_tour_length": avg,
                     "optimality_gap_pct": (avg - ref[:n].mean()) / ref[:n].mean() * 100.0}
    print(json.dumps({"problem": args.problem, "decoding": out}, indent=2))


if __name__ == "__main__":
    main()
