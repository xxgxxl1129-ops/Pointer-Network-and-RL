#!/usr/bin/env python3
"""评估 SFT / RL checkpoint：支持 greedy、sampling、beam search 及三种策略对比。"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from models.pointer_network import PointerNetwork
from train_rl import build_model_kwargs
from utils.data import TSPDataset, collate_tsp
from utils.eval_decode import evaluate_all_decodes, evaluate_decode


def load_actor(checkpoint: Path, device: torch.device) -> PointerNetwork:
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    args_ns = argparse.Namespace(
        hidden_dim=128, num_layers=1, dropout=0.0, tanh_clipping=10.0
    )
    model_kw = build_model_kwargs(args_ns, ckpt.get("args", {}))
    model = PointerNetwork(**model_kw).to(device)
    model.load_state_dict(ckpt["model_state"])
    return model


def main():
    p = argparse.ArgumentParser(description="Evaluate Pointer Network checkpoint")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--problem", type=str, default="tsp20", choices=["tsp20", "tsp50", "tsp100"])
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument(
        "--decode",
        type=str,
        default="greedy",
        choices=["greedy", "sample", "beam", "all"],
        help="greedy | sample | beam | all（三种策略对比）",
    )
    p.add_argument("--num-samples", type=int, default=128, help="sample 解码时的采样次数")
    p.add_argument("--beam-width", type=int, default=5, help="beam search 宽度")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--output", type=str, default=None, help="将结果写入 JSON 文件")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    data_dir = Path(args.data_dir) if args.data_dir else ROOT / "dataset"

    ds = TSPDataset(args.problem, args.split, data_dir, shuffle_cities=False)
    loader = DataLoader(ds, batch_size=args.batch_size, collate_fn=collate_tsp)
    ref_lens = np.load(data_dir / f"{args.problem}_{args.split}_ref_lengths.npy")

    model = load_actor(Path(args.checkpoint), device)

    if args.decode == "all":
        metrics = evaluate_all_decodes(
            model,
            loader,
            device,
            ref_lens,
            num_samples=args.num_samples,
            beam_width=args.beam_width,
        )
        out = {
            "checkpoint": str(args.checkpoint),
            "problem": args.problem,
            "split": args.split,
            "decoding": metrics,
        }
    else:
        metrics = evaluate_decode(
            model,
            loader,
            device,
            ref_lens,
            mode=args.decode,
            num_samples=args.num_samples,
            beam_width=args.beam_width,
            temperature=args.temperature,
        )
        out = {
            "checkpoint": str(args.checkpoint),
            "problem": args.problem,
            "split": args.split,
            **metrics,
        }

    text = json.dumps(out, indent=2, ensure_ascii=False)
    print(text)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
