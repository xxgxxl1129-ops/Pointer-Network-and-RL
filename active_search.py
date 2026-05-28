#!/usr/bin/env python3
"""
Active Search（Bello et al., 2016）：对单个 TSP 实例在测试时继续微调 actor，
在若干步内采样多条 tour 并做 REINFORCE 更新，保留搜索过程中最短路径。
每个实例开始前将权重重置为 checkpoint，实例之间互不影响。
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from eval_checkpoint import load_actor
from utils.data import TSPDataset, collate_tsp


@torch.no_grad()
def greedy_length(model, coords: torch.Tensor) -> float:
    out = model(coords, ref_tour=None)
    return float(out["tour_length"].item())


def active_search_one(
    model: torch.nn.Module,
    coords: torch.Tensor,
    base_state: dict,
    n_steps: int,
    samples_per_step: int,
    lr: float,
    temperature: float,
    grad_clip: float,
) -> dict:
    """
    coords: [1, N, 2]
  返回该实例上 greedy 基线、active search 最优长度及相对改进。
    """
    device = coords.device
    model.load_state_dict(base_state)
    model.train()

    baseline_len = greedy_length(model, coords)
    best_len = baseline_len
    best_tour = None

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for _ in range(n_steps):
        lengths = []
        log_probs = []
        tours = []
        for _ in range(samples_per_step):
            out = model.rollout(coords, temperature=temperature, greedy=False)
            lengths.append(out["tour_length"])
            log_probs.append(out["log_prob_sum"])
            tours.append(out["tour"])

        lengths_t = torch.stack(lengths)
        log_probs_t = torch.stack(log_probs)

        step_best, idx = lengths_t.min(dim=0)
        if step_best.item() < best_len:
            best_len = float(step_best.item())
            best_tour = tours[int(idx.item())].detach().clone()

        baseline = lengths_t.mean().detach()
        advantage = baseline - lengths_t
        loss = -(advantage.detach() * log_probs_t).mean()

        optimizer.zero_grad()
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

    return {
        "greedy_length": baseline_len,
        "active_search_length": best_len,
        "improvement": baseline_len - best_len,
        "best_tour": best_tour,
    }


def run_active_search(
    model,
    loader,
    device,
    ref_lengths: np.ndarray,
    n_steps: int,
    samples_per_step: int,
    lr: float,
    temperature: float,
    grad_clip: float,
    max_instances: int = None,
) -> dict:
    base_state = copy.deepcopy(model.state_dict())
    model.to(device)

    total_greedy = 0.0
    total_as = 0.0
    n = 0
    offset = 0

    for coords, _ in loader:
        coords = coords.to(device)
        for i in range(coords.size(0)):
            if max_instances is not None and n >= max_instances:
                break
            one = coords[i : i + 1]
            res = active_search_one(
                model,
                one,
                base_state,
                n_steps=n_steps,
                samples_per_step=samples_per_step,
                lr=lr,
                temperature=temperature,
                grad_clip=grad_clip,
            )
            total_greedy += res["greedy_length"]
            total_as += res["active_search_length"]
            n += 1
        if max_instances is not None and n >= max_instances:
            break

    avg_greedy = total_greedy / max(n, 1)
    avg_as = total_as / max(n, 1)
    gap_greedy = gap_as = None
    if ref_lengths is not None and len(ref_lengths) >= n:
        ref_mean = float(ref_lengths[:n].mean())
        gap_greedy = (avg_greedy - ref_mean) / ref_mean * 100.0
        gap_as = (avg_as - ref_mean) / ref_mean * 100.0

    return {
        "n_instances": n,
        "avg_greedy_length": avg_greedy,
        "avg_active_search_length": avg_as,
        "avg_improvement": avg_greedy - avg_as,
        "optimality_gap_greedy_pct": gap_greedy,
        "optimality_gap_active_search_pct": gap_as,
        "n_steps": n_steps,
        "samples_per_step": samples_per_step,
        "lr": lr,
        "temperature": temperature,
    }


def main():
    p = argparse.ArgumentParser(description="Active Search on TSP test instances")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--problem", type=str, default="tsp20", choices=["tsp20", "tsp50", "tsp100"])
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--n-steps", type=int, default=50)
    p.add_argument("--samples-per-step", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--max-instances", type=int, default=None, help="调试用，限制实例数")
    p.add_argument("--output", type=str, default=None, help="保存 JSON 路径")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    data_dir = Path(args.data_dir) if args.data_dir else ROOT / "dataset"

    ds = TSPDataset(args.problem, args.split, data_dir, shuffle_cities=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate_tsp)
    ref_lens = np.load(data_dir / f"{args.problem}_{args.split}_ref_lengths.npy")

    model = load_actor(Path(args.checkpoint), device)
    metrics = run_active_search(
        model,
        loader,
        device,
        ref_lens,
        n_steps=args.n_steps,
        samples_per_step=args.samples_per_step,
        lr=args.lr,
        temperature=args.temperature,
        grad_clip=args.grad_clip,
        max_instances=args.max_instances,
    )
    out = {
        "checkpoint": args.checkpoint,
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
