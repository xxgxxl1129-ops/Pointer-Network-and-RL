#!/usr/bin/env python3
"""论文级可视化：训练曲线 / gap 柱状 / model-vs-optimal tour 对比。产物存到 figures/。"""
import json, sys
from pathlib import Path
import numpy as np, torch
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from models.attention_model import AttentionModel
from utils.tsp import tour_length_from_coords

RUNS = {"TSP20": "am_tsp20_online", "TSP50": "am_tsp50_online", "TSP100": "am_tsp100_online"}
PROB = {"TSP20": "tsp20", "TSP50": "tsp50", "TSP100": "tsp100"}
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
C = {"TSP20": "#0072B2", "TSP50": "#E69F00", "TSP100": "#009E73"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "savefig.dpi": 200, "axes.titleweight": "bold"})


def _load_model(d):
    ck = torch.load(ROOT / "checkpoints" / d / "best.pt", map_location="cpu", weights_only=False)
    a = ck.get("args", {})
    m = AttentionModel(d_model=a.get("d_model", 128), n_heads=a.get("n_heads", 8),
                       n_encoder_layers=a.get("n_encoder_layers", 3),
                       d_ff=a.get("d_ff", 512), tanh_clipping=a.get("tanh_clipping", 10.0))
    m.load_state_dict(ck["model_state"]); m.eval()
    return m

def training_curves():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, d in RUNS.items():
        h = json.load(open(ROOT / "checkpoints" / d / "history.json"))
        ep = [r["epoch"] for r in h]
        gap = [r["val_optimality_gap_pct"] for r in h]
        ax1.plot(ep, gap, color=C[name], lw=2, label=name)
        bi = int(np.argmin([r["val_avg_tour_length"] for r in h]))
        ax1.scatter([ep[bi]], [gap[bi]], color=C[name], s=55, zorder=5,
                    edgecolor="white", linewidth=1.2)
        ax2.plot(ep, [r["train_avg_tour_length"] for r in h], color=C[name], lw=2, label=name)
    ax1.set(xlabel="epoch", ylabel="validation optimality gap (%)",
            title="Validation gap (● = best epoch)")
    ax2.set(xlabel="epoch", ylabel="train avg tour length", title="Training tour length")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3, lw=0.5); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "training_curves.png"); plt.close(fig)


def gap_bars():
    modes = ["greedy", "sample", "beam"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(RUNS)); w = 0.26
    for i, m in enumerate(modes):
        vals = [json.load(open(ROOT / "checkpoints" / d / "test_metrics.json"))
                ["decoding"][m]["optimality_gap_pct"] for d in RUNS.values()]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=m,
                      color=["#0072B2", "#E69F00", "#009E73"][i])
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ax.set(xticks=x, ylabel="test optimality gap (%)",
           title="Optimality gap by problem scale & decoding strategy")
    ax.set_xticklabels(list(RUNS.keys())); ax.grid(axis="y", alpha=0.3, lw=0.5)
    ax.legend(frameon=False, title="decoding"); fig.tight_layout()
    fig.savefig(FIG / "gap_bars.png"); plt.close(fig)


def _draw_tour(ax, pts, tour, title):
    loop = np.append(tour, tour[0])
    seg = pts[loop]
    n = len(tour)
    for i in range(n):
        a, b = pts[tour[i]], pts[tour[(i + 1) % n]]
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(
            arrowstyle="-|>", color=plt.cm.viridis(i / n), lw=1.6, alpha=0.9))
    ax.scatter(pts[:, 0], pts[:, 1], c="#444", s=18, zorder=3)
    ax.scatter(*pts[tour[0]], c="red", s=90, marker="*", zorder=4, label="start")
    ax.set(title=title, xticks=[], yticks=[]); ax.set_aspect("equal")
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#ccc")


def tour_compare(name="TSP20", idx=0):
    prob = PROB[name]
    coords = torch.from_numpy(np.load(ROOT / "dataset" / f"{prob}_test.npy")[idx:idx+1].astype(np.float32))
    pts = coords[0].numpy()
    with torch.no_grad():
        out = _load_model(RUNS[name]).rollout(coords, greedy=True)
    mt = out["tour"][0].numpy(); ml = out["tour_length"][0].item()
    rt = np.load(ROOT / "dataset" / f"{prob}_test_ref_tours.npy")[idx]
    rl = float(tour_length_from_coords(coords, torch.tensor(rt)[None])[0])
    gap = (ml - rl) / rl * 100
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4.6))
    _draw_tour(a1, pts, mt, f"AM greedy   len={ml:.3f}  (gap {gap:+.1f}%)")
    _draw_tour(a2, pts, rt, f"reference (near-optimal)   len={rl:.3f}")
    a1.legend(loc="upper right", frameon=False, fontsize=9)
    fig.suptitle(f"{name}: model vs reference tour", fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG / f"tour_{prob}.png"); plt.close(fig)

if __name__ == "__main__":
    training_curves(); gap_bars(); tour_compare("TSP20"); tour_compare("TSP50"); tour_compare("TSP100")
    print(f"saved figures to {FIG}")
