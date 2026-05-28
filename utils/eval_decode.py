"""推理解码评估：greedy / sampling / beam search。"""

from typing import Dict, Literal, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.pointer_network import PointerNetwork

DecodeMode = Literal["greedy", "sample", "beam"]


@torch.no_grad()
def decode_batch(
    model: PointerNetwork,
    coords: torch.Tensor,
    mode: DecodeMode,
    num_samples: int = 128,
    beam_width: int = 5,
    temperature: float = 1.0,
) -> Dict[str, torch.Tensor]:
    if mode == "greedy":
        return model(coords, ref_tour=None)
    if mode == "sample":
        return model.sample(coords, num_samples=num_samples, temperature=temperature)
    if mode == "beam":
        return model.beam_search(coords, beam_width=beam_width)
    raise ValueError(f"unknown decode mode: {mode}")


@torch.no_grad()
def evaluate_decode(
    model: PointerNetwork,
    loader: DataLoader,
    device: torch.device,
    ref_lengths: Optional[np.ndarray],
    mode: DecodeMode = "greedy",
    num_samples: int = 128,
    beam_width: int = 5,
    temperature: float = 1.0,
) -> Dict[str, float]:
    model.eval()
    total_len = 0.0
    n_instances = 0

    for coords, _ in loader:
        coords = coords.to(device)
        out = decode_batch(
            model,
            coords,
            mode=mode,
            num_samples=num_samples,
            beam_width=beam_width,
            temperature=temperature,
        )
        total_len += out["tour_length"].sum().item()
        n_instances += coords.size(0)

    avg_len = total_len / max(n_instances, 1)
    gap = None
    if ref_lengths is not None and len(ref_lengths) >= n_instances:
        ref_mean = float(ref_lengths[:n_instances].mean())
        gap = (avg_len - ref_mean) / ref_mean * 100.0

    return {
        "decode": mode,
        "avg_tour_length": avg_len,
        "optimality_gap_pct": gap,
        "num_samples": num_samples if mode == "sample" else None,
        "beam_width": beam_width if mode == "beam" else None,
    }


@torch.no_grad()
def evaluate_all_decodes(
    model: PointerNetwork,
    loader: DataLoader,
    device: torch.device,
    ref_lengths: Optional[np.ndarray],
    num_samples: int = 128,
    beam_width: int = 5,
) -> Dict[str, Dict[str, float]]:
    results = {}
    for mode in ("greedy", "sample", "beam"):
        results[mode] = evaluate_decode(
            model,
            loader,
            device,
            ref_lengths,
            mode=mode,
            num_samples=num_samples,
            beam_width=beam_width,
        )
    return results
