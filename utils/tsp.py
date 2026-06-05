"""TSP 路径长度、合法性检查与 tour 规范化。"""

from typing import Union

import numpy as np
import torch


def compute_distance_matrix(coords: torch.Tensor) -> torch.Tensor:
    """coords: [..., n, 2] -> dist: [..., n, n]"""
    diff = coords.unsqueeze(-2) - coords.unsqueeze(-3)
    return torch.sqrt((diff ** 2).sum(dim=-1) + 1e-9)


def tour_length_from_coords(coords: torch.Tensor, tour: torch.Tensor) -> torch.Tensor:
    """
    coords: [batch, n, 2], tour: [batch, n] (city indices)
    returns: [batch]
    """
    batch_size, n_cities, _ = coords.shape
    idx = tour.unsqueeze(-1).expand(-1, -1, 2)
    ordered = torch.gather(coords, 1, idx)
    rolled = torch.roll(ordered, shifts=-1, dims=1)
    seg_len = torch.sqrt(((ordered - rolled) ** 2).sum(dim=-1) + 1e-9)
    return seg_len.sum(dim=1)


def tour_length_from_dist(dist: torch.Tensor, tour: torch.Tensor) -> torch.Tensor:
    """dist: [batch, n, n], tour: [batch, n]"""
    batch_idx = torch.arange(dist.size(0), device=dist.device).unsqueeze(1)
    from_idx = tour
    to_idx = torch.roll(tour, shifts=-1, dims=1)
    return dist[batch_idx, from_idx, to_idx].sum(dim=1)


def canonicalize_tour(tour: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
    """
    将闭合 tour 规范为唯一表示：从城市 0 出发，正向与反向中取字典序较小者。
    用于消除 TSP 的循环等价与反向等价带来的标签歧义。
    """
    if isinstance(tour, torch.Tensor):
        tour_np = tour.detach().cpu().numpy()
        out = canonicalize_tour(tour_np)
        return torch.from_numpy(out).to(device=tour.device, dtype=tour.dtype)

    tour = np.asarray(tour, dtype=np.int64)
    if tour.size == 0:
        return tour
    idx0 = int(np.where(tour == 0)[0][0])
    forward = np.roll(tour, -idx0)
    reversed_tour = tour[::-1]
    idx0_rev = int(np.where(reversed_tour == 0)[0][0])
    backward = np.roll(reversed_tour, -idx0_rev)
    return forward if forward.tolist() <= backward.tolist() else backward


def is_valid_tour(tour: torch.Tensor, n_cities: int) -> bool:
    """检查单个 batch 内所有 tour 是否为合法排列。"""
    if tour.dim() != 2 or tour.size(1) != n_cities:
        return False
    expected = torch.arange(n_cities, device=tour.device).unsqueeze(0)
    sorted_tour, _ = tour.sort(dim=1)
    return torch.equal(sorted_tour, expected.expand(tour.size(0), -1))
