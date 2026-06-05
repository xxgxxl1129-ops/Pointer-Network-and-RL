"""TSP 数据集加载（坐标 + 参考 tour）。"""

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset


DATASET_ROOT = Path(__file__).resolve().parent.parent / "dataset"

SPLITS = ("train", "val", "test")
PROBLEM_SIZES = ("tsp20", "tsp50", "tsp100")


class TSPDataset(Dataset):
    """
  加载 {name}_{split}.npy 与 {name}_{split}_ref_tours.npy。
  可选随机打乱城市输入顺序（增强 LSTM 编码器对排列的鲁棒性）。
  """

    def __init__(
        self,
        name: str = "tsp20",
        split: str = "train",
        data_dir: Optional[Union[str, Path]] = None,
        shuffle_cities: bool = False,
    ):
        if name not in PROBLEM_SIZES:
            raise ValueError(f"unknown problem {name}, choose from {PROBLEM_SIZES}")
        if split not in SPLITS:
            raise ValueError(f"unknown split {split}")

        root = Path(data_dir) if data_dir is not None else DATASET_ROOT
        self.coords = np.load(root / f"{name}_{split}.npy").astype(np.float32)
        self.tours = np.load(root / f"{name}_{split}_ref_tours.npy").astype(np.int64)
        self.shuffle_cities = shuffle_cities and split == "train"
        self.n_cities = self.coords.shape[1]

        if len(self.coords) != len(self.tours):
            raise ValueError("coords and ref_tours size mismatch")

    def __len__(self) -> int:
        return len(self.coords)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        coords = self.coords[idx].copy()
        tour = self.tours[idx].copy()

        if self.shuffle_cities:
            perm = np.random.permutation(self.n_cities)
            inv_perm = np.empty_like(perm)
            inv_perm[perm] = np.arange(self.n_cities)
            coords = coords[perm]
            tour = inv_perm[tour]

        return torch.from_numpy(coords), torch.from_numpy(tour)


def collate_tsp(batch):
    coords, tours = zip(*batch)
    return torch.stack(coords, dim=0), torch.stack(tours, dim=0)
