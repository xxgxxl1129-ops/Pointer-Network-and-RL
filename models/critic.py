"""TSP Critic：预测实例的期望 tour 长度（Bello et al., 2016 actor-critic baseline）。"""

import torch
import torch.nn as nn


class TSPCritic(nn.Module):
    """对城市坐标编码后，输出标量 tour 长度估计。"""

    def __init__(
        self,
        input_dim: int = 2,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.encoder = nn.LSTM(
            hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """
        coords: [B, N, 2]
        returns: [B] 预测的 tour 长度
        """
        x = self.input_proj(coords)
        enc_out, _ = self.encoder(x)
        pooled = enc_out.mean(dim=1)
        return self.value_head(pooled).squeeze(-1)
