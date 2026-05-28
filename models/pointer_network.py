"""
Pointer Network for TSP (Vinyals et al., 2015).
LSTM encoder + LSTM decoder + additive pointer attention + visit mask。
核心意义: 把问题编码成向量, 然后通过pointer attention选择下一个节点, 直到构造出完整路径。
把TSP变成序列生成问题, 并解决输出类别不固定的问题

本模块实现了用于 TSP 的 Pointer Network。
模型采用 LSTM encoder 对输入城市坐标序列进行编码, 得到每个城市的 hidden representation;
随后 LSTM decoder 逐步构造 tour。在每个解码, 模型通过 additive pointer attention 计算 decoder state 与所有城市表示之间的匹配分数, 
并通过 visit mask 屏蔽已经访问过的, 从而保证生成结果为合法排列。
监督训练阶段使用参考 tour 进行 teacher forci, 最大化参考路径的 log probability;
推理阶段使用 greedy decoding 或多次 sampling 生成候选 to, 并根据路径长度选择最优结果。
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.tsp import tour_length_from_coords


class PointerNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int = 2,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.0,
        tanh_clipping: float = 10.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.tanh_clipping = tanh_clipping

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.encoder = nn.LSTM(
            hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.decoder = nn.LSTM(
            hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # additive attention: u_j = v^T tanh(W_enc h_j + W_dec q)
        self.W_enc = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_dec = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

        self.decoder_start = nn.Parameter(torch.randn(hidden_dim))

    def _encode(self, coords: torch.Tensor):
        """
        coords: [B, N, 2]
        returns encoder_outputs [B, N, H], (h, c) final states
        """
        x = self.input_proj(coords)
        enc_out, (h, c) = self.encoder(x)
        return enc_out, (h, c)

    def _pointer_logits(
        self,
        decoder_hidden: torch.Tensor,
        encoder_outputs: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        decoder_hidden: [B, H]
        encoder_outputs: [B, N, H]
        mask: [B, N] bool, True = 已访问（需屏蔽）
        returns logits [B, N]
        """
        batch_size, n_nodes, _ = encoder_outputs.shape
        q = self.W_dec(decoder_hidden).unsqueeze(1).expand(-1, n_nodes, -1)
        h = self.W_enc(encoder_outputs)
        scores = self.v(torch.tanh(q + h)).squeeze(-1)
        scores = self.tanh_clipping * torch.tanh(scores)
        scores = scores.masked_fill(mask, float("-inf"))
        return scores

    def _init_mask(self, batch_size: int, n_nodes: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, n_nodes, dtype=torch.bool, device=device)

    def _update_mask(self, mask: torch.Tensor, chosen: torch.Tensor) -> torch.Tensor:
        mask = mask.clone()
        mask.scatter_(1, chosen.unsqueeze(1), True)
        return mask

    def forward(
        self,
        coords: torch.Tensor,
        ref_tour: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        训练（teacher forcing）：提供 ref_tour [B, N, 返回逐步 log_probs 与 CE loss。
        推理：ref_tour=N, greedy 解码。
        """
        if ref_tour is not None:
            return self._forward_teacher_forcing(coords, ref_tour)
        return self._forward_greedy(coords)

    def _forward_teacher_forcing(
        self, coords: torch.Tensor, ref_tour: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        batch_size, n_nodes, _ = coords.shape
        device = coords.device

        enc_out, (h, c) = self._encode(coords)
        mask = self._init_mask(batch_size, n_nodes, device)

        log_probs_list = []
        dec_in = self.decoder_start.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1)

        for t in range(n_nodes):
            dec_out, (h, c) = self.decoder(dec_in, (h, c))
            query = dec_out.squeeze(1)
            logits = self._pointer_logits(query, enc_out, mask)
            log_probs = F.log_softmax(logits, dim=-1)
            target = ref_tour[:, t]
            log_probs_list.append(log_probs.gather(1, target.unsqueeze(1)).squeeze(1))
            mask = self._update_mask(mask, target)
            if t + 1 < n_nodes:
                idx = target.unsqueeze(1).unsqueeze(-1).expand(-1, 1, self.hidden_dim)
                dec_in = torch.gather(enc_out, 1, idx)

        log_probs_steps = torch.stack(log_probs_list, dim=1)
        loss = -log_probs_steps.mean()
        return {
            "loss": loss,
            "log_probs": log_probs_steps,
            "log_prob_sum": log_probs_steps.sum(dim=1),
        }

    def _forward_greedy(self, coords: torch.Tensor) -> Dict[str, torch.Tensor]:
        batch_size, n_nodes, _ = coords.shape
        device = coords.device

        enc_out, (h, c) = self._encode(coords)
        mask = self._init_mask(batch_size, n_nodes, device)

        tours = []
        log_probs_list = []
        dec_in = self.decoder_start.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1)

        for t in range(n_nodes):
            dec_out, (h, c) = self.decoder(dec_in, (h, c))
            query = dec_out.squeeze(1)
            logits = self._pointer_logits(query, enc_out, mask)
            log_probs = F.log_softmax(logits, dim=-1)
            chosen = logits.argmax(dim=-1)
            tours.append(chosen)
            log_probs_list.append(log_probs.gather(1, chosen.unsqueeze(1)).squeeze(1))
            mask = self._update_mask(mask, chosen)
            if t + 1 < n_nodes:
                idx = chosen.unsqueeze(1).unsqueeze(-1).expand(-1, 1, self.hidden_dim)
                dec_in = torch.gather(enc_out, 1, idx)

        tour = torch.stack(tours, dim=1)
        log_probs_steps = torch.stack(log_probs_list, dim=1)
        tour_lengths = tour_length_from_coords(coords, tour)
        return {
            "tour": tour,
            "log_probs": log_probs_steps,
            "log_prob_sum": log_probs_steps.sum(dim=1),
            "tour_length": tour_lengths,
        }

    def rollout(
        self,
        coords: torch.Tensor,
        temperature: float = 1.0,
        greedy: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        策略 rollout（保留梯度，供 RL 训练）。
        greedy=True 时为确定性解码；否则按 temperature 采样。
        """
        batch_size, n_nodes, _ = coords.shape
        device = coords.device

        enc_out, (h, c) = self._encode(coords)
        mask = self._init_mask(batch_size, n_nodes, device)

        tours = []
        log_probs_list = []
        dec_in = self.decoder_start.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1)

        for t in range(n_nodes):
            dec_out, (h, c) = self.decoder(dec_in, (h, c))
            query = dec_out.squeeze(1)
            logits = self._pointer_logits(query, enc_out, mask) / max(temperature, 1e-6)
            log_probs = F.log_softmax(logits, dim=-1)

            if greedy:
                chosen = logits.argmax(dim=-1)
            else:
                probs = torch.softmax(logits, dim=-1)
                probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=1e-9)
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)
                chosen = torch.multinomial(probs, 1).squeeze(1)

            tours.append(chosen)
            log_probs_list.append(log_probs.gather(1, chosen.unsqueeze(1)).squeeze(1))
            mask = self._update_mask(mask, chosen)
            if t + 1 < n_nodes:
                idx = chosen.unsqueeze(1).unsqueeze(-1).expand(-1, 1, self.hidden_dim)
                dec_in = torch.gather(enc_out, 1, idx)

        tour = torch.stack(tours, dim=1)
        log_probs_steps = torch.stack(log_probs_list, dim=1)
        tour_lengths = tour_length_from_coords(coords, tour)
        return {
            "tour": tour,
            "log_probs": log_probs_steps,
            "log_prob_sum": log_probs_steps.sum(dim=1),
            "tour_length": tour_lengths,
        }

    def evaluate_log_probs(
        self, coords: torch.Tensor, tour: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """在给定 tour 上计算当前策略的逐步 log prob（PPO 重评估用）。"""
        return self._forward_teacher_forcing(coords, tour)

    @torch.no_grad()
    def sample(
        self,
        coords: torch.Tensor,
        num_samples: int = 1,
        temperature: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """对每个实例采样 num_samples 条路径, 返回最短路径。"""
        if num_samples == 1:
            return self._forward_greedy(coords)

        batch_size, n_nodes, _ = coords.shape
        device = coords.device
        best_tour = None
        best_len = torch.full((batch_size,), float("inf"), device=device)
        best_log_prob = None

        for _ in range(num_samples):
            enc_out, (h, c) = self._encode(coords)
            mask = self._init_mask(batch_size, n_nodes, device)
            tours = []
            log_probs_list = []
            dec_in = self.decoder_start.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1)
            h_s, c_s = h, c

            for t in range(n_nodes):
                dec_out, (h_s, c_s) = self.decoder(dec_in, (h_s, c_s))
                query = dec_out.squeeze(1)
                logits = self._pointer_logits(query, enc_out, mask) / max(temperature, 1e-6)
                probs = F.softmax(logits, dim=-1)
                probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=1e-9)
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)
                chosen = torch.multinomial(probs, 1).squeeze(1)
                log_p = F.log_softmax(logits, dim=-1).gather(1, chosen.unsqueeze(1)).squeeze(1)
                tours.append(chosen)
                log_probs_list.append(log_p)
                mask = self._update_mask(mask, chosen)
                if t + 1 < n_nodes:
                    idx = chosen.unsqueeze(1).unsqueeze(-1).expand(-1, 1, self.hidden_dim)
                    dec_in = torch.gather(enc_out, 1, idx)

            tour = torch.stack(tours, dim=1)
            lengths = tour_length_from_coords(coords, tour)
            log_prob_sum = torch.stack(log_probs_list, dim=1).sum(dim=1)
            improved = lengths < best_len
            if improved.any():
                if best_tour is None:
                    best_tour = tour.clone()
                    best_len = lengths.clone()
                    best_log_prob = log_prob_sum.clone()
                else:
                    best_tour[improved] = tour[improved]
                    best_len[improved] = lengths[improved]
                    best_log_prob[improved] = log_prob_sum[improved]

        return {
            "tour": best_tour,
            "tour_length": best_len,
            "log_prob_sum": best_log_prob,
        }

    @torch.no_grad()
    def beam_search(
        self,
        coords: torch.Tensor,
        beam_width: int = 5,
    ) -> Dict[str, torch.Tensor]:
        """
        对每个实例做 beam search，最终按路径长度选最优完整 tour。
        coords: [B, N, 2]
        """
        batch_size, n_nodes, _ = coords.shape
        device = coords.device
        enc_out, (h_init, c_init) = self._encode(coords)

        tours_out = []
        lengths_out = []
        log_probs_out = []

        for b in range(batch_size):
            enc_b = enc_out[b : b + 1]
            coords_b = coords[b : b + 1]

            beams = [
                {
                    "tour": [],
                    "log_prob": 0.0,
                    "h": h_init[:, b : b + 1].contiguous(),
                    "c": c_init[:, b : b + 1].contiguous(),
                    "dec_in": self.decoder_start.view(1, 1, -1),
                    "mask": self._init_mask(1, n_nodes, device),
                }
            ]

            for _ in range(n_nodes):
                candidates = []
                for beam in beams:
                    dec_out, (h_new, c_new) = self.decoder(
                        beam["dec_in"], (beam["h"], beam["c"])
                    )
                    query = dec_out.squeeze(1)
                    logits = self._pointer_logits(query, enc_b, beam["mask"])
                    log_probs = F.log_softmax(logits, dim=-1).squeeze(0)

                    topk = min(beam_width, (~beam["mask"]).sum().item())
                    vals, idxs = torch.topk(log_probs, k=topk)

                    for lp, city in zip(vals.tolist(), idxs.tolist()):
                        if beam["mask"][0, city]:
                            continue
                        new_mask = self._update_mask(beam["mask"], torch.tensor([city], device=device))
                        new_tour = beam["tour"] + [city]
                        new_lp = beam["log_prob"] + lp
                        if len(new_tour) < n_nodes:
                            idx = (
                                torch.tensor([city], device=device)
                                .view(1, 1, 1)
                                .expand(1, 1, self.hidden_dim)
                            )
                            dec_in = torch.gather(enc_b, 1, idx)
                        else:
                            dec_in = beam["dec_in"]
                        candidates.append(
                            {
                                "tour": new_tour,
                                "log_prob": new_lp,
                                "h": h_new,
                                "c": c_new,
                                "dec_in": dec_in,
                                "mask": new_mask,
                            }
                        )

                candidates.sort(key=lambda x: x["log_prob"], reverse=True)
                beams = candidates[:beam_width]

            best_beam = min(
                beams,
                key=lambda beam: tour_length_from_coords(
                    coords_b,
                    torch.tensor([beam["tour"]], device=device, dtype=torch.long),
                ).item(),
            )
            tour_tensor = torch.tensor([best_beam["tour"]], device=device, dtype=torch.long)
            length = tour_length_from_coords(coords_b, tour_tensor)
            tours_out.append(tour_tensor.squeeze(0))
            lengths_out.append(length.squeeze(0))
            log_probs_out.append(torch.tensor(best_beam["log_prob"], device=device))

        return {
            "tour": torch.stack(tours_out, dim=0),
            "tour_length": torch.stack(lengths_out, dim=0),
            "log_prob_sum": torch.stack(log_probs_out, dim=0),
        }
