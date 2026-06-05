"""
Attention Model for TSP (Kool, van Hoof, Welling, ICLR 2019).

Transformer-style multi-head self-attention encoder + autoregressive decoder
with glimpse attention and logit clipping. Replaces the LSTM encoder of
Pointer Network with a permutation-equivariant architecture.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.tsp import tour_length_from_coords


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, _ = k.shape
        H, d_k = self.n_heads, self.d_k

        Q = self.W_q(q).view(B, -1, H, d_k).transpose(1, 2)
        K = self.W_k(k).view(B, N, H, d_k).transpose(1, 2)
        V = self.W_v(v).view(B, N, H, d_k).transpose(1, 2)

        scores = Q @ K.transpose(-2, -1) / (d_k ** 0.5)
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1).unsqueeze(2), float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = (attn @ V).transpose(1, 2).contiguous().view(B, -1, H * d_k)
        return self.W_o(out)


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.mha = MultiHeadAttention(d_model, n_heads)
        self.bn1 = nn.BatchNorm1d(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )
        self.bn2 = nn.BatchNorm1d(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # MHA + skip + BN
        h = x + self.mha(x, x, x)
        h = self.bn1(h.view(-1, h.size(-1))).view(h.shape)
        # FF + skip + BN
        h = h + self.ff(h)
        h = self.bn2(h.view(-1, h.size(-1))).view(h.shape)
        return h

class AttentionModel(nn.Module):
    def __init__(
        self,
        input_dim: int = 2,
        d_model: int = 128,
        n_heads: int = 8,
        n_encoder_layers: int = 3,
        d_ff: int = 512,
        tanh_clipping: float = 10.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.tanh_clipping = tanh_clipping

        # Encoder
        self.input_proj = nn.Linear(input_dim, d_model)
        self.encoder_layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff) for _ in range(n_encoder_layers)]
        )

        # Decoder: context projection (graph_emb + first_node + last_node)
        self.context_proj = nn.Linear(3 * d_model, d_model)
        self.placeholder_first = nn.Parameter(torch.randn(d_model))
        self.placeholder_last = nn.Parameter(torch.randn(d_model))

        # Glimpse attention (multi-head) for decoder
        self.glimpse_attn = MultiHeadAttention(d_model, n_heads)

        # Logit attention: project node embeddings to keys for final compatibility
        self.logit_k_proj = nn.Linear(d_model, d_model, bias=False)

    def encode(self, coords: torch.Tensor):
        """coords: [B, N, 2] -> node_emb [B, N, d], graph_emb [B, d]"""
        h = self.input_proj(coords)
        for layer in self.encoder_layers:
            h = layer(h)
        return h, h.mean(dim=1)

    def _get_context(self, node_emb: torch.Tensor, graph_emb: torch.Tensor,
                     first_idx: Optional[torch.Tensor],
                     last_idx: Optional[torch.Tensor]) -> torch.Tensor:
        B, N, d = node_emb.shape
        if first_idx is None:
            first_emb = self.placeholder_first.unsqueeze(0).expand(B, -1)
            last_emb = self.placeholder_last.unsqueeze(0).expand(B, -1)
        else:
            first_emb = node_emb[torch.arange(B, device=node_emb.device), first_idx]
            last_emb = node_emb[torch.arange(B, device=node_emb.device), last_idx]
        ctx = torch.cat([graph_emb, first_emb, last_emb], dim=-1)
        return self.context_proj(ctx)

    def _logits(self, query: torch.Tensor, node_emb: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """query: [B, d], node_emb: [B, N, d], mask: [B, N] bool -> logits [B, N]"""
        keys = self.logit_k_proj(node_emb)
        logits = (query.unsqueeze(1) * keys).sum(-1) / (self.d_model ** 0.5)
        logits = self.tanh_clipping * torch.tanh(logits)
        logits = logits.masked_fill(mask, float("-inf"))
        return logits

    def _decode_step(self, node_emb: torch.Tensor, graph_emb: torch.Tensor,
                     first_idx: Optional[torch.Tensor],
                     last_idx: Optional[torch.Tensor],
                     mask: torch.Tensor) -> torch.Tensor:
        """Single decode step -> logits [B, N]"""
        ctx = self._get_context(node_emb, graph_emb, first_idx, last_idx)
        # Glimpse: context as query attending over unmasked nodes
        glimpse = self.glimpse_attn(
            ctx.unsqueeze(1), node_emb, node_emb, mask
        ).squeeze(1)
        return self._logits(glimpse, node_emb, mask)

    def forward(self, coords: torch.Tensor,
                ref_tour: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        if ref_tour is not None:
            return self._forward_teacher_forcing(coords, ref_tour)
        return self._forward_greedy(coords)

    def _forward_teacher_forcing(self, coords: torch.Tensor,
                                 ref_tour: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, N, _ = coords.shape
        node_emb, graph_emb = self.encode(coords)
        mask = torch.zeros(B, N, dtype=torch.bool, device=coords.device)
        log_probs_list = []

        for t in range(N):
            first_idx = ref_tour[:, 0] if t > 0 else None
            last_idx = ref_tour[:, t - 1] if t > 0 else None
            logits = self._decode_step(node_emb, graph_emb, first_idx, last_idx, mask)
            log_probs = F.log_softmax(logits, dim=-1)
            target = ref_tour[:, t]
            log_probs_list.append(log_probs.gather(1, target.unsqueeze(1)).squeeze(1))
            mask = mask.scatter(1, target.unsqueeze(1), True)

        log_probs_steps = torch.stack(log_probs_list, dim=1)
        return {
            "loss": -log_probs_steps.mean(),
            "log_probs": log_probs_steps,
            "log_prob_sum": log_probs_steps.sum(dim=1),
        }

    def _forward_greedy(self, coords: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, N, _ = coords.shape
        node_emb, graph_emb = self.encode(coords)
        mask = torch.zeros(B, N, dtype=torch.bool, device=coords.device)
        tours, log_probs_list = [], []

        for t in range(N):
            first_idx = tours[0] if t > 0 else None
            last_idx = tours[-1] if t > 0 else None
            logits = self._decode_step(node_emb, graph_emb, first_idx, last_idx, mask)
            log_probs = F.log_softmax(logits, dim=-1)
            chosen = logits.argmax(dim=-1)
            tours.append(chosen)
            log_probs_list.append(log_probs.gather(1, chosen.unsqueeze(1)).squeeze(1))
            mask = mask.scatter(1, chosen.unsqueeze(1), True)

        tour = torch.stack(tours, dim=1)
        log_probs_steps = torch.stack(log_probs_list, dim=1)
        return {
            "tour": tour,
            "log_probs": log_probs_steps,
            "log_prob_sum": log_probs_steps.sum(dim=1),
            "tour_length": tour_length_from_coords(coords, tour),
        }

    def rollout(self, coords: torch.Tensor, temperature: float = 1.0,
                greedy: bool = False) -> Dict[str, torch.Tensor]:
        B, N, _ = coords.shape
        node_emb, graph_emb = self.encode(coords)
        mask = torch.zeros(B, N, dtype=torch.bool, device=coords.device)
        tours, log_probs_list = [], []

        for t in range(N):
            first_idx = tours[0] if t > 0 else None
            last_idx = tours[-1] if t > 0 else None
            logits = self._decode_step(node_emb, graph_emb, first_idx, last_idx, mask)
            logits = logits / max(temperature, 1e-6)
            log_probs = F.log_softmax(logits, dim=-1)

            if greedy:
                chosen = logits.argmax(dim=-1)
            else:
                probs = torch.softmax(logits, dim=-1)
                probs = torch.nan_to_num(probs, nan=0.0).clamp(min=1e-9)
                probs = probs / probs.sum(dim=-1, keepdim=True)
                chosen = torch.multinomial(probs, 1).squeeze(1)

            tours.append(chosen)
            log_probs_list.append(log_probs.gather(1, chosen.unsqueeze(1)).squeeze(1))
            mask = mask.scatter(1, chosen.unsqueeze(1), True)

        tour = torch.stack(tours, dim=1)
        log_probs_steps = torch.stack(log_probs_list, dim=1)
        return {
            "tour": tour,
            "log_probs": log_probs_steps,
            "log_prob_sum": log_probs_steps.sum(dim=1),
            "tour_length": tour_length_from_coords(coords, tour),
        }

    def evaluate_log_probs(self, coords: torch.Tensor,
                           tour: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self._forward_teacher_forcing(coords, tour)

    @torch.no_grad()
    def sample(self, coords: torch.Tensor, num_samples: int = 1,
               temperature: float = 1.0) -> Dict[str, torch.Tensor]:
        if num_samples == 1:
            return self._forward_greedy(coords)

        B, N, _ = coords.shape
        device = coords.device
        node_emb, graph_emb = self.encode(coords)
        best_tour = None
        best_len = torch.full((B,), float("inf"), device=device)
        best_log_prob = None

        for _ in range(num_samples):
            mask = torch.zeros(B, N, dtype=torch.bool, device=device)
            tours, log_probs_list = [], []
            for t in range(N):
                first_idx = tours[0] if t > 0 else None
                last_idx = tours[-1] if t > 0 else None
                logits = self._decode_step(node_emb, graph_emb, first_idx, last_idx, mask)
                logits = logits / max(temperature, 1e-6)
                probs = torch.softmax(logits, dim=-1)
                probs = torch.nan_to_num(probs, nan=0.0).clamp(min=1e-9)
                probs = probs / probs.sum(dim=-1, keepdim=True)
                chosen = torch.multinomial(probs, 1).squeeze(1)
                tours.append(chosen)
                log_p = F.log_softmax(logits, dim=-1).gather(1, chosen.unsqueeze(1)).squeeze(1)
                log_probs_list.append(log_p)
                mask = mask.scatter(1, chosen.unsqueeze(1), True)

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

        return {"tour": best_tour, "tour_length": best_len, "log_prob_sum": best_log_prob}

    @torch.no_grad()
    def beam_search(self, coords: torch.Tensor,
                    beam_width: int = 5) -> Dict[str, torch.Tensor]:
        B, N, _ = coords.shape
        device = coords.device
        node_emb, graph_emb = self.encode(coords)

        tours_out, lengths_out, lp_out = [], [], []
        for b in range(B):
            ne = node_emb[b:b+1]
            ge = graph_emb[b:b+1]
            beams = [{"tour": [], "log_prob": 0.0,
                      "mask": torch.zeros(1, N, dtype=torch.bool, device=device)}]

            for t in range(N):
                candidates = []
                for beam in beams:
                    first_idx = torch.tensor([beam["tour"][0]], device=device) if t > 0 else None
                    last_idx = torch.tensor([beam["tour"][-1]], device=device) if t > 0 else None
                    logits = self._decode_step(ne, ge, first_idx, last_idx, beam["mask"])
                    log_probs = F.log_softmax(logits, dim=-1).squeeze(0)
                    topk = min(beam_width, (~beam["mask"].squeeze(0)).sum().item())
                    vals, idxs = torch.topk(log_probs, k=topk)
                    for lp, city in zip(vals.tolist(), idxs.tolist()):
                        new_mask = beam["mask"].scatter(1, torch.tensor([[city]], device=device), True)
                        candidates.append({
                            "tour": beam["tour"] + [city],
                            "log_prob": beam["log_prob"] + lp,
                            "mask": new_mask,
                        })
                candidates.sort(key=lambda x: x["log_prob"], reverse=True)
                beams = candidates[:beam_width]

            best = min(beams, key=lambda beam: tour_length_from_coords(
                coords[b:b+1], torch.tensor([beam["tour"]], device=device, dtype=torch.long)
            ).item())
            t_tensor = torch.tensor([best["tour"]], device=device, dtype=torch.long)
            tours_out.append(t_tensor.squeeze(0))
            lengths_out.append(tour_length_from_coords(coords[b:b+1], t_tensor).squeeze(0))
            lp_out.append(torch.tensor(best["log_prob"], device=device))

        return {
            "tour": torch.stack(tours_out),
            "tour_length": torch.stack(lengths_out),
            "log_prob_sum": torch.stack(lp_out),
        }
