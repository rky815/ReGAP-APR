from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import Dataset

GAP_BUCKET_BOUNDARIES = [1.0, 6.0, 24.0]


def build_real_t_value_arrays(pm25_raw: np.ndarray, observed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:

    pm25_nonan = np.nan_to_num(pm25_raw, nan=0.0).astype(np.float32)
    t_value_masked = np.where(observed, pm25_nonan, 0.0).astype(np.float32)
    t_obs_mask = observed.astype(np.float32)
    return t_value_masked, t_obs_mask


class GraphWindowDataset(Dataset):
    def __init__(self, features, aux_raw, target, baseline, neighbor_frac, gap_extension, t_value_masked, t_obs_mask, mask, indices, seq_len):
        self.features = features
        self.aux_raw = aux_raw
        self.target = target
        self.baseline = baseline
        self.neighbor_frac = neighbor_frac
        self.gap_extension = gap_extension
        self.t_value_masked = t_value_masked
        self.t_obs_mask = t_obs_mask
        self.mask = mask
        self.indices = indices
        self.seq_len = seq_len

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        t = self.indices[idx]
        x = self.features[t - self.seq_len : t]
        aux = self.aux_raw[t - self.seq_len : t]
        y = self.target[t]
        b = self.baseline[t]
        nf = self.neighbor_frac[t]
        ge = self.gap_extension[t]
        tv = self.t_value_masked[t]
        tm = self.t_obs_mask[t]
        m = self.mask[t]
        return (
            torch.from_numpy(x).float(),
            torch.from_numpy(aux).float(),
            torch.from_numpy(y).float(),
            torch.from_numpy(b).float(),
            torch.from_numpy(nf).float(),
            torch.from_numpy(ge).float(),
            torch.from_numpy(tv).float(),
            torch.from_numpy(tm).float(),
            torch.from_numpy(m).float(),
        )


class ReGAP(nn.Module):
    def __init__(
        self, input_dim, hidden_dim, num_layers, dropout, adjacency, reliability, bearing, distance_km,
        mask_start_idx, mask_dim, propagation_mode, alpha, initial_missing_mix, fixed_missing_mix,
        gap_bucket_boundaries: list[float], t_value_mean: float, t_value_std: float,
    ):
        super().__init__()
        self.mask_start_idx = mask_start_idx
        self.mask_dim = mask_dim
        self.propagation_mode = propagation_mode
        self.alpha = alpha
        self.t_value_mean = t_value_mean
        self.t_value_std = t_value_std if t_value_std > 1e-6 else 1.0

        gru_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True, dropout=gru_dropout)
        self.register_buffer("adjacency", adjacency)
        self.register_buffer("reliability", reliability)
        self.register_buffer("bearing", bearing)
        self.register_buffer("distance_km", distance_km)
        self.register_buffer("gap_bucket_boundaries", torch.tensor(gap_bucket_boundaries, dtype=torch.float32))
        self.reliability_proj = nn.Sequential(nn.Linear(reliability.shape[1], hidden_dim), nn.ReLU())
        self.edge_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1), nn.Sigmoid(),
        )
        self.fixed_missing_mix = fixed_missing_mix
        self.mix_logit = nn.Parameter(torch.tensor(self._inv_sigmoid(initial_missing_mix), dtype=torch.float32))

        bucket_dim = hidden_dim // 2
        self.gap_mlp = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, hidden_dim))
        self.gap_bucket_embed = nn.Embedding(4, bucket_dim)
        self.hop_weight = nn.Sequential(nn.Linear(hidden_dim + bucket_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 3))


        self.t_value_proj = nn.Sequential(nn.Linear(2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))


        self.graph_proj = nn.Linear(hidden_dim * 3, hidden_dim)
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1))

    @staticmethod
    def _inv_sigmoid(p: float) -> float:
        import math
        p = min(max(p, 1e-4), 1.0 - 1e-4)
        return math.log(p / (1.0 - p))

    def _in_window_gap(self, pm25_mask_window: torch.Tensor) -> torch.Tensor:
        miss = (pm25_mask_window < 0.5).flip(1).float()
        cumprod = miss.cumprod(dim=1)
        return cumprod.sum(dim=1)

    def build_wind_adj(self, wind_speed, wind_dir):
        transport_dir = (wind_dir + 180.0) % 360.0
        delta = torch.deg2rad(self.bearing.unsqueeze(0) - transport_dir.unsqueeze(-1))
        align = torch.cos(delta)
        speed_scale = 1.0 + torch.clamp(wind_speed.unsqueeze(-1) / 10.0, 0.0, 1.5)
        wind_weight = torch.exp(self.alpha * align) * speed_scale / self.distance_km.unsqueeze(0).clamp_min(1.0)
        wind_weight = wind_weight * (self.adjacency.unsqueeze(0) > 0).float()
        wind_weight = wind_weight / wind_weight.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return wind_weight

    def _aggregate(self, dyn_adj, h_rel, gap_feat_final):
        z1 = torch.einsum("bij,bjf->bif", dyn_adj, h_rel)
        z2 = torch.einsum("bij,bjf->bif", dyn_adj, z1)
        z3 = torch.einsum("bij,bjf->bif", dyn_adj, z2)
        if self.propagation_mode == "adaptive":
            beta = torch.softmax(self.hop_weight(gap_feat_final), dim=-1)
            return beta[..., 0:1] * z1 + beta[..., 1:2] * z2 + beta[..., 2:3] * z3
        if self.propagation_mode == "mean":
            return (z1 + z2 + z3) / 3.0
        if self.propagation_mode == "fixed1":
            return z1
        if self.propagation_mode == "fixed2":
            return z2
        if self.propagation_mode == "fixed3":
            return z3
        raise ValueError(f"Unknown propagation mode: {self.propagation_mode}")

    def _t_value_aggregate(self, dyn_adj: torch.Tensor, t_embed: torch.Tensor) -> torch.Tensor:


        num_nodes = dyn_adj.shape[-1]
        eye = torch.eye(num_nodes, device=dyn_adj.device, dtype=dyn_adj.dtype).unsqueeze(0)
        dyn_adj_no_self = dyn_adj * (1.0 - eye)
        assert torch.allclose(
            torch.diagonal(dyn_adj_no_self, dim1=-2, dim2=-1), torch.zeros(num_nodes, device=dyn_adj.device)
        ), "leakage guard failed: t-value aggregation adjacency must have an exactly-zero diagonal"
        dyn_adj_no_self = dyn_adj_no_self / dyn_adj_no_self.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return torch.einsum("bij,bjf->bif", dyn_adj_no_self, t_embed)

    def forward(self, x: torch.Tensor, aux_raw: torch.Tensor, gap_extension: torch.Tensor,
                t_value_masked: torch.Tensor, t_obs_mask: torch.Tensor):
        batch, seq_len, num_nodes, feat_dim = x.shape
        current_mask = x[:, -1, :, self.mask_start_idx : self.mask_start_idx + self.mask_dim]
        node_obs = current_mask.mean(dim=-1, keepdim=True)
        pm25_mask_window = x[:, :, :, self.mask_start_idx]

        in_window_gap = self._in_window_gap(pm25_mask_window)
        seq_len_f = float(seq_len)
        gap_continuous = torch.where(in_window_gap < seq_len_f - 0.5, in_window_gap, seq_len_f + gap_extension)
        gap_log = torch.log1p(gap_continuous)

        gap_feat = self.gap_mlp(gap_log.unsqueeze(-1))
        gap_bucket = torch.bucketize(gap_continuous, self.gap_bucket_boundaries)
        bucket_embed = self.gap_bucket_embed(gap_bucket)
        gap_feat_final = torch.cat([gap_feat, bucket_embed], dim=-1)

        wind_speed = aux_raw[:, -1, :, 0]
        wind_dir = aux_raw[:, -1, :, 1]

        x_in = x.permute(0, 2, 1, 3).reshape(batch * num_nodes, seq_len, feat_dim)
        _, h = self.gru(x_in)
        h = h[-1].reshape(batch, num_nodes, -1)

        rel_embed = self.reliability_proj(self.reliability).unsqueeze(0).expand(batch, -1, -1)
        h_rel = h + rel_embed

        hi = h_rel.unsqueeze(2).expand(-1, -1, num_nodes, -1)
        hj = h_rel.unsqueeze(1).expand(-1, num_nodes, -1, -1)
        oi = node_obs.unsqueeze(2).expand(-1, -1, num_nodes, -1)
        oj = node_obs.unsqueeze(1).expand(-1, num_nodes, -1, -1)
        gate = self.edge_gate(torch.cat([hi, hj, oi, oj], dim=-1)).squeeze(-1)

        base_adj = self.adjacency.unsqueeze(0).expand(batch, -1, -1)
        miss_adj = base_adj * gate
        miss_adj = miss_adj / miss_adj.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        wind_adj = self.build_wind_adj(wind_speed, wind_dir)
        if self.fixed_missing_mix is None:
            mix = torch.sigmoid(self.mix_logit)
        else:
            mix = torch.full((1, 1, 1), float(self.fixed_missing_mix), device=h_rel.device)
        dyn_adj = mix * miss_adj + (1.0 - mix) * wind_adj
        dyn_adj = dyn_adj / dyn_adj.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        agg = self._aggregate(dyn_adj, h_rel, gap_feat_final)


        t_value_norm = (t_value_masked - self.t_value_mean) / self.t_value_std
        t_value_norm = t_value_norm * t_obs_mask
        t_feat_raw = torch.stack([t_value_norm, t_obs_mask], dim=-1)
        t_embed = self.t_value_proj(t_feat_raw)
        t_agg = self._t_value_aggregate(dyn_adj, t_embed)


        fused = self.graph_proj(torch.cat([h_rel, agg, t_agg], dim=-1))
        residual_pred = self.head(fused).squeeze(-1)
        return residual_pred, gap_log
