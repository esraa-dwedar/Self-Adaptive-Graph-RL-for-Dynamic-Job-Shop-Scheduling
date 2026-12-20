"""Actor-critic with a swappable node encoder.

* ``encoder="gnn"`` : relational message passing over the disjunctive graph (mean aggregation per
                      edge type, residual + LayerNorm). Mean aggregation keeps activations scale-free
                      so a policy trained on small instances transfers to larger ones.
* ``encoder="mlp"`` : node-wise MLP on the same features, NO message passing. This is the
                      "RL without GNN" baseline / ablation. Everything else (pointer head, critic,
                      PPO, features) is identical, so the comparison is controlled.
* ``aggregation="sum"`` replaces the per-relation neighbour mean by a sum (default "mean").
* ``use_machine_edges=False`` drops the machine-sharing edges (ablation of the disjunctive arcs).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..env import EDGE_MACH, N_EDGE_TYPES, feature_dim
from .batching import GraphBatch


def scatter_mean(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros(n, src.shape[1], device=src.device, dtype=src.dtype).index_add_(0, index, src)
    cnt = torch.zeros(n, device=src.device, dtype=src.dtype).index_add_(0, index, torch.ones_like(index, dtype=src.dtype))
    return out / cnt.clamp(min=1).unsqueeze(1)


def scatter_max(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.full((n, src.shape[1]), -1e9, device=src.device, dtype=src.dtype)
    return out.scatter_reduce(0, index.unsqueeze(1).expand_as(src), src, reduce="amax", include_self=True)


class RelGNNLayer(nn.Module):
    def __init__(self, dim: int, n_edge_types: int = N_EDGE_TYPES):
        super().__init__()
        self.self_lin = nn.Linear(dim, dim)
        self.rel_lins = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(n_edge_types))
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, rel_edges):
        out = self.self_lin(h)
        for lin, (src, dst, inv_deg) in zip(self.rel_lins, rel_edges):
            if src.numel() == 0:
                continue
            agg = torch.zeros_like(h).index_add_(0, dst, h[src]) * inv_deg.unsqueeze(1)
            out = out + lin(agg)
        return self.norm(h + self.mlp(F.relu(out)))


class ActorCritic(nn.Module):
    def __init__(self, encoder: str = "gnn", hidden: int = 64, layers: int = 3,
                 use_machine_edges: bool = True, feature_set: str = "full",
                 aggregation: str = "mean"):
        super().__init__()
        assert aggregation in ("mean", "sum")
        self.aggregation = aggregation
        self.feature_set = feature_set
        in_dim = feature_dim(feature_set)
        assert encoder in ("gnn", "mlp")
        self.encoder_kind, self.use_machine_edges = encoder, use_machine_edges
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU())
        if encoder == "gnn":
            self.layers = nn.ModuleList(RelGNNLayer(hidden) for _ in range(layers))
        else:
            self.layers = nn.ModuleList(
                nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.LayerNorm(hidden)) for _ in range(layers))
        self.actor = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.critic = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def _relation_edges(self, b: GraphBatch):
        rels = []
        for t in range(N_EDGE_TYPES):
            if t == EDGE_MACH and not self.use_machine_edges:
                sel = torch.zeros_like(b.edge_type, dtype=torch.bool)
            else:
                sel = b.edge_type == t
            src, dst = b.edge_index[0][sel], b.edge_index[1][sel]
            deg = torch.zeros(b.x.shape[0], device=b.x.device).index_add_(0, dst, torch.ones_like(dst, dtype=torch.float))
            # "mean": divide by in-degree (size-independent scale, the main experiment's setting).
            # "sum": plain sum over neighbours (can count/accumulate, e.g. total remaining work; the scale
            # grows with the number of neighbours, which LayerNorm in each layer must absorb).
            inv = torch.ones_like(deg) if self.aggregation == "sum" else 1.0 / deg.clamp(min=1.0)
            rels.append((src, dst, inv))
        return rels

    def encode(self, b: GraphBatch) -> torch.Tensor:
        h = self.inp(b.x)
        if self.encoder_kind == "gnn":
            rels = self._relation_edges(b)
            for layer in self.layers:
                h = layer(h, rels)
        else:
            for layer in self.layers:
                h = h + layer(h)
        return h

    def forward(self, b: GraphBatch):
        """Return masked logits (B, Jmax) and state values (B,)."""
        h = self.encode(b)
        g_mean = scatter_mean(h, b.batch, b.n_graphs)
        g_max = scatter_max(h, b.batch, b.n_graphs)
        cand = h[b.eligible]                                        # (B, Jmax, H)
        ctx = g_mean.unsqueeze(1).expand_as(cand)
        logits = self.actor(torch.cat([cand, ctx], dim=-1)).squeeze(-1)
        logits = logits.masked_fill(~b.mask, -1e9)
        value = self.critic(torch.cat([g_mean, g_max], dim=-1)).squeeze(-1)
        return logits, value


def build_policy(cfg: dict) -> ActorCritic:
    return ActorCritic(encoder=cfg.get("encoder", "gnn"), hidden=cfg.get("hidden", 64),
                       layers=cfg.get("layers", 3), use_machine_edges=cfg.get("use_machine_edges", True),
                       feature_set=cfg.get("feature_set", "full"),
                       aggregation=cfg.get("aggregation", "mean"))
