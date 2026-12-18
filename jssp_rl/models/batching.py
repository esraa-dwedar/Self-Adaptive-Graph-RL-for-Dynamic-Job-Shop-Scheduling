"""Collate a list of single-graph observations into one disjoint-union batch (pure PyTorch)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class GraphBatch:
    x: torch.Tensor            # (N, F) node features
    edge_index: torch.Tensor   # (2, E) with batch offsets applied
    edge_type: torch.Tensor    # (E,)
    batch: torch.Tensor        # (N,) graph id of each node
    eligible: torch.Tensor     # (B, Jmax) global node id of each job's next operation (padded with 0)
    mask: torch.Tensor         # (B, Jmax) bool, True = selectable
    n_graphs: int


def collate(obs_list: list[dict], device: torch.device | str = "cpu") -> GraphBatch:
    xs, eis, ets, bs, elig, masks = [], [], [], [], [], []
    offset = 0
    jmax = max(len(o["mask"]) for o in obs_list)
    for b, o in enumerate(obs_list):
        n = o["x"].shape[0]
        xs.append(o["x"])
        eis.append(o["edge_index"] + offset)
        ets.append(o["edge_type"])
        bs.append(np.full(n, b, dtype=np.int64))
        j = len(o["mask"])
        e = np.zeros(jmax, dtype=np.int64); e[:j] = o["eligible_nodes"] + offset
        m = np.zeros(jmax, dtype=bool); m[:j] = o["mask"]
        elig.append(e); masks.append(m)
        offset += n
    return GraphBatch(
        x=torch.from_numpy(np.concatenate(xs)).to(device),
        edge_index=torch.from_numpy(np.concatenate(eis, axis=1)).to(device),
        edge_type=torch.from_numpy(np.concatenate(ets)).to(device),
        batch=torch.from_numpy(np.concatenate(bs)).to(device),
        eligible=torch.from_numpy(np.stack(elig)).to(device),
        mask=torch.from_numpy(np.stack(masks)).to(device),
        n_graphs=len(obs_list),
    )
