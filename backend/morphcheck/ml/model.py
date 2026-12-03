"""Pure-PyTorch MeshGraphNet with Randomized Prior Functions and batched 5-model ensemble."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from morphcheck.geometry.base_mesh import BaseMesh
from morphcheck.ml.features import (
    EDGE_FEAT_DIM,
    NODE_FEAT_DIM,
    OUTPUT_DIM,
    NormStats,
    build_raw_graph_features,
    normalize_graph_tensors,
)


def _mlp(in_dim: int, hidden_dim: int, out_dim: int, layer_norm: bool = True) -> nn.Sequential:
    layers: List[nn.Module] = [
        nn.Linear(in_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, out_dim),
    ]
    if layer_norm:
        layers.append(nn.LayerNorm(out_dim))
    return nn.Sequential(*layers)


class MessagePassingBlock(nn.Module):
    """Residual MeshGraphNet message-passing block using pure-PyTorch index_add_."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.edge_mlp = _mlp(3 * hidden_dim, hidden_dim, hidden_dim, layer_norm=True)
        self.node_mlp = _mlp(2 * hidden_dim, hidden_dim, hidden_dim, layer_norm=True)

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        inv_deg: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        edge_in = torch.cat([e, h[src], h[dst]], dim=-1)
        e_new = e + self.edge_mlp(edge_in)

        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, e_new)
        agg = agg * inv_deg

        node_in = torch.cat([h, agg], dim=-1)
        h_new = h + self.node_mlp(node_in)
        return h_new, e_new


class RandomizedPriorNet(nn.Module):
    """Frozen random prior network (Osband et al.) driving epistemic spread on OOD meshes."""

    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.node_proj = nn.Sequential(
            nn.Linear(node_dim + edge_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, OUTPUT_DIM),
        )
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(
        self,
        node_feats: torch.Tensor,
        edge_feats: torch.Tensor,
        dst: torch.Tensor,
        inv_deg: torch.Tensor,
    ) -> torch.Tensor:
        edge_agg = torch.zeros(
            (node_feats.shape[0], edge_feats.shape[1]),
            device=node_feats.device,
            dtype=node_feats.dtype,
        )
        edge_agg.index_add_(0, dst, edge_feats)
        edge_agg = edge_agg * inv_deg
        return self.node_proj(torch.cat([node_feats, edge_agg], dim=-1))


class MeshGraphNet(nn.Module):
    """Lightweight pure-PyTorch MeshGraphNet for 3D stress field & displacement prediction."""

    def __init__(
        self,
        node_dim: int = NODE_FEAT_DIM,
        edge_dim: int = EDGE_FEAT_DIM,
        hidden_dim: int = 64,
        num_layers: int = 4,
        prior_scale: float = 0.25,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.prior_scale = prior_scale

        self.node_encoder = _mlp(node_dim, hidden_dim, hidden_dim, layer_norm=True)
        self.edge_encoder = _mlp(edge_dim, hidden_dim, hidden_dim, layer_norm=True)
        self.blocks = nn.ModuleList([MessagePassingBlock(hidden_dim) for _ in range(num_layers)])
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, OUTPUT_DIM),
        )
        self.prior = RandomizedPriorNet(node_dim, edge_dim, hidden_dim=32)

    def forward(
        self,
        node_feats: torch.Tensor,
        edge_feats: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        inv_deg: torch.Tensor,
    ) -> torch.Tensor:
        h = self.node_encoder(node_feats)
        e = self.edge_encoder(edge_feats)
        for block in self.blocks:
            h, e = block(h, e, src, dst, inv_deg)
        raw = self.decoder(h) + self.prior_scale * self.prior(node_feats, edge_feats, dst, inv_deg)
        # Ensure predicted von Mises stress (col 0) is strictly positive
        vm = F.softplus(raw[:, :1])
        disp = raw[:, 1:]
        return torch.cat([vm, disp], dim=-1)


@dataclass
class EnsemblePrediction:
    mean_von_mises: np.ndarray        # (N,) MPa
    std_von_mises: np.ndarray         # (N,) MPa (per-node Raw Uncertainty)
    mean_displacement: np.ndarray     # (N, 3) mm
    member_peaks: np.ndarray          # (M,) MPa
    point_peak_mpa: float             # peak of mean Stress Field
    uncalibrated_peak_mpa: float      # member #0 peak (uncalibrated baseline)
    raw_uncertainty_mpa: float        # scalar Raw Uncertainty u_hat(x)
    inference_ms: float               # wall-clock inference latency


def compute_inv_degree(num_nodes: int, dst: torch.Tensor) -> torch.Tensor:
    deg = torch.zeros((num_nodes, 1), device=dst.device, dtype=torch.float32)
    ones = torch.ones((dst.shape[0], 1), device=dst.device, dtype=torch.float32)
    deg.index_add_(0, dst, ones)
    return 1.0 / torch.clamp(deg, min=1.0)


class EnsemblePredictor:
    """Loads and runs the 5-model MeshGraphNet ensemble under torch.inference_mode()."""

    def __init__(
        self,
        models: List[MeshGraphNet],
        norm_stats: NormStats,
        base_mesh: BaseMesh,
        device: torch.device,
    ) -> None:
        self.models = [m.to(device).eval() for m in models]
        self.norm_stats = norm_stats
        self.base_mesh = base_mesh
        self.device = device
        self.src = torch.from_numpy(base_mesh.edges[:, 0]).to(device=device, dtype=torch.long)
        self.dst = torch.from_numpy(base_mesh.edges[:, 1]).to(device=device, dtype=torch.long)
        self.inv_deg = compute_inv_degree(base_mesh.num_nodes, self.dst)

    @classmethod
    def load(
        cls,
        ckpt_path: str | Path,
        base_mesh: BaseMesh,
        device: str | torch.device = "cpu",
    ) -> "EnsemblePredictor":
        dev = torch.device(device)
        payload = torch.load(ckpt_path, map_location=dev, weights_only=False)
        cfg = payload["model_config"]
        stats = NormStats.from_dict(payload["norm_stats"])
        models: List[MeshGraphNet] = []
        for state_dict in payload["member_state_dicts"]:
            m = MeshGraphNet(
                node_dim=cfg["node_dim"],
                edge_dim=cfg["edge_dim"],
                hidden_dim=cfg["hidden_dim"],
                num_layers=cfg["num_layers"],
                prior_scale=cfg["prior_scale"],
            )
            m.load_state_dict(state_dict)
            models.append(m)
        return cls(models=models, norm_stats=stats, base_mesh=base_mesh, device=dev)

    @torch.inference_mode()
    def predict(self, coords: np.ndarray, tip_load: float) -> EnsemblePrediction:
        t0 = time.perf_counter()
        nf_np, ef_np = build_raw_graph_features(self.base_mesh, coords, tip_load)
        nf, ef = normalize_graph_tensors(nf_np, ef_np, self.norm_stats, self.device)

        vm_preds: List[torch.Tensor] = []
        disp_preds: List[torch.Tensor] = []
        for m in self.models:
            out = m(nf, ef, self.src, self.dst, self.inv_deg)
            vm_preds.append(out[:, 0] * self.norm_stats.vm_scale)
            disp_preds.append(out[:, 1:] * self.norm_stats.disp_scale)

        vm_stack = torch.stack(vm_preds, dim=0)        # (M, N)
        disp_stack = torch.stack(disp_preds, dim=0)    # (M, N, 3)

        mean_vm = vm_stack.mean(dim=0)
        std_vm = vm_stack.std(dim=0, unbiased=False)
        mean_disp = disp_stack.mean(dim=0)
        member_peaks = vm_stack.max(dim=1).values      # (M,)

        point_peak = float(mean_vm.max().item())
        uncalibrated_peak = float(member_peaks[0].item())
        peak_std = float(member_peaks.std(unbiased=False).item())
        max_node_std = float(std_vm.max().item())
        raw_uncertainty = peak_std + 0.25 * max_node_std

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return EnsemblePrediction(
            mean_von_mises=mean_vm.cpu().numpy().astype(np.float32),
            std_von_mises=std_vm.cpu().numpy().astype(np.float32),
            mean_displacement=mean_disp.cpu().numpy().astype(np.float32),
            member_peaks=member_peaks.cpu().numpy().astype(np.float32),
            point_peak_mpa=point_peak,
            uncalibrated_peak_mpa=uncalibrated_peak,
            raw_uncertainty_mpa=raw_uncertainty,
            inference_ms=elapsed_ms,
        )
