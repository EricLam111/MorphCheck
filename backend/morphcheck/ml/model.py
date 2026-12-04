"""Pure-PyTorch MeshGraphNet with Randomized Prior Functions and vectorized batched ensemble."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from morphcheck.geometry.base_mesh import BaseMesh, HOLE_CENTER_Y_MM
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


class _BatchedLinear:
    """Fused (M, K, D_in) -> (M, K, D_out) linear projection across M ensemble members."""

    def __init__(self, linears: List[nn.Linear]) -> None:
        self.w = torch.stack([m.weight.detach().t().contiguous() for m in linears], dim=0)
        self.b = torch.stack([m.bias.detach().contiguous() for m in linears], dim=0).unsqueeze(1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.w) + self.b


class _BatchedLayerNorm:
    """Vectorized LayerNorm across (M, K, D) matching nn.LayerNorm."""

    def __init__(self, norms: List[nn.LayerNorm]) -> None:
        self.eps = float(norms[0].eps)
        self.gamma = torch.stack([m.weight.detach().contiguous() for m in norms], dim=0).unsqueeze(1)
        self.beta = torch.stack([m.bias.detach().contiguous() for m in norms], dim=0).unsqueeze(1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.gamma + self.beta


class _BatchedMLP:
    """Vectorized execution of _mlp(Sequential[Linear, SiLU, Linear, Optional[LayerNorm]])."""

    def __init__(self, seqs: List[nn.Sequential]) -> None:
        self.lin1 = _BatchedLinear([s[0] for s in seqs])  # type: ignore[arg-type]
        self.lin2 = _BatchedLinear([s[2] for s in seqs])  # type: ignore[arg-type]
        self.ln = _BatchedLayerNorm([s[3] for s in seqs]) if len(seqs[0]) > 3 else None  # type: ignore[arg-type]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        y = self.lin2(F.silu(self.lin1(x)))
        if self.ln is not None:
            y = self.ln(y)
        return y


class _BatchedPrior:
    """Vectorized execution of RandomizedPriorNet across M ensemble members."""

    def __init__(self, priors: List[RandomizedPriorNet]) -> None:
        self.lin1 = _BatchedLinear([p.node_proj[0] for p in priors])  # type: ignore[arg-type]
        self.lin2 = _BatchedLinear([p.node_proj[2] for p in priors])  # type: ignore[arg-type]
        self.lin3 = _BatchedLinear([p.node_proj[4] for p in priors])  # type: ignore[arg-type]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.tanh(self.lin1(x))
        y = torch.tanh(self.lin2(y))
        return self.lin3(y)


class EnsemblePredictor:
    """Loads and runs the 5-model MeshGraphNet ensemble in a single batched pass."""

    def __init__(
        self,
        models: List[MeshGraphNet],
        norm_stats: NormStats,
        base_mesh: BaseMesh,
        device: torch.device,
    ) -> None:
        self.models = [m.to(device).eval() for m in models]
        self.num_members = len(self.models)
        self.norm_stats = norm_stats
        self.base_mesh = base_mesh
        self.device = device
        self.prior_scale = float(self.models[0].prior_scale)

        self.src = torch.from_numpy(base_mesh.edges[:, 0]).to(device=device, dtype=torch.long)
        self.dst = torch.from_numpy(base_mesh.edges[:, 1]).to(device=device, dtype=torch.long)
        self.inv_deg = compute_inv_degree(base_mesh.num_nodes, self.dst)
        self.inv_deg_b = self.inv_deg.unsqueeze(0)  # (1, N, 1)

        # Pre-cache static node masks and normalization constants on target device
        self.fixed_f = torch.from_numpy(base_mesh.fixed_node_mask.astype(np.float32)).to(device)
        self.load_f = torch.from_numpy(base_mesh.load_node_mask.astype(np.float32)).to(device)
        self.surface_f = torch.from_numpy(base_mesh.surface_node_mask.astype(np.float32)).to(device)
        self.node_mean = torch.from_numpy(norm_stats.node_mean).to(device=device, dtype=torch.float32)
        self.node_inv_std = (1.0 / torch.from_numpy(norm_stats.node_std).to(device=device, dtype=torch.float32))
        self.edge_mean = torch.from_numpy(norm_stats.edge_mean).to(device=device, dtype=torch.float32)
        self.edge_inv_std = (1.0 / torch.from_numpy(norm_stats.edge_std).to(device=device, dtype=torch.float32))

        # Stack all M ensemble members into fused batched tensors (zero weight changes)
        self._node_enc = _BatchedMLP([m.node_encoder for m in self.models])
        self._edge_enc = _BatchedMLP([m.edge_encoder for m in self.models])
        self._blocks = [
            (
                _BatchedMLP([m.blocks[i].edge_mlp for m in self.models]),
                _BatchedMLP([m.blocks[i].node_mlp for m in self.models]),
            )
            for i in range(self.models[0].num_layers)
        ]
        self._decoder = _BatchedMLP([m.decoder for m in self.models])
        self._prior = _BatchedPrior([m.prior for m in self.models])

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

    def _build_normalized_features(
        self,
        coords: np.ndarray,
        tip_load: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        coords_t = torch.as_tensor(coords, device=self.device, dtype=torch.float32)
        n = coords_t.shape[0]
        x = coords_t[:, 0]
        y = coords_t[:, 1]
        z = coords_t[:, 2]
        dist_origin = torch.sqrt(x * x + y * y)
        dist_hole = torch.sqrt((y - HOLE_CENTER_Y_MM) ** 2 + z * z)
        load_col = torch.full((n,), float(tip_load) / 1000.0, device=self.device, dtype=torch.float32)

        nf_raw = torch.stack(
            [
                x / 100.0,
                y / 100.0,
                z / 40.0,
                self.fixed_f,
                self.load_f,
                self.surface_f,
                load_col,
                dist_origin / 100.0,
                dist_hole / 40.0,
            ],
            dim=1,
        )

        rel = coords_t[self.dst] - coords_t[self.src]
        length = torch.linalg.vector_norm(rel, dim=1, keepdim=True)
        ef_raw = torch.cat([rel, length], dim=1)

        nf = (nf_raw - self.node_mean) * self.node_inv_std
        ef = (ef_raw - self.edge_mean) * self.edge_inv_std
        return nf, ef

    @torch.inference_mode()
    def predict(self, coords: np.ndarray, tip_load: float) -> EnsemblePrediction:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        nf, ef = self._build_normalized_features(coords, tip_load)
        m = self.num_members

        # Broadcast input features once across M ensemble members
        nf_b = nf.unsqueeze(0).expand(m, -1, -1)
        ef_b = ef.unsqueeze(0).expand(m, -1, -1)

        h = self._node_enc(nf_b)
        e = self._edge_enc(ef_b)

        for edge_mlp, node_mlp in self._blocks:
            edge_in = torch.cat([e, h[:, self.src, :], h[:, self.dst, :]], dim=-1)
            e = e + edge_mlp(edge_in)

            agg = torch.zeros_like(h)
            agg.index_add_(1, self.dst, e)
            agg = agg * self.inv_deg_b

            h = h + node_mlp(torch.cat([h, agg], dim=-1))

        # Shared edge aggregation for randomized prior
        prior_edge_agg = torch.zeros((nf.shape[0], ef.shape[1]), device=self.device, dtype=nf.dtype)
        prior_edge_agg.index_add_(0, self.dst, ef)
        prior_edge_agg = prior_edge_agg * self.inv_deg
        prior_in = torch.cat([nf, prior_edge_agg], dim=-1).unsqueeze(0).expand(m, -1, -1)

        raw = self._decoder(h) + self.prior_scale * self._prior(prior_in)
        vm_stack = F.softplus(raw[:, :, 0]) * self.norm_stats.vm_scale      # (M, N)
        disp_stack = raw[:, :, 1:] * self.norm_stats.disp_scale             # (M, N, 3)

        mean_vm = vm_stack.mean(dim=0)
        std_vm = vm_stack.std(dim=0, unbiased=False)
        mean_disp = disp_stack.mean(dim=0)
        member_peaks = vm_stack.max(dim=1).values                           # (M,)

        scalars = torch.stack(
            [
                mean_vm.max(),
                member_peaks[0],
                member_peaks.std(unbiased=False),
                std_vm.max(),
            ]
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        s_cpu = scalars.cpu().tolist()
        point_peak = float(s_cpu[0])
        uncalibrated_peak = float(s_cpu[1])
        raw_uncertainty = float(s_cpu[2]) + 0.25 * float(s_cpu[3])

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

    @torch.inference_mode()
    def predict_sequential(self, coords: np.ndarray, tip_load: float) -> EnsemblePrediction:
        """Reference sequential forward pass retained for numerical equivalence testing."""
        t0 = time.perf_counter()
        nf_np, ef_np = build_raw_graph_features(self.base_mesh, coords, tip_load)
        nf, ef = normalize_graph_tensors(nf_np, ef_np, self.norm_stats, self.device)

        vm_preds: List[torch.Tensor] = []
        disp_preds: List[torch.Tensor] = []
        for m in self.models:
            out = m(nf, ef, self.src, self.dst, self.inv_deg)
            vm_preds.append(out[:, 0] * self.norm_stats.vm_scale)
            disp_preds.append(out[:, 1:] * self.norm_stats.disp_scale)

        vm_stack = torch.stack(vm_preds, dim=0)
        disp_stack = torch.stack(disp_preds, dim=0)
        mean_vm = vm_stack.mean(dim=0)
        std_vm = vm_stack.std(dim=0, unbiased=False)
        mean_disp = disp_stack.mean(dim=0)
        member_peaks = vm_stack.max(dim=1).values

        point_peak = float(mean_vm.max().item())
        uncalibrated_peak = float(member_peaks[0].item())
        raw_uncertainty = float(member_peaks.std(unbiased=False).item()) + 0.25 * float(std_vm.max().item())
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
