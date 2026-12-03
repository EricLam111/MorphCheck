"""Shared node and edge feature construction for MeshGraphNet."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch

from morphcheck.config import BracketParams, YIELD_STRENGTH_MPA
from morphcheck.geometry.base_mesh import BaseMesh, HOLE_CENTER_Y_MM


NODE_FEAT_DIM: int = 9
EDGE_FEAT_DIM: int = 4
OUTPUT_DIM: int = 4  # [von_mises, ux, uy, uz]


@dataclass
class NormStats:
    """Normalization constants computed strictly on the training split."""

    node_mean: np.ndarray     # (9,)
    node_std: np.ndarray      # (9,)
    edge_mean: np.ndarray     # (4,)
    edge_std: np.ndarray      # (4,)
    vm_scale: float           # MPa scale (e.g. training std / yield)
    disp_scale: float         # mm scale

    def to_dict(self) -> Dict[str, object]:
        return {
            "node_mean": self.node_mean.tolist(),
            "node_std": self.node_std.tolist(),
            "edge_mean": self.edge_mean.tolist(),
            "edge_std": self.edge_std.tolist(),
            "vm_scale": float(self.vm_scale),
            "disp_scale": float(self.disp_scale),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "NormStats":
        return cls(
            node_mean=np.array(d["node_mean"], dtype=np.float32),
            node_std=np.array(d["node_std"], dtype=np.float32),
            edge_mean=np.array(d["edge_mean"], dtype=np.float32),
            edge_std=np.array(d["edge_std"], dtype=np.float32),
            vm_scale=float(d["vm_scale"]),
            disp_scale=float(d["disp_scale"]),
        )


def build_raw_graph_features(
    base_mesh: BaseMesh,
    coords: np.ndarray,
    tip_load: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute raw node features (N, 9) and edge features (E, 4) from mesh coordinates & BCs.

    No input slider min/max bounds are leaked into features; all geometric cues are
    derived directly from the 3D mesh coordinates and boundary condition masks.
    """
    coords_f = coords.astype(np.float32)
    n = coords_f.shape[0]

    # Geometric distance cues derived purely from 3D coordinates:
    # 1) Distance to inner bend corner region (approximated by min(x, y) around bend)
    x = coords_f[:, 0]
    y = coords_f[:, 1]
    z = coords_f[:, 2]
    dist_origin = np.sqrt(x * x + y * y)
    dist_hole = np.sqrt((y - HOLE_CENTER_Y_MM) ** 2 + z * z)

    node_feats = np.column_stack(
        [
            x / 100.0,
            y / 100.0,
            z / 40.0,
            base_mesh.fixed_node_mask.astype(np.float32),
            base_mesh.load_node_mask.astype(np.float32),
            base_mesh.surface_node_mask.astype(np.float32),
            np.full(n, float(tip_load) / 1000.0, dtype=np.float32),
            dist_origin / 100.0,
            dist_hole / 40.0,
        ]
    ).astype(np.float32)

    src = base_mesh.edges[:, 0]
    dst = base_mesh.edges[:, 1]
    rel = coords_f[dst] - coords_f[src]  # (E, 3)
    length = np.linalg.norm(rel, axis=1, keepdims=True)
    edge_feats = np.concatenate([rel, length], axis=1).astype(np.float32)

    return node_feats, edge_feats


def compute_norm_stats(
    base_mesh: BaseMesh,
    coords_all: np.ndarray,
    params_all: np.ndarray,
    vm_all: np.ndarray,
    disp_all: np.ndarray,
) -> NormStats:
    """Compute feature and target normalization statistics on the training split only."""
    n_samples = coords_all.shape[0]
    node_sum = np.zeros(NODE_FEAT_DIM, dtype=np.float64)
    node_sq = np.zeros(NODE_FEAT_DIM, dtype=np.float64)
    edge_sum = np.zeros(EDGE_FEAT_DIM, dtype=np.float64)
    edge_sq = np.zeros(EDGE_FEAT_DIM, dtype=np.float64)
    total_nodes = 0
    total_edges = 0

    for i in range(n_samples):
        nf, ef = build_raw_graph_features(base_mesh, coords_all[i], float(params_all[i, 4]))
        node_sum += nf.sum(axis=0)
        node_sq += (nf * nf).sum(axis=0)
        edge_sum += ef.sum(axis=0)
        edge_sq += (ef * ef).sum(axis=0)
        total_nodes += nf.shape[0]
        total_edges += ef.shape[0]

    node_mean = (node_sum / total_nodes).astype(np.float32)
    node_std = np.sqrt(np.maximum(node_sq / total_nodes - node_mean ** 2, 1e-6)).astype(np.float32)
    edge_mean = (edge_sum / total_edges).astype(np.float32)
    edge_std = np.sqrt(np.maximum(edge_sq / total_edges - edge_mean ** 2, 1e-6)).astype(np.float32)

    vm_scale = float(max(np.percentile(vm_all, 95), YIELD_STRENGTH_MPA * 0.25))
    disp_scale = float(max(np.std(disp_all), 1e-3))

    return NormStats(
        node_mean=node_mean,
        node_std=node_std,
        edge_mean=edge_mean,
        edge_std=edge_std,
        vm_scale=vm_scale,
        disp_scale=disp_scale,
    )


def normalize_graph_tensors(
    node_feats: np.ndarray,
    edge_feats: np.ndarray,
    stats: NormStats,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    nf = (node_feats - stats.node_mean) / stats.node_std
    ef = (edge_feats - stats.edge_mean) / stats.edge_std
    return (
        torch.from_numpy(nf).to(device=device, dtype=torch.float32),
        torch.from_numpy(ef).to(device=device, dtype=torch.float32),
    )


def params_from_array(row: np.ndarray) -> BracketParams:
    return BracketParams(
        wall_thickness=float(row[0]),
        fillet_radius=float(row[1]),
        flange_length=float(row[2]),
        hole_radius=float(row[3]),
        tip_load=float(row[4]),
    )
