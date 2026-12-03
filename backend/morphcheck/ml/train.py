"""Train the 5-model pure-PyTorch MeshGraphNet Deep Ensemble."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from morphcheck.geometry.base_mesh import BaseMesh
from morphcheck.ml.features import (
    EDGE_FEAT_DIM,
    NODE_FEAT_DIM,
    NormStats,
    build_raw_graph_features,
    compute_norm_stats,
)
from morphcheck.ml.model import MeshGraphNet, compute_inv_degree


def _precompute_tensors(
    base_mesh: BaseMesh,
    split_npz: Dict[str, np.ndarray],
    stats: NormStats,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute normalized (S, N, 9), (S, E, 4), (S, N), (S, N, 3) tensors."""
    coords_all = split_npz["coords"]
    params_all = split_npz["params"]
    vm_all = split_npz["von_mises"]
    disp_all = split_npz["displacement"]
    s = coords_all.shape[0]
    n = base_mesh.num_nodes
    e = base_mesh.edges.shape[0]

    nf_all = np.empty((s, n, NODE_FEAT_DIM), dtype=np.float32)
    ef_all = np.empty((s, e, EDGE_FEAT_DIM), dtype=np.float32)
    for i in range(s):
        nf, ef = build_raw_graph_features(base_mesh, coords_all[i], float(params_all[i, 4]))
        nf_all[i] = (nf - stats.node_mean) / stats.node_std
        ef_all[i] = (ef - stats.edge_mean) / stats.edge_std

    vm_norm = (vm_all / stats.vm_scale).astype(np.float32)
    disp_norm = (disp_all / stats.disp_scale).astype(np.float32)
    return (
        torch.from_numpy(nf_all),
        torch.from_numpy(ef_all),
        torch.from_numpy(vm_norm),
        torch.from_numpy(disp_norm),
    )


def _batch_disjoint_graphs(
    nf_b: torch.Tensor,
    ef_b: torch.Tensor,
    src_single: torch.Tensor,
    dst_single: torch.Tensor,
    inv_deg_single: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack B identical-topology graphs into one disjoint batched graph."""
    b, n, _ = nf_b.shape
    offsets = (torch.arange(b, device=nf_b.device, dtype=torch.long) * n).unsqueeze(1)
    src_b = (src_single.unsqueeze(0) + offsets).reshape(-1)
    dst_b = (dst_single.unsqueeze(0) + offsets).reshape(-1)
    inv_deg_b = inv_deg_single.repeat(b, 1)
    return nf_b.reshape(b * n, -1), ef_b.reshape(-1, ef_b.shape[-1]), src_b, dst_b, inv_deg_b


def train_ensemble(
    data_dir: str | Path,
    ckpt_dir: str | Path,
    num_members: int = 5,
    epochs: int = 80,
    batch_size: int = 8,
    lr: float = 2e-3,
    hidden_dim: int = 48,
    num_layers: int = 3,
    prior_scale: float = 0.25,
    device_str: str = "auto",
    seed: int = 100,
) -> Path:
    data_path = Path(data_dir)
    ckpt_path = Path(ckpt_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    base_mesh = BaseMesh.load(data_path / "base_mesh.npz")
    train_npz = dict(np.load(data_path / "train.npz"))

    stats = compute_norm_stats(
        base_mesh=base_mesh,
        coords_all=train_npz["coords"],
        params_all=train_npz["params"],
        vm_all=train_npz["von_mises"],
        disp_all=train_npz["displacement"],
    )
    nf_all, ef_all, vm_all, disp_all = _precompute_tensors(base_mesh, train_npz, stats)
    n_train = nf_all.shape[0]
    n_nodes = base_mesh.num_nodes

    src_single = torch.from_numpy(base_mesh.edges[:, 0]).to(device=device, dtype=torch.long)
    dst_single = torch.from_numpy(base_mesh.edges[:, 1]).to(device=device, dtype=torch.long)
    inv_deg_single = compute_inv_degree(n_nodes, dst_single)

    print(
        f"Training {num_members}-model MeshGraphNet ensemble on {device} "
        f"(train={n_train}, nodes={n_nodes}, hidden={hidden_dim}, layers={num_layers}, epochs={epochs})",
        flush=True,
    )

    member_state_dicts: List[Dict[str, torch.Tensor]] = []
    rng = np.random.default_rng(seed)

    for m_idx in range(num_members):
        member_seed = seed + m_idx * 37
        torch.manual_seed(member_seed)
        np.random.seed(member_seed)

        # 85% bootstrap subsample per member for epistemic diversity
        sub_size = max(4, int(round(0.85 * n_train)))
        sub_indices = rng.choice(n_train, size=sub_size, replace=False)

        model = MeshGraphNet(
            node_dim=NODE_FEAT_DIM,
            edge_dim=EDGE_FEAT_DIM,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            prior_scale=prior_scale,
        ).to(device)

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

        t0 = time.perf_counter()
        final_loss = 0.0
        for epoch in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(sub_indices)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, len(perm), batch_size):
                idx = perm[start : start + batch_size]
                b = len(idx)
                nf_b = nf_all[idx].to(device)
                ef_b = ef_all[idx].to(device)
                vm_b = vm_all[idx].to(device)        # (B, N)
                disp_b = disp_all[idx].to(device)    # (B, N, 3)

                nf_flat, ef_flat, src_b, dst_b, inv_b = _batch_disjoint_graphs(
                    nf_b, ef_b, src_single, dst_single, inv_deg_single
                )
                out = model(nf_flat, ef_flat, src_b, dst_b, inv_b).reshape(b, n_nodes, 4)
                vm_pred = out[:, :, 0]
                disp_pred = out[:, :, 1:]

                loss_vm = F.mse_loss(vm_pred, vm_b)
                loss_disp = F.mse_loss(disp_pred, disp_b)
                loss_peak = F.mse_loss(vm_pred.max(dim=1).values, vm_b.max(dim=1).values)
                loss = loss_vm + 0.5 * loss_disp + 0.35 * loss_peak

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
                optimizer.step()

                epoch_loss += float(loss.item())
                n_batches += 1

            scheduler.step()
            final_loss = epoch_loss / max(1, n_batches)

        elapsed = time.perf_counter() - t0
        print(f"  Member {m_idx + 1}/{num_members} done in {elapsed:.1f}s (final loss={final_loss:.5f})", flush=True)
        member_state_dicts.append({k: v.detach().cpu() for k, v in model.state_dict().items()})

    out_file = ckpt_path / "ensemble.pt"
    torch.save(
        {
            "model_config": {
                "node_dim": NODE_FEAT_DIM,
                "edge_dim": EDGE_FEAT_DIM,
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
                "prior_scale": prior_scale,
                "num_members": num_members,
            },
            "norm_stats": stats.to_dict(),
            "member_state_dicts": member_state_dicts,
        },
        out_file,
    )
    print(f"Saved ensemble checkpoint to {out_file}")
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MorphCheck 5-model MeshGraphNet ensemble.")
    parser.add_argument("--data-dir", type=str, default="data/demo")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/demo")
    parser.add_argument("--num-members", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--prior-scale", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()
    train_ensemble(
        data_dir=args.data_dir,
        ckpt_dir=args.ckpt_dir,
        num_members=args.num_members,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        prior_scale=args.prior_scale,
        device_str=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
