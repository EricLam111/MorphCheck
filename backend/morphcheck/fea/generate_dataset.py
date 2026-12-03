"""Automated FEA dataset generator for In-Distribution and OOD Stress-Test splits."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from morphcheck.config import BracketParams, SLIDER_BY_KEY, SLIDER_SPECS, YIELD_STRENGTH_MPA
from morphcheck.fea.solver import solve_bracket_fea
from morphcheck.geometry.base_mesh import BaseMesh, build_base_mesh
from morphcheck.geometry.morpher import morph_bracket


MODE_CONFIGS: Dict[str, Dict[str, object]] = {
    "smoke": {
        "density": "smoke",
        "n_train": 20,
        "n_cal": 6,
        "n_id_test": 6,
        "n_ood_test": 10,
    },
    "cpu-demo": {
        "density": "demo",
        "n_train": 130,
        "n_cal": 40,
        "n_id_test": 30,
        "n_ood_test": 50,
    },
    "full": {
        "density": "full",
        "n_train": 650,
        "n_cal": 200,
        "n_id_test": 150,
        "n_ood_test": 150,
    },
}


def sample_id_params(rng: np.random.Generator, n: int) -> List[BracketParams]:
    """Latin-hypercube-style stratified uniform sampling across the In-Distribution envelope."""
    samples: List[BracketParams] = []
    cols = []
    for spec in SLIDER_SPECS:
        u = (np.arange(n) + rng.uniform(0.0, 1.0, size=n)) / n
        rng.shuffle(u)
        cols.append(spec.id_min + u * (spec.id_max - spec.id_min))
    for i in range(n):
        samples.append(
            BracketParams(
                wall_thickness=float(cols[0][i]),
                fillet_radius=float(cols[1][i]),
                flange_length=float(cols[2][i]),
                hole_radius=float(cols[3][i]),
                tip_load=float(cols[4][i]),
            )
        )
    return samples


def sample_ood_params(rng: np.random.Generator, n: int) -> List[BracketParams]:
    """Sample realistic out-of-distribution engineering extrapolation designs.

    Three regimes outside the training box:
    1. Thin-wall designs (wall_thickness in [3.5, 7.4]) with moderate-to-high load.
    2. Sharp-fillet + long-flange designs (fillet_radius in [1.0, 3.6], flange_length in [106, 135]).
    3. Oversized-hole + overload designs (hole_radius in [8.3, 11.5], tip_load in [2450, 3800]).
    """
    samples: List[BracketParams] = []
    for i in range(n):
        regime = i % 3
        if regime == 0:
            # Thin-wall extrapolation
            t = float(rng.uniform(3.5, 7.2))
            r = float(rng.uniform(1.5, 8.5))
            L = float(rng.uniform(70.0, 120.0))
            rh = float(rng.uniform(4.5, 9.5))
            F = float(rng.uniform(1000.0, 2600.0))
        elif regime == 1:
            # Sharp fillet + long flange extrapolation
            t = float(rng.uniform(4.5, 9.5))
            r = float(rng.uniform(1.0, 3.5))
            L = float(rng.uniform(108.0, 135.0))
            rh = float(rng.uniform(5.0, 9.5))
            F = float(rng.uniform(1400.0, 2900.0))
        else:
            # Oversized hole + high tip load extrapolation
            t = float(rng.uniform(4.0, 11.0))
            r = float(rng.uniform(2.0, 7.0))
            L = float(rng.uniform(80.0, 125.0))
            rh = float(rng.uniform(8.4, 11.5))
            F = float(rng.uniform(2450.0, 3800.0))

        # Clamp strictly within UI slider bounds
        t = float(np.clip(t, SLIDER_BY_KEY["wall_thickness"].ui_min, SLIDER_BY_KEY["wall_thickness"].ui_max))
        r = float(np.clip(r, SLIDER_BY_KEY["fillet_radius"].ui_min, SLIDER_BY_KEY["fillet_radius"].ui_max))
        L = float(np.clip(L, SLIDER_BY_KEY["flange_length"].ui_min, SLIDER_BY_KEY["flange_length"].ui_max))
        rh = float(np.clip(rh, SLIDER_BY_KEY["hole_radius"].ui_min, SLIDER_BY_KEY["hole_radius"].ui_max))
        F = float(np.clip(F, SLIDER_BY_KEY["tip_load"].ui_min, SLIDER_BY_KEY["tip_load"].ui_max))
        samples.append(BracketParams(t, r, L, rh, F))
    return samples


def _run_split(
    base_mesh: BaseMesh,
    params_list: List[BracketParams],
    split_name: str,
    backend: str,
) -> Dict[str, np.ndarray]:
    n = len(params_list)
    n_nodes = base_mesh.num_nodes
    params_arr = np.zeros((n, 5), dtype=np.float32)
    coords_arr = np.zeros((n, n_nodes, 3), dtype=np.float32)
    vm_arr = np.zeros((n, n_nodes), dtype=np.float32)
    disp_arr = np.zeros((n, n_nodes, 3), dtype=np.float32)
    peak_arr = np.zeros((n,), dtype=np.float32)
    solve_ms_arr = np.zeros((n,), dtype=np.float32)

    t_start = time.perf_counter()
    for i, p in enumerate(params_list):
        coords = morph_bracket(base_mesh, p)
        res = solve_bracket_fea(base_mesh, coords, p, backend=backend)
        params_arr[i] = [p.wall_thickness, p.fillet_radius, p.flange_length, p.hole_radius, p.tip_load]
        coords_arr[i] = coords.astype(np.float32)
        vm_arr[i] = res.nodal_von_mises
        disp_arr[i] = res.nodal_displacement
        peak_arr[i] = res.peak_von_mises
        solve_ms_arr[i] = res.solve_time_ms

        if (i + 1) % max(1, n // 5) == 0 or (i + 1) == n:
            elapsed = time.perf_counter() - t_start
            n_unsafe = int(np.sum(peak_arr[: i + 1] >= YIELD_STRENGTH_MPA))
            print(
                f"[{split_name}] {i + 1}/{n} done in {elapsed:.1f}s "
                f"(mean FEA {solve_ms_arr[: i + 1].mean():.0f} ms, unsafe {n_unsafe}/{i + 1})"
            )

    return {
        "params": params_arr,
        "coords": coords_arr,
        "von_mises": vm_arr,
        "displacement": disp_arr,
        "peak_von_mises": peak_arr,
        "solve_time_ms": solve_ms_arr,
    }


def generate_dataset(
    mode: str,
    out_dir: str | Path,
    seed: int = 42,
    backend: str = "auto",
) -> Path:
    if mode not in MODE_CONFIGS:
        raise ValueError(f"Unknown mode '{mode}'. Choose from {list(MODE_CONFIGS)}.")

    cfg = MODE_CONFIGS[mode]
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    base_mesh = build_base_mesh(density=str(cfg["density"]))
    base_mesh.save(out_path / "base_mesh.npz")
    print(
        f"Built Base Mesh (density={base_mesh.density}): "
        f"{base_mesh.num_nodes} nodes, {base_mesh.num_tets} tets, {len(base_mesh.edges)} edges"
    )

    rng = np.random.default_rng(seed)
    n_train = int(cfg["n_train"])
    n_cal = int(cfg["n_cal"])
    n_id_test = int(cfg["n_id_test"])
    n_ood_test = int(cfg["n_ood_test"])

    all_id = sample_id_params(rng, n_train + n_cal + n_id_test)
    splits: List[Tuple[str, List[BracketParams]]] = [
        ("train", all_id[:n_train]),
        ("cal", all_id[n_train : n_train + n_cal]),
        ("id_test", all_id[n_train + n_cal :]),
        ("ood_test", sample_ood_params(rng, n_ood_test)),
    ]

    summary: Dict[str, object] = {
        "mode": mode,
        "density": base_mesh.density,
        "num_nodes": base_mesh.num_nodes,
        "num_tets": base_mesh.num_tets,
        "seed": seed,
        "yield_strength_mpa": YIELD_STRENGTH_MPA,
        "splits": {},
    }

    for split_name, params_list in splits:
        data = _run_split(base_mesh, params_list, split_name, backend=backend)
        np.savez_compressed(out_path / f"{split_name}.npz", **data)
        summary["splits"][split_name] = {
            "count": len(params_list),
            "unsafe_count": int(np.sum(data["peak_von_mises"] >= YIELD_STRENGTH_MPA)),
            "mean_peak_mpa": float(data["peak_von_mises"].mean()),
            "max_peak_mpa": float(data["peak_von_mises"].max()),
            "mean_solve_ms": float(data["solve_time_ms"].mean()),
        }

    (out_path / "metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved dataset to {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MorphCheck 3D FEA dataset.")
    parser.add_argument("--mode", choices=["smoke", "cpu-demo", "full"], default="cpu-demo")
    parser.add_argument("--out-dir", type=str, default="data/demo")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", choices=["auto", "skfem", "scipy"], default="auto")
    args = parser.parse_args()
    generate_dataset(mode=args.mode, out_dir=args.out_dir, seed=args.seed, backend=args.backend)


if __name__ == "__main__":
    main()
