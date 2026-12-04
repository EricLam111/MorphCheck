"""Benchmark Uncalibrated Neural Surrogate vs MorphCheck on ID and OOD Stress-Test Sets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from morphcheck.config import BracketParams, YIELD_STRENGTH_MPA
from morphcheck.fea.solver import solve_bracket_fea
from morphcheck.geometry.base_mesh import BaseMesh
from morphcheck.geometry.morpher import morph_bracket
from morphcheck.ml.conformal import ConformalCalibrator, ConformalParams
from morphcheck.ml.model import EnsemblePredictor


def _evaluate_split(
    predictor: EnsemblePredictor,
    calibrator: ConformalCalibrator,
    split_npz: Dict[str, np.ndarray],
) -> Dict[str, object]:
    coords_all = split_npz["coords"]
    params_all = split_npz["params"]
    true_peaks = split_npz["peak_von_mises"]
    fea_ms_all = split_npz["solve_time_ms"]

    n = len(true_peaks)
    gnn_ms_list: List[float] = []
    abs_err_list: List[float] = []
    point_preds: List[float] = []
    samples_out: List[Dict[str, object]] = []

    unsafe_total = 0
    uncal_fn = 0
    morph_fn = 0
    escalated_count = 0

    for i in range(n):
        pred = predictor.predict(coords_all[i], float(params_all[i, 4]))
        dec = calibrator.evaluate(pred)
        true_p = float(true_peaks[i])
        is_unsafe = true_p >= YIELD_STRENGTH_MPA

        if is_unsafe:
            unsafe_total += 1
            if dec.uncalibrated_verdict == "safe":
                uncal_fn += 1
            if not dec.should_escalate:
                morph_fn += 1

        if dec.should_escalate:
            escalated_count += 1

        gnn_ms_list.append(pred.inference_ms)
        abs_err_list.append(abs(pred.point_peak_mpa - true_p))
        point_preds.append(pred.point_peak_mpa)

        samples_out.append(
            {
                "index": i,
                "wall_thickness": float(params_all[i, 0]),
                "fillet_radius": float(params_all[i, 1]),
                "flange_length": float(params_all[i, 2]),
                "hole_radius": float(params_all[i, 3]),
                "tip_load": float(params_all[i, 4]),
                "true_peak_mpa": round(true_p, 2),
                "uncalibrated_pred_mpa": round(pred.uncalibrated_peak_mpa, 2),
                "morphcheck_point_mpa": round(pred.point_peak_mpa, 2),
                "conformal_upper_mpa": round(dec.conformal_upper_mpa, 2),
                "uncertainty_width_mpa": round(dec.uncertainty_width_mpa, 2),
                "is_unsafe": is_unsafe,
                "uncalibrated_false_negative": bool(is_unsafe and dec.uncalibrated_verdict == "safe"),
                "escalated": dec.should_escalate,
                "escalation_reasons": dec.escalation_reasons,
            }
        )

    true_arr = true_peaks.astype(np.float64)
    pred_arr = np.array(point_preds, dtype=np.float64)
    ss_res = float(np.sum((true_arr - pred_arr) ** 2))
    ss_tot = float(np.sum((true_arr - true_arr.mean()) ** 2))
    r2 = 1.0 - (ss_res / max(ss_tot, 1e-9))

    return {
        "count": n,
        "unsafe_count": unsafe_total,
        "uncalibrated_unsafe_false_negatives": uncal_fn,
        "morphcheck_unsafe_false_negatives": morph_fn,
        "escalation_count": escalated_count,
        "escalation_rate": round(escalated_count / max(1, n), 4),
        "peak_mae_mpa": round(float(np.mean(abs_err_list)), 2),
        "peak_r2": round(float(r2), 4),
        "mean_fea_ms": round(float(np.mean(fea_ms_all)), 2),
        "mean_gnn_ms": round(float(np.mean(gnn_ms_list)), 2),
        "samples": samples_out,
    }


def run_benchmark(
    data_dir: str | Path,
    ckpt_dir: str | Path,
    out_file: str | Path | None = None,
    device: str = "cpu",
) -> Dict[str, object]:
    data_path = Path(data_dir)
    ckpt_path = Path(ckpt_dir)

    base_mesh = BaseMesh.load(data_path / "base_mesh.npz")
    predictor = EnsemblePredictor.load(ckpt_path / "ensemble.pt", base_mesh=base_mesh, device=device)
    conf_params = ConformalParams.load(ckpt_path / "conformal_params.json")
    calibrator = ConformalCalibrator(conf_params)

    id_npz = dict(np.load(data_path / "id_test.npz"))
    ood_npz = dict(np.load(data_path / "ood_test.npz"))

    # Warm up PyTorch allocator/kernels before timing
    for _ in range(5):
        _ = predictor.predict(id_npz["coords"][0], float(id_npz["params"][0, 4]))

    id_res = _evaluate_split(predictor, calibrator, id_npz)
    ood_res = _evaluate_split(predictor, calibrator, ood_npz)

    mean_fea_ms = float(id_res["mean_fea_ms"])
    mean_gnn_ms = max(float(id_res["mean_gnn_ms"]), 0.1)
    speedup = round(mean_fea_ms / mean_gnn_ms, 1)

    report: Dict[str, object] = {
        "yield_strength_mpa": YIELD_STRENGTH_MPA,
        "mean_fea_ms": mean_fea_ms,
        "mean_gnn_ms": mean_gnn_ms,
        "speedup_factor": speedup,
        "conformal": {
            "alpha": conf_params.alpha,
            "quantile_q": round(conf_params.quantile_q, 3),
            "ood_width_threshold_mpa": round(conf_params.ood_width_threshold_mpa, 2),
            "num_cal_samples": conf_params.num_cal_samples,
        },
        "id_test": id_res,
        "ood_test": ood_res,
    }

    target_path = Path(out_file) if out_file is not None else (data_path / "benchmark_report.json")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"Benchmark summary -> Speedup: {speedup}x "
        f"(FEA {mean_fea_ms:.1f} ms vs GNN {mean_gnn_ms:.1f} ms) | "
        f"ID MAE: {id_res['peak_mae_mpa']} MPa | "
        f"OOD Unsafe FNs -> Uncalibrated: {ood_res['uncalibrated_unsafe_false_negatives']}, "
        f"MorphCheck: {ood_res['morphcheck_unsafe_false_negatives']}"
    )
    return report


def retime_existing_report(
    data_dir: str | Path,
    ckpt_dir: str | Path,
    fea_backend: str = "skfem",
    n_fea_samples: int = 15,
    device: str = "auto",
) -> Dict[str, object]:
    """Re-measure genuine FEA and vectorized GNN wall-clock timings using saved report samples."""
    data_path = Path(data_dir)
    ckpt_path = Path(ckpt_dir)
    report_path = data_path / "benchmark_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Expected existing report at {report_path}")

    resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    report = json.loads(report_path.read_text(encoding="utf-8"))
    base_mesh = BaseMesh.load(data_path / "base_mesh.npz")
    predictor = EnsemblePredictor.load(ckpt_path / "ensemble.pt", base_mesh=base_mesh, device=resolved_device)

    id_samples = report["id_test"]["samples"]
    morphed: List[tuple[BracketParams, np.ndarray]] = []
    for s in id_samples:
        p = BracketParams(
            wall_thickness=float(s["wall_thickness"]),
            fillet_radius=float(s["fillet_radius"]),
            flange_length=float(s["flange_length"]),
            hole_radius=float(s["hole_radius"]),
            tip_load=float(s["tip_load"]),
        )
        morphed.append((p, morph_bracket(base_mesh, p)))

    # Warm up batched GNN
    for _ in range(5):
        _ = predictor.predict(morphed[0][1], morphed[0][0].tip_load)

    gnn_times = [predictor.predict(c, p.tip_load).inference_ms for p, c in morphed]
    mean_gnn_ms = round(float(np.mean(gnn_times)), 2)

    fea_count = min(max(1, n_fea_samples), len(morphed))
    fea_times = [
        solve_bracket_fea(base_mesh, c, p, backend=fea_backend).solve_time_ms
        for p, c in morphed[:fea_count]
    ]
    mean_fea_ms = round(float(np.mean(fea_times)), 2)
    speedup = round(mean_fea_ms / max(mean_gnn_ms, 0.1), 1)

    report["mean_fea_ms"] = mean_fea_ms
    report["mean_gnn_ms"] = mean_gnn_ms
    report["speedup_factor"] = speedup
    report["id_test"]["mean_fea_ms"] = mean_fea_ms
    report["id_test"]["mean_gnn_ms"] = mean_gnn_ms
    report["ood_test"]["mean_fea_ms"] = mean_fea_ms
    report["ood_test"]["mean_gnn_ms"] = mean_gnn_ms

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Retimed benchmark ({resolved_device}, fea={fea_backend}) -> "
        f"Speedup: {speedup}x (FEA {mean_fea_ms:.1f} ms vs GNN {mean_gnn_ms:.2f} ms) | "
        f"ID MAE: {report['id_test']['peak_mae_mpa']} MPa | "
        f"OOD Unsafe FNs -> Uncalibrated: {report['ood_test']['uncalibrated_unsafe_false_negatives']}, "
        f"MorphCheck: {report['ood_test']['morphcheck_unsafe_false_negatives']}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark MorphCheck vs Uncalibrated GNN.")
    parser.add_argument("--data-dir", type=str, default="data/demo")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/demo")
    parser.add_argument("--out-file", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--retime", action="store_true", help="Re-measure FEA and batched GNN timings in place.")
    parser.add_argument("--fea-backend", choices=["auto", "skfem", "scipy"], default="skfem")
    parser.add_argument("--n-fea-samples", type=int, default=15)
    args = parser.parse_args()

    if args.retime:
        retime_existing_report(
            data_dir=args.data_dir,
            ckpt_dir=args.ckpt_dir,
            fea_backend=args.fea_backend,
            n_fea_samples=args.n_fea_samples,
            device=args.device,
        )
    else:
        resolved = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        run_benchmark(
            data_dir=args.data_dir,
            ckpt_dir=args.ckpt_dir,
            out_file=args.out_file,
            device=resolved,
        )


if __name__ == "__main__":
    main()
