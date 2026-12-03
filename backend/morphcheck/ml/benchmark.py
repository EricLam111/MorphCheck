"""Benchmark Uncalibrated Neural Surrogate vs MorphCheck on ID and OOD Stress-Test Sets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from morphcheck.config import YIELD_STRENGTH_MPA
from morphcheck.geometry.base_mesh import BaseMesh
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

    # Warm up PyTorch JIT/allocator before timing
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark MorphCheck vs Uncalibrated GNN.")
    parser.add_argument("--data-dir", type=str, default="data/demo")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/demo")
    parser.add_argument("--out-file", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    run_benchmark(
        data_dir=args.data_dir,
        ckpt_dir=args.ckpt_dir,
        out_file=args.out_file,
        device=args.device,
    )


if __name__ == "__main__":
    main()
