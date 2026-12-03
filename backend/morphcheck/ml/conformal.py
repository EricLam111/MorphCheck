"""Normalized Split Conformal Prediction and dual-trigger Solver Escalation gate."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List

import numpy as np

from morphcheck.config import YIELD_STRENGTH_MPA
from morphcheck.geometry.base_mesh import BaseMesh
from morphcheck.ml.model import EnsemblePrediction, EnsemblePredictor


@dataclass
class ConformalParams:
    alpha: float
    quantile_q: float
    epsilon: float
    ood_width_threshold_mpa: float
    yield_strength_mpa: float
    num_cal_samples: int
    cal_mean_width_mpa: float
    cal_max_score: float

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ConformalParams":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


@dataclass
class ConformalDecision:
    point_peak_mpa: float
    raw_uncertainty_mpa: float
    uncertainty_width_mpa: float
    conformal_upper_mpa: float
    should_escalate: bool
    escalation_reasons: List[str]
    morphcheck_verdict: str         # "safe_fast" | "escalate_to_solver"
    uncalibrated_verdict: str       # "safe" | "unsafe"


class ConformalCalibrator:
    """Evaluates Conformal Upper Bound and dual-trigger Solver Escalation."""

    def __init__(self, params: ConformalParams) -> None:
        self.params = params

    def evaluate(self, pred: EnsemblePrediction) -> ConformalDecision:
        p = self.params
        width = p.quantile_q * (pred.raw_uncertainty_mpa + p.epsilon)
        upper = pred.point_peak_mpa + width

        reasons: List[str] = []
        if upper >= p.yield_strength_mpa:
            reasons.append("yield_bound_crossed")
        if width > p.ood_width_threshold_mpa:
            reasons.append("ood_uncertainty_exceeded")

        should_escalate = len(reasons) > 0
        morphcheck_verdict = "escalate_to_solver" if should_escalate else "safe_fast"
        uncalibrated_verdict = (
            "unsafe" if pred.uncalibrated_peak_mpa >= p.yield_strength_mpa else "safe"
        )

        return ConformalDecision(
            point_peak_mpa=pred.point_peak_mpa,
            raw_uncertainty_mpa=pred.raw_uncertainty_mpa,
            uncertainty_width_mpa=float(width),
            conformal_upper_mpa=float(upper),
            should_escalate=should_escalate,
            escalation_reasons=reasons,
            morphcheck_verdict=morphcheck_verdict,
            uncalibrated_verdict=uncalibrated_verdict,
        )

    @classmethod
    def fit_from_calibration_split(
        cls,
        predictor: EnsemblePredictor,
        cal_npz: dict[str, np.ndarray],
        alpha: float = 0.02,
        epsilon: float = 1.0,
        ood_percentile: float = 84.0,
        yield_strength_mpa: float = YIELD_STRENGTH_MPA,
    ) -> "ConformalCalibrator":
        """Compute finite-sample normalized conformal quantile strictly on Calibration Set."""
        coords_all = cal_npz["coords"]
        params_all = cal_npz["params"]
        true_peaks = cal_npz["peak_von_mises"]
        n = len(true_peaks)

        scores = np.zeros(n, dtype=np.float64)
        raw_u = np.zeros(n, dtype=np.float64)
        for i in range(n):
            pred = predictor.predict(coords_all[i], float(params_all[i, 4]))
            residual = max(0.0, float(true_peaks[i]) - pred.point_peak_mpa)
            raw_u[i] = pred.raw_uncertainty_mpa
            scores[i] = residual / (pred.raw_uncertainty_mpa + epsilon)

        # Finite-sample conformal quantile: ceil((n + 1) * (1 - alpha)) / n
        k = math.ceil((n + 1) * (1.0 - alpha))
        sorted_scores = np.sort(scores)
        if k <= n:
            q = float(sorted_scores[k - 1])
        else:
            # Conservative finite-sample bound when n is smaller than 1/alpha
            q = float(sorted_scores[-1] * 1.15)
        # Ensure non-degenerate positive multiplier even if calibration residuals are tiny
        q = max(q, 1.5)

        cal_widths = q * (raw_u + epsilon)
        ood_thresh = float(np.percentile(cal_widths, ood_percentile))

        params = ConformalParams(
            alpha=float(alpha),
            quantile_q=float(q),
            epsilon=float(epsilon),
            ood_width_threshold_mpa=ood_thresh,
            yield_strength_mpa=float(yield_strength_mpa),
            num_cal_samples=n,
            cal_mean_width_mpa=float(cal_widths.mean()),
            cal_max_score=float(sorted_scores[-1]),
        )
        return cls(params)


def calibrate_and_save(
    data_dir: str | Path,
    ckpt_dir: str | Path,
    alpha: float = 0.02,
    ood_percentile: float = 84.0,
    device: str = "cpu",
) -> ConformalParams:
    data_path = Path(data_dir)
    ckpt_path = Path(ckpt_dir)

    base_mesh = BaseMesh.load(data_path / "base_mesh.npz")
    predictor = EnsemblePredictor.load(ckpt_path / "ensemble.pt", base_mesh=base_mesh, device=device)
    cal_npz = dict(np.load(data_path / "cal.npz"))

    calibrator = ConformalCalibrator.fit_from_calibration_split(
        predictor=predictor,
        cal_npz=cal_npz,
        alpha=alpha,
        ood_percentile=ood_percentile,
    )
    out_file = ckpt_path / "conformal_params.json"
    calibrator.params.save(out_file)
    print(
        f"Conformal calibration complete (n={calibrator.params.num_cal_samples}, "
        f"q={calibrator.params.quantile_q:.3f}, "
        f"ood_width_threshold={calibrator.params.ood_width_threshold_mpa:.1f} MPa)"
    )
    return calibrator.params


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit Normalized Split Conformal bounds on Calibration Set.")
    parser.add_argument("--data-dir", type=str, default="data/demo")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/demo")
    parser.add_argument("--alpha", type=float, default=0.02)
    parser.add_argument("--ood-percentile", type=float, default=84.0)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    calibrate_and_save(
        data_dir=args.data_dir,
        ckpt_dir=args.ckpt_dir,
        alpha=args.alpha,
        ood_percentile=args.ood_percentile,
        device=args.device,
    )


if __name__ == "__main__":
    main()
