"""FastAPI application serving MorphCheck 3D stress predictions and live FEA verification."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from morphcheck.config import (
    BracketParams,
    MATERIAL_NAME,
    POISSON_RATIO,
    PRESETS,
    SLIDER_SPECS,
    YIELD_STRENGTH_MPA,
    YOUNGS_MODULUS_MPA,
)
from morphcheck.fea.solver import solve_bracket_fea
from morphcheck.geometry.base_mesh import BaseMesh
from morphcheck.geometry.morpher import morph_bracket
from morphcheck.ml.conformal import ConformalCalibrator, ConformalParams
from morphcheck.ml.model import EnsemblePredictor


def _repo_root() -> Path:
    # backend/morphcheck/api/main.py -> repo root is 3 parents up
    return Path(__file__).resolve().parents[3]


class PredictRequest(BaseModel):
    wall_thickness: float = Field(12.0, ge=3.5, le=22.0)
    fillet_radius: float = Field(7.0, ge=1.0, le=14.0)
    flange_length: float = Field(80.0, ge=50.0, le=135.0)
    hole_radius: float = Field(5.5, ge=3.0, le=11.5)
    tip_load: float = Field(1400.0, ge=400.0, le=4200.0)

    def to_params(self) -> BracketParams:
        return BracketParams(
            wall_thickness=self.wall_thickness,
            fillet_radius=self.fillet_radius,
            flange_length=self.flange_length,
            hole_radius=self.hole_radius,
            tip_load=self.tip_load,
        )


class VerifyRequest(PredictRequest):
    uncalibrated_peak_mpa: Optional[float] = None


class MorphCheckState:
    def __init__(self, data_dir: Path, ckpt_dir: Path, mode: str) -> None:
        self.data_dir = data_dir
        self.ckpt_dir = ckpt_dir
        self.mode = mode
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.base_mesh = BaseMesh.load(data_dir / "base_mesh.npz")
        self.predictor = EnsemblePredictor.load(
            ckpt_dir / "ensemble.pt",
            base_mesh=self.base_mesh,
            device=self.device,
        )
        self.conformal_params = ConformalParams.load(ckpt_dir / "conformal_params.json")
        self.calibrator = ConformalCalibrator(self.conformal_params)

        bench_file = data_dir / "benchmark_report.json"
        if bench_file.exists():
            self.benchmark_report = json.loads(bench_file.read_text(encoding="utf-8"))
        else:
            self.benchmark_report = {}

        self.baseline_fea_ms = float(self.benchmark_report.get("mean_fea_ms", 650.0))

        # Warm up PyTorch inference once on startup
        nominal_coords = morph_bracket(self.base_mesh, BracketParams())
        _ = self.predictor.predict(nominal_coords, BracketParams().tip_load)


def create_app(
    data_dir: Optional[str | Path] = None,
    ckpt_dir: Optional[str | Path] = None,
    mode: Optional[str] = None,
) -> FastAPI:
    root = _repo_root()
    default_mode = (
        "full"
        if (root / "data" / "full" / "base_mesh.npz").exists()
        and (root / "checkpoints" / "full" / "ensemble.pt").exists()
        else "demo"
    )
    resolved_mode = mode or os.environ.get("MORPHCHECK_MODE", default_mode)
    resolved_data = Path(data_dir or os.environ.get("MORPHCHECK_DATA_DIR", root / "data" / resolved_mode))
    resolved_ckpt = Path(ckpt_dir or os.environ.get("MORPHCHECK_CKPT_DIR", root / "checkpoints" / resolved_mode))

    app = FastAPI(title="MorphCheck API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    state_holder: Dict[str, Optional[MorphCheckState]] = {"state": None}

    def get_state() -> MorphCheckState:
        if state_holder["state"] is None:
            if not (resolved_data / "base_mesh.npz").exists():
                raise HTTPException(
                    status_code=503,
                    detail=f"Base mesh not found at {resolved_data / 'base_mesh.npz'}. Run dataset generation first.",
                )
            if not (resolved_ckpt / "ensemble.pt").exists():
                raise HTTPException(
                    status_code=503,
                    detail=f"Ensemble checkpoint not found at {resolved_ckpt / 'ensemble.pt'}. Run training first.",
                )
            state_holder["state"] = MorphCheckState(resolved_data, resolved_ckpt, resolved_mode)
        return state_holder["state"]

    @app.get("/api/health")
    def health() -> Dict[str, object]:
        st = get_state()
        return {
            "status": "ok",
            "mode": st.mode,
            "device": st.device,
            "num_nodes": st.base_mesh.num_nodes,
            "num_tets": st.base_mesh.num_tets,
        }

    @app.get("/api/config")
    def config() -> Dict[str, object]:
        st = get_state()
        fixed_idx = np.flatnonzero(st.base_mesh.fixed_node_mask).tolist()
        load_idx = np.flatnonzero(st.base_mesh.load_node_mask).tolist()
        return {
            "mode": st.mode,
            "material_name": MATERIAL_NAME,
            "youngs_modulus_mpa": YOUNGS_MODULUS_MPA,
            "poisson_ratio": POISSON_RATIO,
            "yield_strength_mpa": YIELD_STRENGTH_MPA,
            "sliders": [asdict(s) for s in SLIDER_SPECS],
            "presets": list(PRESETS.values()),
            "conformal": asdict(st.conformal_params),
            "mesh": {
                "num_nodes": st.base_mesh.num_nodes,
                "num_tets": st.base_mesh.num_tets,
                "surface_tris": st.base_mesh.surface_tris.astype(np.int32).ravel().tolist(),
                "fixed_node_indices": fixed_idx,
                "load_node_indices": load_idx,
            },
        }

    @app.post("/api/predict")
    def predict(req: PredictRequest) -> Dict[str, object]:
        st = get_state()
        params = req.to_params()
        coords = morph_bracket(st.base_mesh, params)
        pred = st.predictor.predict(coords, params.tip_load)
        dec = st.calibrator.evaluate(pred)
        speedup_x = round(st.baseline_fea_ms / max(pred.inference_ms, 0.1), 1)

        return {
            "params": params.to_dict(),
            "in_distribution_params": params.is_in_distribution(),
            "ood_param_keys": params.out_of_distribution_keys(),
            "coords": np.round(coords, 3).ravel().tolist(),
            "nodal_von_mises": np.round(pred.mean_von_mises, 2).tolist(),
            "nodal_uncertainty": np.round(pred.std_von_mises, 2).tolist(),
            "nodal_displacement": np.round(pred.mean_displacement, 4).ravel().tolist(),
            "point_peak_mpa": round(dec.point_peak_mpa, 2),
            "uncalibrated_peak_mpa": round(pred.uncalibrated_peak_mpa, 2),
            "raw_uncertainty_mpa": round(dec.raw_uncertainty_mpa, 2),
            "uncertainty_width_mpa": round(dec.uncertainty_width_mpa, 2),
            "conformal_upper_mpa": round(dec.conformal_upper_mpa, 2),
            "yield_strength_mpa": YIELD_STRENGTH_MPA,
            "ood_width_threshold_mpa": round(st.conformal_params.ood_width_threshold_mpa, 2),
            "should_escalate": dec.should_escalate,
            "escalation_reasons": dec.escalation_reasons,
            "uncalibrated_verdict": dec.uncalibrated_verdict,
            "morphcheck_verdict": dec.morphcheck_verdict,
            "inference_ms": round(pred.inference_ms, 2),
            "baseline_fea_ms": round(st.baseline_fea_ms, 1),
            "speedup_x": speedup_x,
        }

    @app.post("/api/verify")
    def verify(req: VerifyRequest) -> Dict[str, object]:
        st = get_state()
        params = req.to_params()
        coords = morph_bracket(st.base_mesh, params)
        fea = solve_bracket_fea(st.base_mesh, coords, params, backend="auto")
        is_unsafe = fea.peak_von_mises >= YIELD_STRENGTH_MPA

        uncal_peak = req.uncalibrated_peak_mpa
        if uncal_peak is None:
            pred = st.predictor.predict(coords, params.tip_load)
            uncal_peak = pred.uncalibrated_peak_mpa
        prevented_fn = bool(is_unsafe and uncal_peak < YIELD_STRENGTH_MPA)

        return {
            "coords": np.round(coords, 3).ravel().tolist(),
            "nodal_von_mises": np.round(fea.nodal_von_mises, 2).tolist(),
            "nodal_displacement": np.round(fea.nodal_displacement, 4).ravel().tolist(),
            "true_peak_mpa": round(fea.peak_von_mises, 2),
            "yield_strength_mpa": YIELD_STRENGTH_MPA,
            "is_unsafe": is_unsafe,
            "solve_time_ms": round(fea.solve_time_ms, 1),
            "solver_backend": fea.solver_backend,
            "prevented_false_negative": prevented_fn,
        }

    @app.get("/api/benchmark")
    def benchmark() -> Dict[str, object]:
        st = get_state()
        if not st.benchmark_report:
            raise HTTPException(status_code=404, detail="Benchmark report not found.")
        return st.benchmark_report

    return app


app = create_app()
