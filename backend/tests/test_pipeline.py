"""End-to-end backend tests for geometry, FEA solver, MeshGraphNet, conformal gate, and API."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from morphcheck.api.main import create_app
from morphcheck.config import BracketParams, SLIDER_SPECS, YIELD_STRENGTH_MPA
from morphcheck.fea.generate_dataset import generate_dataset
from morphcheck.fea.solver import HAS_SKFEM, solve_bracket_fea
from morphcheck.geometry.base_mesh import build_base_mesh
from morphcheck.geometry.morpher import check_tet_volumes, morph_bracket
from morphcheck.ml.benchmark import run_benchmark
from morphcheck.ml.conformal import calibrate_and_save
from morphcheck.ml.train import train_ensemble


def test_morpher_positive_volumes_across_all_slider_corners() -> None:
    bm = build_base_mesh(density="smoke")
    corners = list(itertools.product(*[(s.ui_min, s.ui_max) for s in SLIDER_SPECS]))
    for combo in corners:
        coords = morph_bracket(bm, BracketParams(*combo))
        vols = check_tet_volumes(coords, bm.tets)
        assert vols.min() > 1e-4, f"Invalid tet volume {vols.min()} at params {combo}"


def test_fea_monotonic_thinning_and_backend_equivalence() -> None:
    bm = build_base_mesh(density="smoke")
    thick = BracketParams(wall_thickness=14.0, fillet_radius=7.0, flange_length=80.0, hole_radius=5.5, tip_load=1500.0)
    thin = BracketParams(wall_thickness=5.0, fillet_radius=7.0, flange_length=80.0, hole_radius=5.5, tip_load=1500.0)

    res_thick = solve_bracket_fea(bm, morph_bracket(bm, thick), thick, backend="scipy")
    res_thin = solve_bracket_fea(bm, morph_bracket(bm, thin), thin, backend="scipy")
    assert res_thin.peak_von_mises > res_thick.peak_von_mises * 3.0

    if HAS_SKFEM:
        res_skfem = solve_bracket_fea(bm, morph_bracket(bm, thick), thick, backend="skfem")
        rel_diff = abs(res_skfem.peak_von_mises - res_thick.peak_von_mises) / res_thick.peak_von_mises
        assert rel_diff < 1e-5


def test_smoke_ml_conformal_and_fastapi(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "ckpt"

    generate_dataset(mode="smoke", out_dir=data_dir, seed=7, backend="scipy")
    train_ensemble(
        data_dir=data_dir,
        ckpt_dir=ckpt_dir,
        num_members=3,
        epochs=6,
        batch_size=4,
        hidden_dim=24,
        num_layers=2,
        device_str="cpu",
        seed=7,
    )
    conf = calibrate_and_save(data_dir=data_dir, ckpt_dir=ckpt_dir, alpha=0.05, device="cpu")
    assert conf.quantile_q >= 1.5
    assert conf.ood_width_threshold_mpa > 0.0

    report = run_benchmark(data_dir=data_dir, ckpt_dir=ckpt_dir, device="cpu")
    assert "speedup_factor" in report
    assert "ood_test" in report

    # Verify vectorized batched EnsemblePredictor matches sequential forward pass to < 1e-4 MPa
    from morphcheck.geometry.base_mesh import BaseMesh
    from morphcheck.ml.model import EnsemblePredictor

    bm_loaded = BaseMesh.load(data_dir / "base_mesh.npz")
    predictor = EnsemblePredictor.load(ckpt_dir / "ensemble.pt", base_mesh=bm_loaded, device="cpu")
    test_p = BracketParams()
    test_coords = morph_bracket(bm_loaded, test_p)
    p_batched = predictor.predict(test_coords, test_p.tip_load)
    p_seq = predictor.predict_sequential(test_coords, test_p.tip_load)
    assert abs(p_batched.point_peak_mpa - p_seq.point_peak_mpa) < 1e-4
    assert abs(p_batched.uncalibrated_peak_mpa - p_seq.uncalibrated_peak_mpa) < 1e-4
    assert abs(p_batched.raw_uncertainty_mpa - p_seq.raw_uncertainty_mpa) < 1e-4
    assert float(np.max(np.abs(p_batched.mean_von_mises - p_seq.mean_von_mises))) < 1e-4

    app = create_app(data_dir=data_dir, ckpt_dir=ckpt_dir, mode="smoke")
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    assert r_cfg.json()["yield_strength_mpa"] == YIELD_STRENGTH_MPA

    r_pred = client.post("/api/predict", json=BracketParams().to_dict())
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["conformal_upper_mpa"] >= body["point_peak_mpa"]
    assert body["morphcheck_verdict"] in ("safe_fast", "escalate_to_solver")

    r_ver = client.post("/api/verify", json=BracketParams().to_dict())
    assert r_ver.status_code == 200
    assert r_ver.json()["true_peak_mpa"] > 0.0

    r_bench = client.get("/api/benchmark")
    assert r_bench.status_code == 200
    assert "id_test" in r_bench.json()
