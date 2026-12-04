# MorphCheck — Ubuntu Linux + RTX 3060 Production Guide

Steps 1–4 are complete (`data/full/base_mesh.npz`, `data/full/benchmark_report.json`, `checkpoints/full/ensemble.pt`, and `checkpoints/full/conformal_params.json` are committed in the repository). FastAPI now auto-detects and loads the `full` 12,000-tetrahedron 5-model ensemble by default.

> **Optional GPU speedup retime on Ubuntu + RTX 3060:**
> After pulling the fused 5-model ensemble predictor, re-measure genuine `scikit-fem` FEA vs CUDA batched GNN latency in place (no retraining or `.npz` splits required):
> ```bash
> conda activate morphcheck
> python -m morphcheck.ml.benchmark --retime --data-dir data/full --ckpt-dir checkpoints/full --fea-backend skfem --device cuda
> ```

---

## 1. Ubuntu System & Python Environment Setup (Done)

```bash
# Optional: system libraries for Gmsh headless export
sudo apt-get update && sudo apt-get install -y python3-venv libglu1-mesa libxcursor1 libxinerama1

cd /path/to/MorphCheck
conda create -y -n morphcheck python=3.12 pip
conda activate morphcheck

# Install CUDA-enabled PyTorch for RTX 3060 (check nvidia-smi for CUDA 12.x)
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Install MorphCheck backend + Gmsh + scikit-fem
pip install -e backend
pip install gmsh

# Verify GPU is detected
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 2. Generate Full 1,150-Sample High-Density 3D FEA Dataset (`scikit-fem`) (Done — kept for reproducibility)

Generates **1,000 In-Distribution runs** (650 Train / 200 Calibration Set / 150 ID Test) + **150 Out-of-Distribution Stress-Test runs** on the `full` (2,850-node / 12,000-tet) **Base Mesh**:

```bash
conda activate morphcheck
python -m morphcheck.fea.generate_dataset \
  --mode full \
  --out-dir data/full \
  --backend skfem \
  --seed 42
```

*Tip: If you want faster dataset generation (identical P1 tetrahedral FEA to machine precision `< 1e-11`), pass `--backend scipy` for `train`/`cal` or keep `--backend skfem` (measured ~5 min on a 24-core Ubuntu CPU; allow 15–20 min on slower machines).*

---

## 3. Train the 5-Model MeshGraphNet Deep Ensemble on RTX 3060 (Done — kept for reproducibility)

```bash
python -m morphcheck.ml.train \
  --data-dir data/full \
  --ckpt-dir checkpoints/full \
  --num-members 5 \
  --epochs 250 \
  --batch-size 16 \
  --hidden-dim 64 \
  --num-layers 4 \
  --prior-scale 0.25 \
  --device cuda
```

*(Measured runtime on RTX 3060 12GB: ~2 hours total for all 5 models at 250 epochs.)*

---

## 4. Calibrate Conformal Bounds & Run Offline Benchmark (Done — retimed at 8.7×)

```bash
# Fit normalized split conformal quantile strictly on the 200-sample Calibration Set
python -m morphcheck.ml.conformal \
  --data-dir data/full \
  --ckpt-dir checkpoints/full \
  --alpha 0.02 \
  --ood-percentile 84.0 \
  --device cuda

# Benchmark Uncalibrated GNN vs MorphCheck on ID Test & OOD Stress-Test Sets
python -m morphcheck.ml.benchmark \
  --data-dir data/full \
  --ckpt-dir checkpoints/full \
  --device cuda
```

Verify in stdout that:
- `Speedup` is **8.7×** on RTX 3060 (`28.56 ms` GNN vs `249.22 ms` scikit-fem FEA).
- `OOD Unsafe FNs -> MorphCheck: 0` while `Uncalibrated > 0`.

---

## 5. Launch the Live Stage Demo (Next step)

Terminal 1 (FastAPI backend — auto-loads `full` 12k-tet model):
```bash
conda activate morphcheck
uvicorn morphcheck.api.main:app --host 0.0.0.0 --port 8000
```

Terminal 2 (React + Three.js workbench):
```bash
cd frontend
pnpm install
pnpm dev --host
```

Open `http://localhost:5173`.

---

## 6. 60-Second Live Stage Demo Script

1. **Start on `Nominal safe`**: Drag `Flange length` and `Tip load` inside the blue **Trained range** band. Point out the top-right latency counter (**~29 ms GNN vs ~249 ms FEA**) and the smooth 3D von Mises **Stress Field** updating in real time.
2. **Drag `Wall thickness` left into the hatched amber `Extrapolation` zone** (or click **`Thin-wall extrapolation`**):
   - Watch the **Conformal upper bound** bar on the right expand rapidly and cross the red **276 MPa Yield Strength** line.
   - **Solver Escalation** triggers automatically and runs live `scikit-fem` 3D FEA (~0.25–0.4 s).
   - Point to the **Safety gate comparison**: the **Uncalibrated neural surrogate** silently approved the thin bracket as safe, while **MorphCheck** caught the failure and displays **`Unsafe false negative prevented`**.
3. **Click `Benchmark` in the top bar**: Show the two headline numbers judges love — **Speedup** and **0 Unsafe False Negatives** across the entire **OOD Stress-Test Set**.
