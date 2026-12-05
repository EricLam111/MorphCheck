# MorphCheck — Uncertainty-Aware Neural FEA Surrogate

> **Note for Humans (Project Status: Stopped)**
>
> - **Purpose:** MorphCheck was built as an AI for Science prototype to test whether pairing a 5-model 3D MeshGraphNet surrogate with Normalized Split Conformal Prediction can provide real-time 3D stress feedback during interactive bracket editing while flagging out-of-distribution geometries and escalating them to a real FEA solver (`scikit-fem`) with zero unsafe false negatives.
> - **Why development is stopped:**
>   1. **Narrow scope:** The surrogate only supports a single parametric 3D L-bracket under linear elastic static loading with fixed-topology mesh morphing. Supporting arbitrary CAD uploads, nonlinear plasticity, or multi-part assemblies would require variable-topology meshing and much larger datasets.
>   2. **Limited real-world speedup at this scale:** On the 12,000-tet mesh (RTX 3060 + 24-core CPU), batch-1 speedup was `8.7×` (`28.56 ms` 5-model GNN vs `249.22 ms` `scikit-fem`)—PyTorch's 3D `index_add_` scatter bottlenecks small-graph GPU inference, while linear FEA at 12k tets is already fast enough that `80×+` speedups would require much finer/nonlinear simulations or custom sparse GPU kernels.
>   3. **Compute & data cost:** Training the 5-model ensemble took ~2 hours on an RTX 3060 for a single bracket family, making generalization across diverse engineering parts costly without dedicated compute.

**Track:** AI for Science  
**Domain:** Interactive 3D structural mechanics & conformal uncertainty quantification

Pure neural surrogates for engineering simulation are fast, but they silently hallucinate unsafe stress numbers the moment a user edits a geometry outside the training distribution. **MorphCheck** pairs a 5-model pure-PyTorch **MeshGraphNet** ensemble with **Normalized Split Conformal Prediction** and automatic **Solver Escalation** to a real 3D Finite Element Analysis (`scikit-fem`) solver—delivering real-time 3D stress feedback on in-distribution edits and **zero unsafe false negatives** on out-of-distribution geometries.

---

## Production Benchmark (`full` 12,000-Tet Model, RTX 3060)

Trained on **1,000 In-Distribution** 3D linear elastic static FEA runs (`650` train / `200` conformal calibration / `150` ID test) and stress-tested on **150 Out-of-Distribution** designs (`6061-T6 Aluminum`, Yield Strength `276 MPa`, `2,850` nodes / `12,000` tetrahedra):

| Metric | Uncalibrated Neural Surrogate | MorphCheck (Conformal + FEA Gate) |
| :--- | :---: | :---: |
| **OOD Unsafe False Negatives** (`140` unsafe OOD designs) | **61 / 140** (43.6% missed) | **0 / 140** (100% caught) |
| **In-Distribution Peak Stress MAE** (`150` ID designs) | — | **7.51 MPa** (`R² = 0.9731`) |
| **In-Distribution Escalation Rate** | 0% | **15.3%** (`84.7%` skip FEA) |
| **Conformal Calibration** (`n = 200`, `α = 0.02`) | None | `q = 2.321`, OOD gate `17.39 MPa` |

*See [data/full/benchmark_report.json](./data/full/benchmark_report.json) for all 300 per-design evaluation records.*

*RTX 3060 wall-clock: 5-model GNN **28.56 ms** vs scikit-fem 3D FEA **249.22 ms** → **8.7×** speedup on designs that skip escalation (batch 1).*

---

## System Architecture

```text
5 Parametric Sliders (wall_thickness, fillet_radius, flange_length, hole_radius, tip_load)
   │
   ▼
[1] Analytical Diffeomorphic Morpher  ──► 2,850-node / 12,000-tet 3D L-Bracket (det J > 0)
   │
   ▼
[2] Fused 5-Model Pure-PyTorch MeshGraphNet Ensemble (torch.bmm + Randomized Priors)
   ├──► Mean 3D Stress Field (per-node von Mises MPa + 3D displacement mm)
   └──► Raw Uncertainty û(x) (epistemic ensemble spread)
   │
   ▼
[3] Dual-Trigger Normalized Split Conformal Gate
   ├──► Conformal Upper Bound = σ̂_max + q_{1-α} · (û + ε)
   └──► Trigger Solver Escalation if:
          (a) Conformal Upper Bound >= 276 MPa Yield Strength, OR
          (b) Uncertainty Width > 17.39 MPa OOD Gate
   │
   ├── NO  ──► Instant 3D Heatmap ("Verified fast")
   └── YES ──► [4] Automatic 3D Linear Elastic FEA (scikit-fem / scipy)
                  ──► Ground-Truth Stress Field + "Unsafe false negative prevented"
```

---

## Quickstart (Run Locally with Pretrained `full` Weights)

The repository includes the production `full` checkpoint (`checkpoints/full/ensemble.pt`, `2.75 MB`), conformal parameters, base mesh, and benchmark report—ready to run immediately.

### 1. Backend (FastAPI + PyTorch + `scikit-fem`)
```bash
conda create -y -n morphcheck python=3.12 pip
conda activate morphcheck

pip install torch --index-url https://download.pytorch.org/whl/cu124   # or /whl/cpu without GPU
pip install -e backend

# Auto-detects and loads the production `full` 12,000-tet ensemble
uvicorn morphcheck.api.main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend (React + Three.js `@react-three/fiber` + Recharts)
```bash
cd frontend
pnpm install
pnpm dev
```
Open `http://127.0.0.1:5173`.

### 3. Optional: Re-Measure CUDA Speedup on RTX 3060
After pulling the fused 5-model ensemble predictor onto your CUDA machine, run a quick in-place timing refresh:
```bash
python -m morphcheck.ml.benchmark --retime --data-dir data/full --ckpt-dir checkpoints/full --fea-backend skfem --device cuda
```

---

## Documentation & Architecture Decisions
- [GLOSSARY.md](./GLOSSARY.md) — Canonical domain terminology
- [UBUNTU_GPU_TODO.md](./UBUNTU_GPU_TODO.md) — Ubuntu + RTX 3060 training, retiming, and 60-second stage demo script
- [docs/adr/](./docs/adr/) — Architecture Decision Records (`0001`–`0005`)
