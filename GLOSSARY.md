# MorphCheck

An uncertainty-aware neural Finite Element Analysis (FEA) surrogate for interactive 3D structural bracket editing that routes out-of-distribution or borderline designs to a ground-truth solver.

## Language

### Geometry & Physics

**Bracket Design**:
A parametric 3D L-bracket defined by geometric slider parameters (such as wall thickness, fillet radius, flange length, and mounting hole radius) under fixed mounting and static tip load boundary conditions.
_Avoid_: Part, shape, CAD model, sample

**Base Mesh**:
The single Gmsh-generated 3D tetrahedral mesh of a nominal **Bracket Design** whose vertex coordinates are analytically morphed to represent any slider configuration.
_Avoid_: Template, reference mesh, static mesh

**Stress Field**:
The per-node von Mises stress distribution across a **Bracket Design**'s 3D tetrahedral mesh, paired with nodal displacement under linear elastic static loading.
_Avoid_: Heatmap, output, prediction map

**Yield Strength**:
The maximum allowable von Mises stress for the bracket's isotropic material before structural failure (factor of safety = 1).
_Avoid_: Limit, threshold, breaking point

**Unsafe Design**:
A **Bracket Design** whose ground-truth peak von Mises stress meets or exceeds **Yield Strength**.
_Avoid_: Failed part, broken bracket, invalid geometry

### Uncertainty & Safety

**Raw Uncertainty**:
The uncalibrated epistemic spread across the GNN ensemble's predictions for a **Bracket Design**, used to scale conformal intervals so out-of-distribution geometries widen their bounds.
_Avoid_: Variance, confidence score, std

**Calibration Set**:
A held-out split of in-distribution **Bracket Design**s excluded from GNN training and used solely to compute the conformal quantile for the **Conformal Upper Bound**.
_Avoid_: Validation set, dev set

**Out-of-Distribution (OOD) Stress-Test Set**:
An evaluation split of **Bracket Design**s with parameters outside the training envelope (such as ultra-thin walls or sharp fillets) used to measure **Unsafe False Negative** rates.
_Avoid_: Edge cases, extreme test set

**Conformal Upper Bound**:
The calibrated upper confidence limit on peak von Mises stress obtained by adding a conformal quantile scaled by predicted uncertainty to the surrogate's point estimate.
_Avoid_: Confidence interval, safety margin, error bar

**Solver Escalation**:
Automatic routing of a **Bracket Design** from the neural surrogate to the ground-truth FEA solver whenever the **Conformal Upper Bound** reaches **Yield Strength** or the conformal uncertainty width exceeds the out-of-distribution threshold.
_Avoid_: Fallback, alert, solver check, re-run

**Unsafe False Negative**:
An evaluation failure where MorphCheck approves an **Unsafe Design** as safe without triggering **Solver Escalation**.
_Avoid_: Missed failure, hallucination, false safe
