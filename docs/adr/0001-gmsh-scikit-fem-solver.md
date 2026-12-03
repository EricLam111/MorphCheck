# Use Gmsh and scikit-fem as Ground-Truth FEA Solver

MorphCheck requires an open-source 3D linear elastic FEA solver for both offline dataset generation and live stage verification within 1–3 seconds. We chose Gmsh + `scikit-fem` because it installs natively via pip across both Windows (development) and Ubuntu Linux (dataset generation and demo runtime), avoiding Docker/WSL overhead while solving 2k–5k node tetrahedral meshes fast enough for interactive escalation.

## Considered Options

- **FEniCSx**: Industry-standard open-source PDE solver, but heavier installation and requires Docker/WSL on Windows, slowing down cross-OS development.
- **CalculiX (`ccx`)**: Mature mechanical FEA solver, but relies on external `.inp`/`.frd` text-file pipelines that add parsing complexity for real-time API escalation.
