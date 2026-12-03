# Parametric Mesh Morphing for Live Editing

Interactive 3D slider dragging requires ~15–25 ms updates and zero meshing crashes on stage. We generate one high-quality 3D tetrahedral **Base Mesh** with Gmsh and analytically morph its vertex coordinates for every **Bracket Design**, while still feeding relative 3D edge vectors into the mesh GNN and solving real 3D FEA with `scikit-fem` on the morphed mesh.

## Considered Options

- **Full Gmsh remeshing per slider move**: Supports arbitrary topology changes, but adds 200–400 ms latency per drag and risks meshing failures at extreme out-of-distribution geometries during a live demo.
