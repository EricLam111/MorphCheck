"""Analytical diffeomorphic morpher for the parametric 3D L-bracket."""

from __future__ import annotations

import numpy as np

from morphcheck.config import BracketParams
from morphcheck.geometry.base_mesh import (
    BaseMesh,
    HOLE_CENTER_Y_MM,
    UPPER_PATCH_BOTTOM_Y_MM,
)


def morph_bracket(base_mesh: BaseMesh, params: BracketParams) -> np.ndarray:
    """Map Base Mesh parametric coordinates to 3D Cartesian coordinates (mm).

    Coordinate frame (Y up):
    - Outer vertical back face: x = 0
    - Outer horizontal bottom face: y = 0
    - Inner corner fillet: quarter-circle centered at (t + r, t + r) with radius r
    - Horizontal flange tip: x = t + flange_length
    - Width along Z: [-20, +20] mm
    """
    t = float(params.wall_thickness)
    r = float(params.fillet_radius)
    L = float(params.flange_length)
    rh = float(params.hole_radius)

    n = base_mesh.num_nodes
    coords = np.empty((n, 3), dtype=np.float64)

    zone = base_mesh.zone
    eta = base_mesh.eta
    u = base_mesh.param_u
    v = base_mesh.param_v

    # Zone 0: Upper vertical leg O-grid around cylindrical mounting hole
    m0 = zone == 0
    if np.any(m0):
        alpha = u[m0]
        theta = v[m0]
        y_in = HOLE_CENTER_Y_MM + rh * np.sin(theta)
        z_in = rh * np.cos(theta)
        coords[m0, 0] = t * eta[m0]
        coords[m0, 1] = (1.0 - alpha) * y_in + alpha * base_mesh.outer_y[m0]
        coords[m0, 2] = (1.0 - alpha) * z_in + alpha * base_mesh.outer_z[m0]

    # Zone 1: Lower vertical leg transition from y = 42.0 down to y = t + r
    m1 = zone == 1
    if np.any(m1):
        s = u[m1]
        y_end = t + r
        coords[m1, 0] = t * eta[m1]
        coords[m1, 1] = UPPER_PATCH_BOTTOM_Y_MM * (1.0 - s) + y_end * s
        coords[m1, 2] = v[m1]

    # Zone 2: 90-degree concentric fillet bend around (t + r, t + r)
    m2 = zone == 2
    if np.any(m2):
        s = u[m2]
        theta = np.pi + 0.5 * np.pi * s
        rho = r + t * (1.0 - eta[m2])
        cx = t + r
        cy = t + r
        coords[m2, 0] = cx + rho * np.cos(theta)
        coords[m2, 1] = cy + rho * np.sin(theta)
        coords[m2, 2] = v[m2]

    # Zone 3: Horizontal flange from x = t + r out to x = t + L
    m3 = zone == 3
    if np.any(m3):
        s = u[m3]
        x_start = t + r
        x_end = t + L
        coords[m3, 0] = x_start * (1.0 - s) + x_end * s
        coords[m3, 1] = t * eta[m3]
        coords[m3, 2] = v[m3]

    return coords


def check_tet_volumes(coords: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Compute signed volumes for all tetrahedra (positive = valid right-handed)."""
    p0 = coords[tets[:, 0]]
    p1 = coords[tets[:, 1]]
    p2 = coords[tets[:, 2]]
    p3 = coords[tets[:, 3]]
    cross = np.cross(p1 - p0, p2 - p0)
    return np.einsum("ij,ij->i", cross, p3 - p0) / 6.0
