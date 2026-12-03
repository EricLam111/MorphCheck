"""3D linear elastic tetrahedral FEA solver (scikit-fem primary + scipy sparse fallback)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from morphcheck.config import (
    BracketParams,
    POISSON_RATIO,
    YOUNGS_MODULUS_MPA,
)
from morphcheck.geometry.base_mesh import BaseMesh

try:
    import skfem
    from skfem.models.elasticity import linear_elasticity

    HAS_SKFEM = True
except Exception:
    HAS_SKFEM = False


@dataclass
class FEAResult:
    nodal_von_mises: np.ndarray     # (N,) MPa
    nodal_displacement: np.ndarray  # (N, 3) mm
    peak_von_mises: float           # MPa
    solve_time_ms: float            # wall-clock ms
    solver_backend: str             # "skfem" or "scipy"


def _lame_parameters(E: float = YOUNGS_MODULUS_MPA, nu: float = POISSON_RATIO) -> tuple[float, float]:
    mu = E / (2.0 * (1.0 + nu))
    lam = (E * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return lam, mu


def _elasticity_matrix(lam: float, mu: float) -> np.ndarray:
    c11 = lam + 2.0 * mu
    return np.array(
        [
            [c11, lam, lam, 0.0, 0.0, 0.0],
            [lam, c11, lam, 0.0, 0.0, 0.0],
            [lam, lam, c11, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, mu, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, mu, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, mu],
        ],
        dtype=np.float64,
    )


def _tet_b_matrices_and_volumes(coords: np.ndarray, tets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute CST strain-displacement matrices B (M, 6, 12) and volumes (M,)."""
    p0 = coords[tets[:, 0]]
    p1 = coords[tets[:, 1]]
    p2 = coords[tets[:, 2]]
    p3 = coords[tets[:, 3]]

    # Jacobian columns: [p1 - p0, p2 - p0, p3 - p0]
    J = np.stack([p1 - p0, p2 - p0, p3 - p0], axis=2)  # (M, 3, 3)
    detJ = np.linalg.det(J)
    vols = detJ / 6.0
    if np.any(vols <= 0.0):
        raise ValueError(f"Non-positive tetrahedral volume detected: min={vols.min():.6e}")

    # Physical gradients of P1 shape functions: (M, 3, 4)
    grad_ref = np.array(
        [
            [-1.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    J_inv_T = np.linalg.inv(J).transpose(0, 2, 1)  # (M, 3, 3)
    grad_N = np.einsum("mij,jk->mik", J_inv_T, grad_ref)  # (M, 3, 4)

    m = tets.shape[0]
    B = np.zeros((m, 6, 12), dtype=np.float64)
    for a in range(4):
        gx = grad_N[:, 0, a]
        gy = grad_N[:, 1, a]
        gz = grad_N[:, 2, a]
        c = 3 * a
        B[:, 0, c] = gx
        B[:, 1, c + 1] = gy
        B[:, 2, c + 2] = gz
        B[:, 3, c] = gy
        B[:, 3, c + 1] = gx
        B[:, 4, c + 1] = gz
        B[:, 4, c + 2] = gy
        B[:, 5, c] = gz
        B[:, 5, c + 2] = gx

    return B, vols


def _recover_nodal_von_mises(
    coords: np.ndarray,
    tets: np.ndarray,
    disp: np.ndarray,
    D: np.ndarray,
    B: np.ndarray | None = None,
    vols: np.ndarray | None = None,
) -> np.ndarray:
    """Compute volume-weighted nodal von Mises stress (MPa) from nodal displacements."""
    if B is None or vols is None:
        B, vols = _tet_b_matrices_and_volumes(coords, tets)

    # Gather element nodal displacements: (M, 12)
    u_e = disp[tets].reshape(tets.shape[0], 12)
    strain = np.einsum("mij,mj->mi", B, u_e)      # (M, 6)
    stress = strain @ D.T                          # (M, 6)

    sxx, syy, szz = stress[:, 0], stress[:, 1], stress[:, 2]
    txy, tyz, txz = stress[:, 3], stress[:, 4], stress[:, 5]
    vm_elem = np.sqrt(
        np.maximum(
            0.0,
            0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
            + 3.0 * (txy ** 2 + tyz ** 2 + txz ** 2),
        )
    )

    # Volume-weighted projection onto vertices
    n_nodes = coords.shape[0]
    nodal_num = np.zeros(n_nodes, dtype=np.float64)
    nodal_den = np.zeros(n_nodes, dtype=np.float64)
    weighted = vm_elem * vols
    for a in range(4):
        np.add.at(nodal_num, tets[:, a], weighted)
        np.add.at(nodal_den, tets[:, a], vols)

    return nodal_num / np.maximum(nodal_den, 1e-12)


def _solve_scipy(base_mesh: BaseMesh, coords: np.ndarray, params: BracketParams) -> FEAResult:
    t0 = time.perf_counter()
    lam, mu = _lame_parameters()
    D = _elasticity_matrix(lam, mu)
    tets = base_mesh.tets
    n_nodes = coords.shape[0]

    B, vols = _tet_b_matrices_and_volumes(coords, tets)
    # Ke = V * B^T D B: (M, 12, 12)
    DB = np.einsum("ij,mjk->mik", D, B)
    Ke = np.einsum("mji,mjk,m->mik", B, DB, vols)

    # Global DOF indices per tet: (M, 12)
    dofs = np.empty((tets.shape[0], 12), dtype=np.int64)
    for a in range(4):
        dofs[:, 3 * a] = 3 * tets[:, a]
        dofs[:, 3 * a + 1] = 3 * tets[:, a] + 1
        dofs[:, 3 * a + 2] = 3 * tets[:, a] + 2

    rows = np.repeat(dofs, 12, axis=1).ravel()
    cols = np.tile(dofs, (1, 12)).ravel()
    K = sparse.coo_matrix((Ke.ravel(), (rows, cols)), shape=(3 * n_nodes, 3 * n_nodes)).tocsc()

    # Load vector: downward (-y) total force = -tip_load distributed over load_node_mask
    f = np.zeros(3 * n_nodes, dtype=np.float64)
    load_idx = np.flatnonzero(base_mesh.load_node_mask)
    f[3 * load_idx + 1] = -float(params.tip_load) / float(len(load_idx))

    # Condense fixed DOFs
    fixed_nodes = np.flatnonzero(base_mesh.fixed_node_mask)
    fixed_dofs = np.concatenate([3 * fixed_nodes, 3 * fixed_nodes + 1, 3 * fixed_nodes + 2])
    free_mask = np.ones(3 * n_nodes, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.flatnonzero(free_mask)

    u = np.zeros(3 * n_nodes, dtype=np.float64)
    K_ff = K[free_dofs, :][:, free_dofs]
    u[free_dofs] = spsolve(K_ff, f[free_dofs])

    disp = u.reshape(n_nodes, 3)
    nodal_vm = _recover_nodal_von_mises(coords, tets, disp, D, B=B, vols=vols)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return FEAResult(
        nodal_von_mises=nodal_vm.astype(np.float32),
        nodal_displacement=disp.astype(np.float32),
        peak_von_mises=float(nodal_vm.max()),
        solve_time_ms=elapsed_ms,
        solver_backend="scipy",
    )


def _solve_skfem(base_mesh: BaseMesh, coords: np.ndarray, params: BracketParams) -> FEAResult:
    if not HAS_SKFEM:
        raise RuntimeError("scikit-fem is not installed in this Python environment.")
    t0 = time.perf_counter()
    lam, mu = _lame_parameters()
    D = _elasticity_matrix(lam, mu)
    tets = base_mesh.tets
    n_nodes = coords.shape[0]

    mesh = skfem.MeshTet(
        np.ascontiguousarray(coords.T, dtype=np.float64),
        np.ascontiguousarray(tets.T, dtype=np.int64),
    )
    elem = skfem.ElementVector(skfem.ElementTetP1())
    basis = skfem.Basis(mesh, elem)

    K = skfem.asm(linear_elasticity(lam, mu), basis)

    # Map node indices to skfem vector DOFs (nodal_dofs shape: (3, N))
    nodal_dofs = basis.nodal_dofs  # (3, n_nodes)
    f = np.zeros(basis.N, dtype=np.float64)
    load_idx = np.flatnonzero(base_mesh.load_node_mask)
    f[nodal_dofs[1, load_idx]] = -float(params.tip_load) / float(len(load_idx))

    fixed_idx = np.flatnonzero(base_mesh.fixed_node_mask)
    fixed_dofs = nodal_dofs[:, fixed_idx].ravel()

    u_flat = skfem.solve(*skfem.condense(K, f, D=fixed_dofs))
    disp = np.column_stack(
        [
            u_flat[nodal_dofs[0]],
            u_flat[nodal_dofs[1]],
            u_flat[nodal_dofs[2]],
        ]
    )

    nodal_vm = _recover_nodal_von_mises(coords, tets, disp, D)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return FEAResult(
        nodal_von_mises=nodal_vm.astype(np.float32),
        nodal_displacement=disp.astype(np.float32),
        peak_von_mises=float(nodal_vm.max()),
        solve_time_ms=elapsed_ms,
        solver_backend="skfem",
    )


def solve_bracket_fea(
    base_mesh: BaseMesh,
    coords: np.ndarray,
    params: BracketParams,
    backend: str = "auto",
) -> FEAResult:
    """Solve 3D linear elastic static FEA for a morphed Bracket Design."""
    if backend == "auto":
        chosen = "skfem" if HAS_SKFEM else "scipy"
    else:
        chosen = backend

    if chosen == "skfem":
        return _solve_skfem(base_mesh, coords, params)
    if chosen == "scipy":
        return _solve_scipy(base_mesh, coords, params)
    raise ValueError(f"Unknown FEA backend '{backend}'. Expected 'auto', 'skfem', or 'scipy'.")
