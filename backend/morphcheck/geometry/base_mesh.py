"""Parametric 3D L-bracket Base Mesh generator with conforming tetrahedral topology."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from morphcheck.config import BRACKET_WIDTH_MM, VERTICAL_LEG_HEIGHT_MM


HOLE_CENTER_Y_MM: float = 61.0
UPPER_PATCH_BOTTOM_Y_MM: float = 42.0
UPPER_PATCH_TOP_Y_MM: float = VERTICAL_LEG_HEIGHT_MM  # 80.0


@dataclass
class BaseMesh:
    """Conforming 3D tetrahedral Base Mesh with parametric coordinates for morphing."""

    density: str
    # Parametric metadata per node (N,)
    zone: np.ndarray            # 0=upper_hole_ogrid, 1=lower_leg, 2=bend, 3=flange
    eta: np.ndarray             # [0, 1] thickness coordinate (0=outer, 1=inner)
    param_u: np.ndarray         # zone 0: radial alpha in [0,1]; zones 1..3: spine s in [0,1]
    param_v: np.ndarray         # zone 0: angle theta; zones 1..3: z in [-W/2, W/2]
    outer_y: np.ndarray         # zone 0: outer boundary y on upper patch
    outer_z: np.ndarray         # zone 0: outer boundary z on upper patch
    # Mesh connectivity
    tets: np.ndarray            # (M, 4) int64
    edges: np.ndarray           # (E, 2) int64 bidirectional graph edges
    surface_tris: np.ndarray    # (F, 3) int64 outward-oriented boundary triangles
    # Boundary condition masks
    fixed_node_mask: np.ndarray     # (N,) bool
    load_node_mask: np.ndarray      # (N,) bool
    surface_node_mask: np.ndarray   # (N,) bool

    @property
    def num_nodes(self) -> int:
        return int(self.zone.shape[0])

    @property
    def num_tets(self) -> int:
        return int(self.tets.shape[0])

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            density=np.array(self.density),
            zone=self.zone,
            eta=self.eta,
            param_u=self.param_u,
            param_v=self.param_v,
            outer_y=self.outer_y,
            outer_z=self.outer_z,
            tets=self.tets,
            edges=self.edges,
            surface_tris=self.surface_tris,
            fixed_node_mask=self.fixed_node_mask,
            load_node_mask=self.load_node_mask,
            surface_node_mask=self.surface_node_mask,
        )

    @classmethod
    def load(cls, path: str | Path) -> "BaseMesh":
        d = np.load(path, allow_pickle=False)
        return cls(
            density=str(d["density"].item()),
            zone=d["zone"],
            eta=d["eta"],
            param_u=d["param_u"],
            param_v=d["param_v"],
            outer_y=d["outer_y"],
            outer_z=d["outer_z"],
            tets=d["tets"],
            edges=d["edges"],
            surface_tris=d["surface_tris"],
            fixed_node_mask=d["fixed_node_mask"],
            load_node_mask=d["load_node_mask"],
            surface_node_mask=d["surface_node_mask"],
        )


def _density_params(density: str) -> Dict[str, int]:
    """Grid counts tuned for target node/tet counts and FEA solve speed."""
    if density == "smoke":
        return {"n_side": 4, "n_rad": 2, "n_leg": 2, "n_bend": 4, "n_flange": 6, "n_thick": 2}
    if density == "demo":
        # ~1,750 nodes, ~7,400 tets: FEA solve ~0.4-1.2s, GNN ensemble ~12-20ms
        return {"n_side": 8, "n_rad": 4, "n_leg": 3, "n_bend": 8, "n_flange": 12, "n_thick": 3}
    if density == "full":
        # ~3,200 nodes, ~14,500 tets: Ubuntu + RTX 3060 production density
        return {"n_side": 10, "n_rad": 5, "n_leg": 4, "n_bend": 10, "n_flange": 16, "n_thick": 4}
    raise ValueError(f"Unknown density '{density}'. Expected 'smoke', 'demo', or 'full'.")


def _extract_edges(tets: np.ndarray) -> np.ndarray:
    """Extract unique bidirectional graph edges (E, 2) from tetrahedra."""
    pairs = np.concatenate(
        [
            tets[:, [0, 1]],
            tets[:, [0, 2]],
            tets[:, [0, 3]],
            tets[:, [1, 2]],
            tets[:, [1, 3]],
            tets[:, [2, 3]],
        ],
        axis=0,
    )
    undirected = np.sort(pairs, axis=1)
    unique_undirected = np.unique(undirected, axis=0)
    bidirectional = np.concatenate([unique_undirected, unique_undirected[:, ::-1]], axis=0)
    return bidirectional.astype(np.int64)


def _extract_surface_tris(tets: np.ndarray, nominal_coords: np.ndarray) -> np.ndarray:
    """Extract outward-oriented boundary triangles (faces belonging to exactly 1 tet)."""
    # All 4 faces per tet, with opposite vertex index to orient outward
    face_defs = [
        ([0, 1, 2], 3),
        ([0, 1, 3], 2),
        ([0, 2, 3], 1),
        ([1, 2, 3], 0),
    ]
    all_faces = []
    all_opp = []
    for f_idx, opp_idx in face_defs:
        all_faces.append(tets[:, f_idx])
        all_opp.append(tets[:, opp_idx])
    faces = np.concatenate(all_faces, axis=0)
    opp = np.concatenate(all_opp, axis=0)

    sorted_faces = np.sort(faces, axis=1)
    _, idx, counts = np.unique(sorted_faces, axis=0, return_index=True, return_counts=True)
    boundary_mask = counts == 1
    b_indices = idx[boundary_mask]
    b_faces = faces[b_indices].copy()
    b_opp = opp[b_indices]

    # Orient each boundary triangle outward (normal points away from opposite tet vertex)
    p0 = nominal_coords[b_faces[:, 0]]
    p1 = nominal_coords[b_faces[:, 1]]
    p2 = nominal_coords[b_faces[:, 2]]
    p_opp = nominal_coords[b_opp]

    normal = np.cross(p1 - p0, p2 - p0)
    inward_vec = p_opp - p0
    dot = np.einsum("ij,ij->i", normal, inward_vec)
    flip = dot > 0.0
    b_faces[flip] = b_faces[flip][:, [0, 2, 1]]
    return b_faces.astype(np.int64)


def build_base_mesh(density: str = "demo") -> BaseMesh:
    """Construct a conforming 3D tetrahedral Base Mesh for the parametric L-bracket.

    Topology:
    - Zone 0: 4-sector O-grid on the upper vertical leg [42, 80] x [-20, 20] around
      the cylindrical mounting hole centered at (y=61, z=0).
    - Zone 1: Lower vertical leg strip stitched node-for-node to Zone 0's bottom edge.
    - Zone 2: 90-degree concentric fillet bend.
    - Zone 3: Horizontal flange extending to the loaded tip.
    Extruded through `n_thick` thickness layers and decomposed into conforming prisms -> 3 tets.
    """
    cfg = _density_params(density)
    n_side = cfg["n_side"]
    n_rad = cfg["n_rad"]
    n_leg = cfg["n_leg"]
    n_bend = cfg["n_bend"]
    n_flange = cfg["n_flange"]
    n_thick = cfg["n_thick"]

    half_w = BRACKET_WIDTH_MM * 0.5
    y_bot = UPPER_PATCH_BOTTOM_Y_MM
    y_top = UPPER_PATCH_TOP_Y_MM

    # 2D node arrays (will be extruded across n_thick + 1 thickness layers)
    nodes_zone: List[int] = []
    nodes_u: List[float] = []
    nodes_v: List[float] = []
    nodes_oy: List[float] = []
    nodes_oz: List[float] = []
    nodes_is_hole_rim: List[bool] = []
    nodes_is_tip: List[bool] = []

    def add_2d_node(
        z_id: int,
        u: float,
        v: float,
        oy: float = 0.0,
        oz: float = 0.0,
        is_hole: bool = False,
        is_tip: bool = False,
    ) -> int:
        idx = len(nodes_zone)
        nodes_zone.append(z_id)
        nodes_u.append(u)
        nodes_v.append(v)
        nodes_oy.append(oy)
        nodes_oz.append(oz)
        nodes_is_hole_rim.append(is_hole)
        nodes_is_tip.append(is_tip)
        return idx

    # Build 4-sector O-grid on upper vertical leg (Zone 0)
    # Sectors counterclockwise in (z, y) plane:
    # 0: Right (+z), theta in [-pi/4, +pi/4]
    # 1: Top   (+y), theta in [+pi/4, +3pi/4]
    # 2: Left  (-z), theta in [+3pi/4, +5pi/4]
    # 3: Bottom(-y), theta in [+5pi/4, +7pi/4]  <-- outer edge stitches to Zone 1!
    n_ring = 4 * n_side
    ogrid = np.empty((n_rad + 1, n_ring), dtype=np.int64)

    for r_i in range(n_rad + 1):
        alpha = r_i / n_rad
        for k in range(n_ring):
            sector = k // n_side
            j = k % n_side
            t_seg = j / n_side  # [0, 1) along this sector edge

            if sector == 0:  # Right edge: z = +half_w, y from y_bot to y_top
                theta = -0.25 * np.pi + t_seg * (0.5 * np.pi)
                oy = y_bot + t_seg * (y_top - y_bot)
                oz = half_w
            elif sector == 1:  # Top edge: y = y_top, z from +half_w to -half_w
                theta = 0.25 * np.pi + t_seg * (0.5 * np.pi)
                oy = y_top
                oz = half_w - t_seg * (2.0 * half_w)
            elif sector == 2:  # Left edge: z = -half_w, y from y_top to y_bot
                theta = 0.75 * np.pi + t_seg * (0.5 * np.pi)
                oy = y_top - t_seg * (y_top - y_bot)
                oz = -half_w
            else:  # sector == 3, Bottom edge: y = y_bot, z from -half_w to +half_w
                theta = 1.25 * np.pi + t_seg * (0.5 * np.pi)
                oy = y_bot
                oz = -half_w + t_seg * (2.0 * half_w)

            ogrid[r_i, k] = add_2d_node(
                z_id=0,
                u=alpha,
                v=theta,
                oy=oy,
                oz=oz,
                is_hole=(r_i == 0),
                is_tip=False,
            )

    quads_2d: List[Tuple[int, int, int, int]] = []
    for r_i in range(n_rad):
        for k in range(n_ring):
            k_next = (k + 1) % n_ring
            quads_2d.append(
                (
                    int(ogrid[r_i, k]),
                    int(ogrid[r_i + 1, k]),
                    int(ogrid[r_i + 1, k_next]),
                    int(ogrid[r_i, k_next]),
                )
            )

    # Seam row from bottom edge of Zone 0: z from -half_w to +half_w (n_side + 1 nodes)
    seam_row = [int(ogrid[n_rad, (3 * n_side + j) % n_ring]) for j in range(n_side + 1)]
    z_coords = np.linspace(-half_w, half_w, n_side + 1)

    def append_strip(
        prev_row: List[int],
        zone_id: int,
        n_steps: int,
        mark_last_as_tip: bool = False,
    ) -> List[int]:
        cur_prev = prev_row
        for step in range(1, n_steps + 1):
            s_val = step / n_steps
            is_tip_row = mark_last_as_tip and (step == n_steps)
            new_row = [
                add_2d_node(
                    z_id=zone_id,
                    u=s_val,
                    v=float(z_coords[j]),
                    is_hole=False,
                    is_tip=is_tip_row,
                )
                for j in range(n_side + 1)
            ]
            for j in range(n_side):
                quads_2d.append((cur_prev[j], new_row[j], new_row[j + 1], cur_prev[j + 1]))
            cur_prev = new_row
        return cur_prev

    # Zone 1 (lower vertical leg) -> Zone 2 (90-deg fillet bend) -> Zone 3 (horizontal flange)
    row_after_leg = append_strip(seam_row, zone_id=1, n_steps=n_leg)
    row_after_bend = append_strip(row_after_leg, zone_id=2, n_steps=n_bend)
    append_strip(row_after_bend, zone_id=3, n_steps=n_flange, mark_last_as_tip=True)

    # Triangulate each 2D quad into 2 triangles
    tris_2d: List[Tuple[int, int, int]] = []
    for a, b, c, d in quads_2d:
        tris_2d.append((a, b, c))
        tris_2d.append((a, c, d))

    # Extrude 2D mesh through n_thick + 1 thickness layers (eta in [0, 1])
    n2d = len(nodes_zone)
    n_layers = n_thick + 1
    eta_levels = np.linspace(0.0, 1.0, n_layers)

    zone_3d = np.tile(np.array(nodes_zone, dtype=np.int64), n_layers)
    u_3d = np.tile(np.array(nodes_u, dtype=np.float64), n_layers)
    v_3d = np.tile(np.array(nodes_v, dtype=np.float64), n_layers)
    oy_3d = np.tile(np.array(nodes_oy, dtype=np.float64), n_layers)
    oz_3d = np.tile(np.array(nodes_oz, dtype=np.float64), n_layers)
    eta_3d = np.repeat(eta_levels, n2d)

    is_hole_3d = np.tile(np.array(nodes_is_hole_rim, dtype=bool), n_layers)
    is_tip_3d = np.tile(np.array(nodes_is_tip, dtype=bool), n_layers)

    # Fixed boundary: back mounting face of upper vertical leg (zone 0, eta == 0) + hole rim
    fixed_mask = ((zone_3d == 0) & (eta_3d <= 1e-9)) | is_hole_3d
    load_mask = is_tip_3d

    # Conforming prism-to-3-tet decomposition using globally sorted 2D vertex IDs
    tets_list: List[Tuple[int, int, int, int]] = []
    for layer in range(n_thick):
        off0 = layer * n2d
        off1 = (layer + 1) * n2d
        for i0, i1, i2 in tris_2d:
            a, b, c = sorted((i0, i1, i2))
            a0, b0, c0 = off0 + a, off0 + b, off0 + c
            a1, b1, c1 = off1 + a, off1 + b, off1 + c
            tets_list.append((a0, b0, c0, c1))
            tets_list.append((a0, b0, c1, b1))
            tets_list.append((a0, b1, c1, a1))

    tets = np.array(tets_list, dtype=np.int64)

    # Build temporary BaseMesh to compute nominal coordinates and orient all tets positively
    temp_mesh = BaseMesh(
        density=density,
        zone=zone_3d,
        eta=eta_3d,
        param_u=u_3d,
        param_v=v_3d,
        outer_y=oy_3d,
        outer_z=oz_3d,
        tets=tets,
        edges=np.empty((0, 2), dtype=np.int64),
        surface_tris=np.empty((0, 3), dtype=np.int64),
        fixed_node_mask=fixed_mask,
        load_node_mask=load_mask,
        surface_node_mask=np.zeros(zone_3d.shape[0], dtype=bool),
    )

    from morphcheck.config import BracketParams
    from morphcheck.geometry.morpher import check_tet_volumes, morph_bracket

    nominal_coords = morph_bracket(temp_mesh, BracketParams())
    vols = check_tet_volumes(nominal_coords, tets)
    neg = vols < 0.0
    if np.any(neg):
        tets[neg] = tets[neg][:, [0, 1, 3, 2]]

    edges = _extract_edges(tets)
    surface_tris = _extract_surface_tris(tets, nominal_coords)
    surface_node_mask = np.zeros(zone_3d.shape[0], dtype=bool)
    surface_node_mask[surface_tris.ravel()] = True

    return BaseMesh(
        density=density,
        zone=zone_3d,
        eta=eta_3d,
        param_u=u_3d,
        param_v=v_3d,
        outer_y=oy_3d,
        outer_z=oz_3d,
        tets=tets,
        edges=edges,
        surface_tris=surface_tris,
        fixed_node_mask=fixed_mask,
        load_node_mask=load_mask,
        surface_node_mask=surface_node_mask,
    )


def export_gmsh_msh(base_mesh: BaseMesh, coords: np.ndarray, out_path: str | Path) -> Path:
    """Export a morphed tetrahedral mesh to Gmsh v2.2 ASCII `.msh` format (or via gmsh API)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_nodes = coords.shape[0]
    n_tets = base_mesh.tets.shape[0]
    lines = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$Nodes", str(n_nodes)]
    for i, (x, y, z) in enumerate(coords, start=1):
        lines.append(f"{i} {x:.6f} {y:.6f} {z:.6f}")
    lines.extend(["$EndNodes", "$Elements", str(n_tets)])
    for e_i, (n0, n1, n2, n3) in enumerate(base_mesh.tets, start=1):
        lines.append(f"{e_i} 4 2 1 1 {n0 + 1} {n1 + 1} {n2 + 1} {n3 + 1}")
    lines.append("$EndElements")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
