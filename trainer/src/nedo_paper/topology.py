"""Cloth mesh topology, rest-state operators, and CSR GNN graph builder.

Matches `scottstts/NeDO-Web-Sim` (`src/core/mesh/topology.ts`) and `zhojyu/nedo` (`nedo/model.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CSRGraph:
    """CSR adjacency graph with undirected edges + self-loops (matches `MeshGraph.build`)."""

    num_vertices: int
    row_ptr: np.ndarray      # (V + 1,) int32
    col_indices: np.ndarray  # (E_dir,) int32 — source neighbor index
    dst_indices: np.ndarray  # (E_dir,) int32 — destination vertex index (parallel to col_indices)
    inv_degree: np.ndarray   # (V, 1) float32 — 1 / max(deg, 1)


@dataclass(frozen=True)
class ClothTopology:
    """Precomputed rest-state cloth geometry and hinge topology."""

    rest: np.ndarray               # (V, 3) float32
    faces: np.ndarray              # (F, 3) int32
    edges: np.ndarray              # (E, 2) int32, canonical u < v sorted
    rest_edge_length: np.ndarray   # (E,) float32
    hinges: np.ndarray             # (H, 4) int32: (opp0, opp1, shared0, shared1)
    hinge_rest_length: np.ndarray  # (H,) float32
    hinge_rest_angle: np.ndarray   # (H,) float32
    dm_inv: np.ndarray             # (F, 2, 2) float32
    face_area: np.ndarray          # (F,) float32
    vertex_area: np.ndarray        # (V,) float32
    graph: CSRGraph


def build_csr_graph(undirected_edges: np.ndarray, num_vertices: int) -> CSRGraph:
    """Build deterministic CSR graph with undirected edges + self-loops."""
    edges = np.asarray(undirected_edges, dtype=np.int32).reshape(-1, 2)
    neighbors_per_v: list[list[int]] = [[i] for i in range(num_vertices)]
    for u, v in edges:
        ui, vi = int(u), int(v)
        neighbors_per_v[ui].append(vi)
        neighbors_per_v[vi].append(ui)

    row_ptr = np.zeros(num_vertices + 1, dtype=np.int32)
    cols_list: list[int] = []
    dsts_list: list[int] = []
    for i, nbrs in enumerate(neighbors_per_v):
        nbrs.sort()
        row_ptr[i + 1] = row_ptr[i] + len(nbrs)
        cols_list.extend(nbrs)
        dsts_list.extend([i] * len(nbrs))

    degrees = np.maximum(np.diff(row_ptr), 1).astype(np.float32)
    return CSRGraph(
        num_vertices=num_vertices,
        row_ptr=row_ptr,
        col_indices=np.asarray(cols_list, dtype=np.int32),
        dst_indices=np.asarray(dsts_list, dtype=np.int32),
        inv_degree=(1.0 / degrees)[:, None],
    )


def compute_dihedral_angles(positions: np.ndarray, hinges: np.ndarray) -> np.ndarray:
    """Compute signed dihedral angles for hinges (i0, i1, i2, i3) matching `energyRef.ts`."""
    pos = np.asarray(positions, dtype=np.float64)
    h = np.asarray(hinges, dtype=np.int32).reshape(-1, 4)
    if len(h) == 0:
        return np.zeros((0,), dtype=np.float32)

    x0, x1, x2, x3 = pos[h[:, 0]], pos[h[:, 1]], pos[h[:, 2]], pos[h[:, 3]]
    a = x2 - x0
    b = x3 - x0
    c = x3 - x1
    d = x2 - x1
    f1 = np.cross(a, b)
    f2 = np.cross(c, d)
    e = x3 - x2

    al = np.linalg.norm(f1, axis=-1)
    bl = np.linalg.norm(f2, axis=-1)
    el = np.linalg.norm(e, axis=-1)
    valid = (al >= 1e-6) & (bl >= 1e-6) & (el >= 1e-6)

    n1 = np.where(valid[:, None], f1 / np.maximum(al[:, None], 1e-12), 0.0)
    n2 = np.where(valid[:, None], f2 / np.maximum(bl[:, None], 1e-12), 0.0)
    t = np.where(valid[:, None], e / np.maximum(el[:, None], 1e-12), 0.0)

    cos_a = np.sum(n1 * n2, axis=-1)
    sin_a = np.sum(t * np.cross(n1, n2), axis=-1)
    angles = np.where(valid, np.arctan2(sin_a, cos_a), 0.0)
    return angles.astype(np.float32)


def build_cloth_topology(
    rest: np.ndarray,
    faces: np.ndarray,
    *,
    preserve_rest_curvature: bool = False,
    consistent_hinge_orientation: bool = True,
) -> ClothTopology:
    """Build rest-state cloth operators and CSR graph from rest vertices and triangles.

    When `consistent_hinge_orientation=True`, interior hinges `(opp0, opp1, s0, s1)` are
    ordered so that `(opp0, s0, s1)` matches face `f0`'s winding (`cross(x_s0 - x_opp0, x_s1 - x_opp0)`
    points along `f0`'s normal). On a consistently wound flat sheet, this guarantees that
    all hinges along any crease chain share the exact same mountain/valley angle sign.
    """
    rest_f64 = np.asarray(rest, dtype=np.float64)
    faces_i32 = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    if rest_f64.ndim != 2 or rest_f64.shape[1] != 3:
        raise ValueError(f"Expected rest positions of shape (V, 3), got {rest_f64.shape}")
    if faces_i32.shape[0] == 0:
        raise ValueError("Cloth mesh must contain at least one triangle")

    num_vertices = rest_f64.shape[0]
    num_faces = faces_i32.shape[0]

    e1 = rest_f64[faces_i32[:, 1]] - rest_f64[faces_i32[:, 0]]
    e2 = rest_f64[faces_i32[:, 2]] - rest_f64[faces_i32[:, 0]]
    cross = np.cross(e1, e2)
    cross_len = np.linalg.norm(cross, axis=-1)
    face_area = 0.5 * cross_len
    if np.any(face_area <= 1e-12):
        raise ValueError("Rest triangles must have strictly positive area")

    vertex_area = np.zeros(num_vertices, dtype=np.float64)
    a3 = face_area / 3.0
    np.add.at(vertex_area, faces_i32[:, 0], a3)
    np.add.at(vertex_area, faces_i32[:, 1], a3)
    np.add.at(vertex_area, faces_i32[:, 2], a3)

    # Local 2D orthonormal frame matching zhojyu/nedo/nedo/model.py & topology.ts
    b0 = e1 / np.linalg.norm(e1, axis=-1, keepdims=True)
    n_hat = cross / cross_len[:, None]
    b1_raw = np.cross(n_hat, b0)
    b1 = b1_raw / np.linalg.norm(b1_raw, axis=-1, keepdims=True)

    dm = np.empty((num_faces, 2, 2), dtype=np.float64)
    dm[:, 0, 0] = np.sum(b0 * e1, axis=-1)
    dm[:, 0, 1] = np.sum(b0 * e2, axis=-1)
    dm[:, 1, 0] = np.sum(b1 * e1, axis=-1)
    dm[:, 1, 1] = np.sum(b1 * e2, axis=-1)
    dm_inv = np.linalg.inv(dm)

    # Collect unique edges and adjacent face pairs
    edge_map: dict[tuple[int, int], list[int]] = {}
    for f_idx in range(num_faces):
        i0, i1, i2 = int(faces_i32[f_idx, 0]), int(faces_i32[f_idx, 1]), int(faces_i32[f_idx, 2])
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            key = (a, b) if a < b else (b, a)
            adj = edge_map.get(key)
            if adj is None:
                edge_map[key] = [f_idx]
            else:
                adj.append(f_idx)

    sorted_edges = sorted(edge_map.keys())
    edges = np.asarray(sorted_edges, dtype=np.int32)
    rest_edge_length = np.linalg.norm(
        rest_f64[edges[:, 1]] - rest_f64[edges[:, 0]], axis=-1
    ).astype(np.float32)

    hinge_rows: list[tuple[int, int, int, int]] = []
    hinge_lengths: list[float] = []
    for e_idx, (u, v) in enumerate(sorted_edges):
        adj = edge_map[(u, v)]
        if len(adj) == 2:
            f0, f1 = adj[0], adj[1]
            t0 = faces_i32[f0]
            t1 = faces_i32[f1]
            opp0 = int(next(x for x in t0 if x != u and x != v))
            opp1 = int(next(x for x in t1 if x != u and x != v))
            s0, s1 = u, v
            if consistent_hinge_orientation:
                # Orient (opp0, opp1, s0, s1) so cross(x[s0]-x[opp0], x[s1]-x[opp0]) aligns with f0 normal
                h_n1 = np.cross(rest_f64[s0] - rest_f64[opp0], rest_f64[s1] - rest_f64[opp0])
                if float(np.dot(h_n1, cross[f0])) < 0.0:
                    opp0, opp1 = opp1, opp0
            hinge_rows.append((opp0, opp1, s0, s1))
            hinge_lengths.append(float(rest_edge_length[e_idx]))
        elif len(adj) > 2:
            raise ValueError(f"Non-manifold edge ({u}, {v}) shared by {len(adj)} triangles")

    hinges = (
        np.asarray(hinge_rows, dtype=np.int32)
        if hinge_rows
        else np.zeros((0, 4), dtype=np.int32)
    )
    hinge_rest_length = np.asarray(hinge_lengths, dtype=np.float32)
    hinge_rest_angle = (
        compute_dihedral_angles(rest_f64, hinges)
        if preserve_rest_curvature
        else np.zeros((len(hinges),), dtype=np.float32)
    )

    graph = build_csr_graph(edges, num_vertices)
    return ClothTopology(
        rest=rest_f64.astype(np.float32),
        faces=faces_i32,
        edges=edges,
        rest_edge_length=rest_edge_length,
        hinges=hinges,
        hinge_rest_length=hinge_rest_length,
        hinge_rest_angle=hinge_rest_angle,
        dm_inv=dm_inv.astype(np.float32),
        face_area=face_area.astype(np.float32),
        vertex_area=vertex_area.astype(np.float32),
        graph=graph,
    )
