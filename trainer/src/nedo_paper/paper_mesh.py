"""Procedural crease-aligned A4 / origami paper mesh & hinged-fold trajectory generator.

Generates zero-dataset, on-the-fly triangulated paper meshes in physical SI units (meters,
kg/m^2, N/m) with exact interior edge chains aligned to arbitrary straight creases, per-hinge
stiffness ratios (stiff panels vs soft sharp creases), non-zero plastic rest angles
(`theta_rest`), and Rodrigues hinged-fold actuation trajectories compatible with both
`nedo-web-sim@0.5.0` and Paper Studio's folding conventions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence

import numpy as np

from nedo_paper.topology import ClothTopology, build_cloth_topology, compute_dihedral_angles

# ISO 216 A4 dimensions (meters) and standard 20 cm origami square
A4_WIDTH_M = 0.210
A4_HEIGHT_M = 0.297
ORIGAMI_SQUARE_M = 0.200

PaperPreset = Literal[
    "half_fold",
    "letter_trifold",
    "accordion_z",
    "diagonal_origami",
    "airplane_nose",
    "waterbomb",
]


@dataclass(frozen=True)
class PaperMaterial:
    """Physical SI parameters for stiff, plastically creasing cellulose paper (70-120 gsm)."""

    gsm: float = 80.0                # g/m^2 (70..120 typical)
    tri_ke: float = 500.0            # N/m membrane shear/stretch stiffness
    tri_ka: float = 1000.0           # N/m membrane area stiffness
    panel_edge_ke: float = 0.05      # N*m/rad panel dihedral bending stiffness
    crease_edge_ke: float = 5e-4     # N*m/rad sharp crease bending stiffness
    friction: float = 0.45           # Coulomb friction coefficient

    @property
    def density(self) -> float:
        """Areal mass density in kg/m^2."""
        return self.gsm * 1e-3


@dataclass(frozen=True)
class CreaseLine:
    """Straight crease segment in flat XZ rest coordinates (meters)."""

    a: tuple[float, float]           # (x0, z0)
    b: tuple[float, float]           # (x1, z1)
    target_angle: float = math.pi * 0.85  # target fold angle magnitude (rad, 0..pi)
    fold_type: Literal["valley", "mountain"] = "valley"
    crease_edge_ke: float | None = None   # optional per-crease override
    moving_side: Literal["left", "right"] = "left"  # which side of (a->b) lifts

    @property
    def signed_target_angle(self) -> float:
        mag = abs(self.target_angle)
        return mag if self.fold_type == "valley" else -mag


@dataclass(frozen=True)
class CreasedPaperMesh:
    """Crease-aligned cloth topology with per-hinge stiffness, rest angles, and vertex mass."""

    topology: ClothTopology
    material: PaperMaterial
    width: float
    height: float
    creases: tuple[CreaseLine, ...]
    vertex_mass: np.ndarray          # (V,) float32
    hinge_crease_id: np.ndarray      # (H,) int32 (-1 = stiff panel, >=0 = crease index)
    hinge_edge_ke: np.ndarray        # (H,) float32
    hinge_weight: np.ndarray         # (H,) float32 = hinge_edge_ke * hinge_rest_length
    hinge_rest_angle: np.ndarray     # (H,) float32 (signed theta_rest in [-pi, pi])

    @property
    def is_crease_hinge(self) -> np.ndarray:
        return self.hinge_crease_id >= 0


@dataclass(frozen=True)
class HingedFoldFrame:
    """Single timestep control targets for a hinged-fold training episode."""

    step: int
    time: float
    fold_angle: float
    hinge_rest_angle: np.ndarray     # (H,) float32 (plastic rest angle at this step)
    pin_targets: np.ndarray          # (P, 3) float32
    spring_targets: np.ndarray       # (S, 3) float32
    kinematic_pose: np.ndarray       # (V, 3) float32 (ideal rigid-panel fold pose)


@dataclass(frozen=True)
class HingedFoldTrajectory:
    """Complete procedural hinged-fold episode (controls, pins, springs, and plastic rest angles)."""

    mesh: CreasedPaperMesh
    dt: float
    crease_index: int
    pinned: np.ndarray               # (V,) bool
    pin_indices: np.ndarray          # (P,) int32
    spring_indices: np.ndarray       # (S,) int32
    spring_stiffness: float
    frames: tuple[HingedFoldFrame, ...]


def _split_convex_polygon_by_line(
    poly: list[tuple[float, float]],
    p0: tuple[float, float],
    p1: tuple[float, float],
    eps: float = 1e-7,
) -> list[list[tuple[float, float]]]:
    """Split a 2D convex polygon in XZ by the infinite line through (p0, p1)."""
    dx = p1[0] - p0[0]
    dz = p1[1] - p0[1]
    length = math.hypot(dx, dz)
    if length <= 1e-12:
        return [poly]
    nx = -dz / length
    nz = dx / length

    dists = [(v[0] - p0[0]) * nx + (v[1] - p0[1]) * nz for v in poly]
    has_pos = any(d > eps for d in dists)
    has_neg = any(d < -eps for d in dists)
    if not (has_pos and has_neg):
        return [poly]

    def _clip(sign: float) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        n = len(poly)
        for i in range(n):
            a = poly[i]
            b = poly[(i + 1) % n]
            da = dists[i] * sign
            db = dists[(i + 1) % n] * sign
            in_a = da >= -eps
            in_b = db >= -eps
            if in_a:
                out.append(a)
            if (da > eps and db < -eps) or (da < -eps and db > eps):
                t = da / (da - db)
                ix = a[0] + t * (b[0] - a[0])
                iz = a[1] + t * (b[1] - a[1])
                out.append((ix, iz))
        # Remove consecutive duplicate vertices
        cleaned: list[tuple[float, float]] = []
        for pt in out:
            if not cleaned or math.hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1]) > eps:
                cleaned.append(pt)
        if len(cleaned) >= 2 and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) <= eps:
            cleaned.pop()
        return cleaned

    left = _clip(1.0)
    right = _clip(-1.0)
    result: list[list[tuple[float, float]]] = []
    if len(left) >= 3:
        result.append(left)
    if len(right) >= 3:
        result.append(right)
    return result if result else [poly]


def _poly_signed_area_xz(poly: Sequence[tuple[float, float]]) -> float:
    """Signed 2D area in (x, z); negative means CCW when viewed from +Y (normal +Y)."""
    area = 0.0
    n = len(poly)
    for i in range(n):
        x0, z0 = poly[i]
        x1, z1 = poly[(i + 1) % n]
        area += x0 * z1 - x1 * z0
    return 0.5 * area


def _point_segment_distance_xz(
    px: float,
    pz: float,
    a: tuple[float, float],
    b: tuple[float, float],
) -> tuple[float, float]:
    """Return (perpendicular distance to segment [a, b], parameter t in [0, 1])."""
    vx = b[0] - a[0]
    vz = b[1] - a[1]
    l2 = vx * vx + vz * vz
    if l2 <= 1e-18:
        return math.hypot(px - a[0], pz - a[1]), 0.0
    t = max(0.0, min(1.0, ((px - a[0]) * vx + (pz - a[1]) * vz) / l2))
    cx = a[0] + t * vx
    cz = a[1] + t * vz
    return math.hypot(px - cx, pz - cz), t


def rodrigues_rotate(
    points: np.ndarray,
    origin: np.ndarray,
    axis_unit: np.ndarray,
    angle: float,
) -> np.ndarray:
    """Rotate 3D points around line (origin, axis_unit) by `angle` radians (Rodrigues formula)."""
    v = points - origin
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    k = axis_unit
    cross_kv = np.cross(k, v)
    dot_kv = np.sum(v * k, axis=-1, keepdims=True)
    rotated = v * cos_a + cross_kv * sin_a + k * dot_kv * (1.0 - cos_a)
    return origin + rotated


def _side_of_crease_xz(
    points_xz: np.ndarray,
    crease: CreaseLine,
) -> np.ndarray:
    """Signed perpendicular offset from directed crease line a->b in XZ (+ = left of a->b viewed from +Y)."""
    ax, az = crease.a
    bx, bz = crease.b
    dx, dz = bx - ax, bz - az
    length = math.hypot(dx, dz)
    # Viewing XZ from +Y: +X is right, -Z is up (or +Z down). Let left normal be (dz, -dx)/L.
    # Specifically cross((dx, 0, dz), (px-ax, 0, pz-az)).y = dz*(px-ax) - dx*(pz-az)
    return (dz * (points_xz[:, 0] - ax) - dx * (points_xz[:, 1] - az)) / max(length, 1e-12)


def preset_sheet_spec(preset: PaperPreset) -> tuple[float, float, tuple[CreaseLine, ...]]:
    """Return `(width_m, height_m, creases)` for canonical A4 and origami presets."""
    w_a4, h_a4 = A4_WIDTH_M, A4_HEIGHT_M
    s_sq = ORIGAMI_SQUARE_M
    hw, hh = 0.5 * w_a4, 0.5 * h_a4
    hs = 0.5 * s_sq

    if preset == "half_fold":
        return (
            w_a4,
            h_a4,
            (CreaseLine(a=(-hw, 0.0), b=(hw, 0.0), target_angle=math.pi * 0.9, fold_type="valley"),),
        )
    if preset == "letter_trifold":
        z_t = h_a4 / 6.0
        return (
            w_a4,
            h_a4,
            (
                CreaseLine(a=(-hw, -z_t), b=(hw, -z_t), target_angle=math.pi * 0.92, fold_type="valley"),
                CreaseLine(a=(-hw, z_t), b=(hw, z_t), target_angle=math.pi * 0.92, fold_type="valley", moving_side="right"),
            ),
        )
    if preset == "accordion_z":
        z_t = h_a4 / 6.0
        return (
            w_a4,
            h_a4,
            (
                CreaseLine(a=(-hw, -z_t), b=(hw, -z_t), target_angle=math.pi * 0.85, fold_type="valley"),
                CreaseLine(a=(-hw, z_t), b=(hw, z_t), target_angle=math.pi * 0.85, fold_type="mountain", moving_side="right"),
            ),
        )
    if preset == "diagonal_origami":
        return (
            s_sq,
            s_sq,
            (CreaseLine(a=(-hs, -hs), b=(hs, hs), target_angle=math.pi * 0.92, fold_type="valley"),),
        )
    if preset == "airplane_nose":
        # Centerline + two symmetric 45-degree nose creases from top center (0, -hh)
        return (
            w_a4,
            h_a4,
            (
                CreaseLine(a=(0.0, -hh), b=(0.0, hh), target_angle=math.pi * 0.5, fold_type="mountain"),
                CreaseLine(a=(0.0, -hh), b=(-hw, -hh + hw), target_angle=math.pi * 0.9, fold_type="valley"),
                CreaseLine(a=(0.0, -hh), b=(hw, -hh + hw), target_angle=math.pi * 0.9, fold_type="valley", moving_side="right"),
            ),
        )
    if preset == "waterbomb":
        return (
            s_sq,
            s_sq,
            (
                CreaseLine(a=(-hs, -hs), b=(hs, hs), target_angle=math.pi * 0.75, fold_type="valley"),
                CreaseLine(a=(-hs, hs), b=(hs, -hs), target_angle=math.pi * 0.75, fold_type="valley"),
                CreaseLine(a=(-hs, 0.0), b=(hs, 0.0), target_angle=math.pi * 0.75, fold_type="mountain"),
            ),
        )
    raise ValueError(f"Unknown paper preset: {preset!r}")


def build_crease_aligned_sheet(
    *,
    width: float = A4_WIDTH_M,
    height: float = A4_HEIGHT_M,
    nx: int = 10,
    nz: int = 14,
    creases: Sequence[CreaseLine] = (),
    material: PaperMaterial | None = None,
    apply_rest_angles: bool = False,
) -> CreasedPaperMesh:
    """Build a triangulated flat sheet in XZ (y=0, +Y normal) with exact edge alignment along every crease."""
    if nx < 2 or nz < 2:
        raise ValueError("Grid resolution must satisfy nx >= 2 and nz >= 2")
    mat = material or PaperMaterial()
    creases_tuple = tuple(creases)
    hw, hh = 0.5 * width, 0.5 * height
    snap_eps = 1e-5 * min(width, height)

    # 1. Start with base grid coordinates and inject axis-aligned crease coordinates directly
    xs = list(np.linspace(-hw, hw, nx + 1))
    zs = list(np.linspace(-hh, hh, nz + 1))
    oblique_creases: list[CreaseLine] = []

    for c in creases_tuple:
        dx = abs(c.b[0] - c.a[0])
        dz = abs(c.b[1] - c.a[1])
        if dx <= snap_eps and dz > snap_eps:
            xc = 0.5 * (c.a[0] + c.b[0])
            if -hw + snap_eps < xc < hw - snap_eps:
                xs.append(xc)
        elif dz <= snap_eps and dx > snap_eps:
            zc = 0.5 * (c.a[1] + c.b[1])
            if -hh + snap_eps < zc < hh - snap_eps:
                zs.append(zc)
        elif dx > snap_eps or dz > snap_eps:
            oblique_creases.append(c)

    def _dedup_sorted(vals: list[float], min_gap: float) -> list[float]:
        s = sorted(vals)
        out = [s[0]]
        for v in s[1:]:
            if v - out[-1] >= min_gap:
                out.append(v)
        if abs(out[-1] - s[-1]) > 1e-12:
            out[-1] = s[-1]
        return out

    xs = _dedup_sorted(xs, 1e-3 * width / nx)
    zs = _dedup_sorted(zs, 1e-3 * height / nz)

    # 2. Construct initial grid quads in XZ
    polys: list[list[tuple[float, float]]] = []
    for iz in range(len(zs) - 1):
        z0, z1 = zs[iz], zs[iz + 1]
        for ix in range(len(xs) - 1):
            x0, x1 = xs[ix], xs[ix + 1]
            # Order so cross(e1, e2) points +Y: (x0,z0) -> (x0,z1) -> (x1,z1) -> (x1,z0)
            polys.append([(x0, z0), (x0, z1), (x1, z1), (x1, z0)])

    # 3. Split any polygon crossed by an oblique crease line
    for c in oblique_creases:
        next_polys: list[list[tuple[float, float]]] = []
        for poly in polys:
            # Check if polygon bounding box can intersect crease segment
            pxs = [p[0] for p in poly]
            pzs = [p[1] for p in poly]
            seg_min_x = min(c.a[0], c.b[0]) - snap_eps
            seg_max_x = max(c.a[0], c.b[0]) + snap_eps
            seg_min_z = min(c.a[1], c.b[1]) - snap_eps
            seg_max_z = max(c.a[1], c.b[1]) + snap_eps
            if (
                max(pxs) < seg_min_x
                or min(pxs) > seg_max_x
                or max(pzs) < seg_min_z
                or min(pzs) > seg_max_z
            ):
                next_polys.append(poly)
                continue
            pieces = _split_convex_polygon_by_line(poly, c.a, c.b, eps=snap_eps)
            next_polys.extend(pieces)
        polys = next_polys

    # 4. Deduplicate vertices and triangulate convex polygons with +Y winding
    verts_xz: list[tuple[float, float]] = []
    vert_buckets: dict[tuple[int, int], list[int]] = {}
    cell_scale = 1.0 / max(snap_eps * 4.0, 1e-9)

    def _get_or_add_vertex(x: float, z: float) -> int:
        gx = int(round(x * cell_scale))
        gz = int(round(z * cell_scale))
        for bx in (gx - 1, gx, gx + 1):
            for bz in (gz - 1, gz, gz + 1):
                for idx in vert_buckets.get((bx, bz), ()):
                    vx, vz = verts_xz[idx]
                    if math.hypot(x - vx, z - vz) <= snap_eps * 2.0:
                        return idx
        idx = len(verts_xz)
        verts_xz.append((x, z))
        vert_buckets.setdefault((gx, gz), []).append(idx)
        return idx

    triangles: list[tuple[int, int, int]] = []
    min_tri_area = 1e-9 * width * height

    def _emit_tri(i0: int, i1: int, i2: int) -> None:
        if i0 == i1 or i1 == i2 or i2 == i0:
            return
        x0, z0 = verts_xz[i0]
        x1, z1 = verts_xz[i1]
        x2, z2 = verts_xz[i2]
        # cross((x1-x0, 0, z1-z0), (x2-x0, 0, z2-z0)).y = (z1-z0)*(x2-x0) - (x1-x0)*(z2-z0)
        cross_y = (z1 - z0) * (x2 - x0) - (x1 - x0) * (z2 - z0)
        if abs(cross_y) * 0.5 <= min_tri_area:
            return
        if cross_y < 0.0:
            triangles.append((i0, i2, i1))
        else:
            triangles.append((i0, i1, i2))

    for poly in polys:
        ids_raw = [_get_or_add_vertex(x, z) for x, z in poly]
        # Remove consecutive duplicates
        ids: list[int] = []
        for vid in ids_raw:
            if not ids or ids[-1] != vid:
                ids.append(vid)
        if len(ids) >= 2 and ids[0] == ids[-1]:
            ids.pop()
        if len(ids) < 3:
            continue
        # Ensure consistent CCW order in XZ before triangulation
        coords = [verts_xz[i] for i in ids]
        if _poly_signed_area_xz(coords) > 0.0:
            ids.reverse()
            coords.reverse()

        if len(ids) == 3:
            _emit_tri(ids[0], ids[1], ids[2])
        elif len(ids) == 4:
            # Split along shorter diagonal for best triangle aspect ratio
            d02 = math.hypot(coords[2][0] - coords[0][0], coords[2][1] - coords[0][1])
            d13 = math.hypot(coords[3][0] - coords[1][0], coords[3][1] - coords[1][1])
            if d02 <= d13:
                _emit_tri(ids[0], ids[1], ids[2])
                _emit_tri(ids[0], ids[2], ids[3])
            else:
                _emit_tri(ids[0], ids[1], ids[3])
                _emit_tri(ids[1], ids[2], ids[3])
        else:
            # Fan from vertex 0 (convex polygon -> all positive area)
            for k in range(1, len(ids) - 1):
                _emit_tri(ids[0], ids[k], ids[k + 1])

    rest = np.zeros((len(verts_xz), 3), dtype=np.float32)
    for i, (vx, vz) in enumerate(verts_xz):
        rest[i, 0] = vx
        rest[i, 1] = 0.0
        rest[i, 2] = vz
    faces = np.asarray(triangles, dtype=np.int32)

    topo = build_cloth_topology(
        rest,
        faces,
        preserve_rest_curvature=False,
        consistent_hinge_orientation=True,
    )

    # 5. Tag interior hinges that lie collinearly on each crease segment
    num_h = len(topo.hinges)
    hinge_crease_id = np.full((num_h,), -1, dtype=np.int32)
    hinge_edge_ke = np.full((num_h,), mat.panel_edge_ke, dtype=np.float32)
    hinge_rest_angle = np.zeros((num_h,), dtype=np.float32)

    collinear_tol = max(snap_eps * 4.0, 1e-5 * min(width, height))
    for h_idx in range(num_h):
        s0 = int(topo.hinges[h_idx, 2])
        s1 = int(topo.hinges[h_idx, 3])
        p0x, p0z = float(rest[s0, 0]), float(rest[s0, 2])
        p1x, p1z = float(rest[s1, 0]), float(rest[s1, 2])
        for c_idx, crease in enumerate(creases_tuple):
            d0, _ = _point_segment_distance_xz(p0x, p0z, crease.a, crease.b)
            d1, _ = _point_segment_distance_xz(p1x, p1z, crease.a, crease.b)
            if d0 <= collinear_tol and d1 <= collinear_tol:
                hinge_crease_id[h_idx] = c_idx
                hinge_edge_ke[h_idx] = (
                    crease.crease_edge_ke if crease.crease_edge_ke is not None else mat.crease_edge_ke
                )
                if apply_rest_angles:
                    # Determine consistent valley/mountain sign via small probe fold along this crease
                    hinge_rest_angle[h_idx] = _calibrated_crease_angle(
                        rest, topo.hinges[h_idx : h_idx + 1], crease, crease.signed_target_angle
                    )[0]
                break

    vertex_mass = (topo.vertex_area * mat.density).astype(np.float32)
    hinge_weight = (hinge_edge_ke * topo.hinge_rest_length).astype(np.float32)

    return CreasedPaperMesh(
        topology=topo,
        material=mat,
        width=width,
        height=height,
        creases=creases_tuple,
        vertex_mass=vertex_mass,
        hinge_crease_id=hinge_crease_id,
        hinge_edge_ke=hinge_edge_ke,
        hinge_weight=hinge_weight,
        hinge_rest_angle=hinge_rest_angle,
    )


def _crease_rodrigues_axis(crease: CreaseLine) -> tuple[np.ndarray, np.ndarray]:
    """Return `(origin_3d, unit_axis_3d)` in XZ plane for a crease."""
    origin = np.array([crease.a[0], 0.0, crease.a[1]], dtype=np.float64)
    vec = np.array([crease.b[0] - crease.a[0], 0.0, crease.b[1] - crease.a[1]], dtype=np.float64)
    axis = vec / max(float(np.linalg.norm(vec)), 1e-12)
    return origin, axis


def _fold_pose_single_crease(
    rest: np.ndarray,
    crease: CreaseLine,
    angle_rad: float,
) -> np.ndarray:
    """Rigidly fold the moving side of `rest` around `crease` by `angle_rad` (+ = valley/+Y lift)."""
    pos = np.asarray(rest, dtype=np.float64).copy()
    side_vals = _side_of_crease_xz(pos[:, [0, 2]], crease)
    moving_mask = side_vals > 1e-7 if crease.moving_side == "left" else side_vals < -1e-7
    if not np.any(moving_mask):
        return pos.astype(np.float32)

    origin, axis = _crease_rodrigues_axis(crease)
    # Choose rotation sign so positive `angle_rad` lifts moving side into +Y (valley fold)
    probe = rodrigues_rotate(pos[moving_mask], origin, axis, 0.1)
    sign = 1.0 if float(np.mean(probe[:, 1])) >= 0.0 else -1.0
    pos[moving_mask] = rodrigues_rotate(pos[moving_mask], origin, axis, sign * angle_rad)
    return pos.astype(np.float32)


def _calibrated_crease_angle(
    rest: np.ndarray,
    hinges: np.ndarray,
    crease: CreaseLine,
    signed_angle: float,
) -> np.ndarray:
    """Map semantic fold angle (+ = valley/+Y, - = mountain/-Y) to exact `evalHingeBending` sign."""
    if len(hinges) == 0 or signed_angle == 0.0:
        return np.zeros((len(hinges),), dtype=np.float32)
    probe_pos = _fold_pose_single_crease(rest, crease, 0.25)
    probe_dihedrals = compute_dihedral_angles(probe_pos, hinges)
    signs = np.where(probe_dihedrals >= 0.0, 1.0, -1.0)
    return (signs * signed_angle).astype(np.float32)


def build_preset_paper_mesh(
    preset: PaperPreset,
    *,
    nx: int = 10,
    nz: int = 14,
    material: PaperMaterial | None = None,
    apply_rest_angles: bool = False,
) -> CreasedPaperMesh:
    """Construct one of the canonical A4 or origami creased sheet presets."""
    width, height, creases = preset_sheet_spec(preset)
    return build_crease_aligned_sheet(
        width=width,
        height=height,
        nx=nx,
        nz=nz,
        creases=creases,
        material=material,
        apply_rest_angles=apply_rest_angles,
    )


def generate_hinged_fold_trajectory(
    mesh: CreasedPaperMesh,
    *,
    crease_index: int = 0,
    num_steps: int = 60,
    dt: float = 1.0 / 300.0,
    target_angle: float | None = None,
    plasticity: float = 0.85,
    yield_angle: float = math.pi / 12.0,
    spring_stiffness: float = 120.0,
    max_spring_vertices: int = 6,
) -> HingedFoldTrajectory:
    """Generate a smooth hinged-fold trajectory with base-panel pins, flap springs, and plastic `theta_rest`.

    - Stationary side vertices (farthest strip on the non-moving side) are pinned.
    - Moving side edge vertices (farthest strip from crease on moving side) are actuated
      along Rodrigues circular arcs via soft/medium point springs.
    - Crease hinges develop non-zero plastic `theta_rest` once `|angle| > yield_angle`,
      matching elasto-plastic cellulose creasing.
    """
    if not (0 <= crease_index < len(mesh.creases)):
        raise ValueError(f"crease_index={crease_index} out of range for {len(mesh.creases)} creases")
    if num_steps < 2:
        raise ValueError("num_steps must be >= 2")

    crease = mesh.creases[crease_index]
    rest = mesh.topology.rest
    num_v = len(rest)
    side_vals = _side_of_crease_xz(rest[:, [0, 2]], crease)

    if crease.moving_side == "left":
        moving_dist = side_vals
        base_dist = -side_vals
    else:
        moving_dist = -side_vals
        base_dist = side_vals

    # Pin vertices firmly on the stationary half (farther than 35% of max base extent from crease)
    max_base = float(np.max(base_dist))
    pinned = base_dist >= 0.35 * max_base
    if not np.any(pinned):
        pinned[int(np.argmax(base_dist))] = True
    pin_indices = np.flatnonzero(pinned).astype(np.int32)

    # Pick moving-flap edge vertices (farthest from crease) as spring grab handles
    max_moving = float(np.max(moving_dist))
    candidates = np.flatnonzero(moving_dist >= 0.80 * max_moving)
    if len(candidates) == 0:
        candidates = np.array([int(np.argmax(moving_dist))], dtype=np.int32)
    if len(candidates) > max_spring_vertices:
        pick = np.linspace(0, len(candidates) - 1, max_spring_vertices).round().astype(np.int32)
        candidates = candidates[pick]
    spring_indices = candidates.astype(np.int32)

    final_angle = crease.signed_target_angle if target_angle is None else float(target_angle)
    crease_hinge_mask = mesh.hinge_crease_id == crease_index
    crease_hinge_indices = np.flatnonzero(crease_hinge_mask)
    unit_crease_signs = _calibrated_crease_angle(
        rest, mesh.topology.hinges[crease_hinge_indices], crease, 1.0
    )

    frames: list[HingedFoldFrame] = []
    max_abs_seen = 0.0
    for step in range(num_steps):
        u = step / float(num_steps - 1)
        # Smooth cosine ramp from 0 -> 1 over first 75% of episode, hold last 25% for settling
        ramp = 1.0 if u >= 0.75 else 0.5 * (1.0 - math.cos(math.pi * (u / 0.75)))
        phi = final_angle * ramp
        max_abs_seen = max(max_abs_seen, abs(phi))

        # Plastic rest angle develops monotonically beyond yield_angle
        plastic_mag = plasticity * max(0.0, max_abs_seen - yield_angle)
        plastic_signed = math.copysign(plastic_mag, final_angle) if plastic_mag > 0.0 else 0.0

        rest_angles = mesh.hinge_rest_angle.copy()
        if len(crease_hinge_indices) > 0:
            rest_angles[crease_hinge_indices] = unit_crease_signs * plastic_signed

        kinematic_pose = _fold_pose_single_crease(rest, crease, phi)
        frames.append(
            HingedFoldFrame(
                step=step,
                time=step * dt,
                fold_angle=phi,
                hinge_rest_angle=rest_angles,
                pin_targets=rest[pin_indices].copy(),
                spring_targets=kinematic_pose[spring_indices].copy(),
                kinematic_pose=kinematic_pose,
            )
        )

    return HingedFoldTrajectory(
        mesh=mesh,
        dt=dt,
        crease_index=crease_index,
        pinned=pinned,
        pin_indices=pin_indices,
        spring_indices=spring_indices,
        spring_stiffness=spring_stiffness,
        frames=tuple(frames),
    )
