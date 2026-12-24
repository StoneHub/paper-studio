"""Unsupervised implicit-Euler incremental potential and analytical gradients in MLX.

Exact Metal-GPU mirror of `scottstts/NeDO-Web-Sim/src/core/cpu/energyRef.ts` and
`zhojyu/nedo/nedo/energy/kernels.py`, extended for ultra-stiff plastically creasing paper:
  1. Inertia + gravity
  2. High-stiffness 2D cloth membrane stretching (`tri_ke`, `tri_ka`) with C^1 linear extension at det < 1e-20
  3. Per-hinge dihedral bending (`hinge_weight`) with non-zero plastic rest angles (`theta_rest` in [-pi, pi])
  4. Analytic plane / folding-mat contact (C^2 cubic barrier) + IPC-style C^1 smoothed Coulomb friction
  5. Flap actuation point springs
  6. Multi-layer cloth self-contact pairs (C^2 cubic barrier on VT / EE separation)
  7. Custom MLX VJP (`incremental_potential_loss`) matching `zhojyu/nedo`'s `_TotalEnergy`
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import mlx.core as mx
import numpy as np

from nedo_paper.paper_mesh import CreasedPaperMesh

_TWO_PI = 2.0 * math.pi


def _cross3(a: mx.array, b: mx.array) -> mx.array:
    """Vectorized 3D cross product along the last axis."""
    return mx.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        axis=-1,
    )


def _dot3(a: mx.array, b: mx.array) -> mx.array:
    return mx.sum(a * b, axis=-1)


@dataclass(frozen=True)
class ContactPlane:
    """Analytic half-space collider: dot(x - point, normal) >= 0."""

    point: mx.array   # (3,) float32
    normal: mx.array  # (3,) float32 unit normal
    radius: float = 0.002
    stiffness: float = 2000.0
    friction: float = 0.45

    @classmethod
    def floor(
        cls,
        y: float = 0.0,
        *,
        radius: float = 0.002,
        stiffness: float = 2000.0,
        friction: float = 0.45,
    ) -> "ContactPlane":
        return cls(
            point=mx.array([0.0, y, 0.0], dtype=mx.float32),
            normal=mx.array([0.0, 1.0, 0.0], dtype=mx.float32),
            radius=radius,
            stiffness=stiffness,
            friction=friction,
        )


@dataclass(frozen=True)
class SelfContactBatch:
    """Pre-resolved cloth self-contact stencils (VT or EE) for multi-layer stacking."""

    ids: mx.array       # (C, 4) int32 vertex indices
    weights: mx.array   # (C, 4) float32 signed separation weights (sum_k w_k * x[ids_k])
    radius: float = 0.0015
    stiffness: float = 2000.0
    friction: float = 0.45


@dataclass(frozen=True)
class EnergyTermsResult:
    """Total incremental potential, per-term breakdown, and exact analytical nodal gradient."""

    total: mx.array                # scalar float32
    gradient: mx.array             # (V, 3) float32
    terms: dict[str, mx.array]     # per-term scalar energies


class PaperIncrementalPotential:
    """Device-resident physical incremental potential for a `CreasedPaperMesh`."""

    def __init__(
        self,
        mesh: CreasedPaperMesh,
        *,
        dt: float = 1.0 / 300.0,
        gravity: float = 9.81,
        friction_eps: float = 0.01,
    ):
        self.mesh = mesh
        self.dt = float(dt)
        self.gravity = float(gravity)
        self.friction_eps = float(friction_eps)

        topo = mesh.topology
        self.num_vertices = len(topo.rest)
        self.vertex_mass = mx.array(mesh.vertex_mass, dtype=mx.float32)  # (V,)

        # Stretching precomputed arrays
        self.f_i = mx.array(topo.faces[:, 0], dtype=mx.int32)
        self.f_j = mx.array(topo.faces[:, 1], dtype=mx.int32)
        self.f_k = mx.array(topo.faces[:, 2], dtype=mx.int32)
        self.dm00 = mx.array(topo.dm_inv[:, 0, 0], dtype=mx.float32)
        self.dm01 = mx.array(topo.dm_inv[:, 0, 1], dtype=mx.float32)
        self.dm10 = mx.array(topo.dm_inv[:, 1, 0], dtype=mx.float32)
        self.dm11 = mx.array(topo.dm_inv[:, 1, 1], dtype=mx.float32)
        self.face_area = mx.array(topo.face_area, dtype=mx.float32)

        self.mu = float(mesh.material.tri_ke)
        self.bulk = float(mesh.material.tri_ka + mesh.material.tri_ke)
        self.slope = float((self.bulk * (1e-10 - 1.0) - self.mu) / 2e-10)

        # Bending precomputed arrays
        self.num_hinges = len(topo.hinges)
        if self.num_hinges > 0:
            self.h0 = mx.array(topo.hinges[:, 0], dtype=mx.int32)
            self.h1 = mx.array(topo.hinges[:, 1], dtype=mx.int32)
            self.h2 = mx.array(topo.hinges[:, 2], dtype=mx.int32)
            self.h3 = mx.array(topo.hinges[:, 3], dtype=mx.int32)
            self.default_hinge_weight = mx.array(mesh.hinge_weight, dtype=mx.float32)
            self.default_hinge_rest_angle = mx.array(mesh.hinge_rest_angle, dtype=mx.float32)
        else:
            empty_i = mx.zeros((0,), dtype=mx.int32)
            empty_f = mx.zeros((0,), dtype=mx.float32)
            self.h0 = self.h1 = self.h2 = self.h3 = empty_i
            self.default_hinge_weight = self.default_hinge_rest_angle = empty_f

    def stretching_energy_and_grad(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """Exact 2D cloth membrane stretching energy + analytical nodal gradient."""
        a = x[self.f_j] - x[self.f_i]  # (F, 3)
        b = x[self.f_k] - x[self.f_i]  # (F, 3)

        f0 = a * self.dm00[:, None] + b * self.dm10[:, None]
        f1 = a * self.dm01[:, None] + b * self.dm11[:, None]

        cr = _cross3(f0, f1)
        det = _dot3(cr, cr)
        ratio = mx.sqrt(mx.maximum(det, 1e-20))
        inv = _dot3(f0, f0) + _dot3(f1, f1)

        density = 0.5 * self.mu * (inv - 2.0 * ratio) + 0.5 * self.bulk * mx.square(ratio - 1.0)
        density = mx.where(det < 1e-20, density + self.slope * (det - 1e-20), density)
        energy = mx.sum(self.face_area * density)

        deriv = mx.where(
            det < 1e-20,
            self.slope,
            (self.bulk * (ratio - 1.0) - self.mu) / (2.0 * ratio),
        )
        c1 = _cross3(f1, cr)
        c0 = _cross3(cr, f0)
        area3 = self.face_area[:, None]
        p0 = area3 * (self.mu * f0 + (2.0 * deriv)[:, None] * c1)
        p1 = area3 * (self.mu * f1 + (2.0 * deriv)[:, None] * c0)

        g1 = p0 * self.dm00[:, None] + p1 * self.dm01[:, None]
        g2 = p0 * self.dm10[:, None] + p1 * self.dm11[:, None]

        grad = mx.zeros_like(x)
        grad = grad.at[self.f_i].add(-g1 - g2)
        grad = grad.at[self.f_j].add(g1)
        grad = grad.at[self.f_k].add(g2)
        return energy, grad

    def bending_energy_and_grad(
        self,
        x: mx.array,
        *,
        hinge_rest_angle: mx.array | None = None,
        hinge_weight: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Exact dihedral bending energy + analytical gradient with non-zero `theta_rest`."""
        if self.num_hinges == 0:
            return mx.array(0.0, dtype=mx.float32), mx.zeros_like(x)

        weight = self.default_hinge_weight if hinge_weight is None else hinge_weight
        rest_angle = self.default_hinge_rest_angle if hinge_rest_angle is None else hinge_rest_angle

        x0, x1, x2, x3 = x[self.h0], x[self.h1], x[self.h2], x[self.h3]
        a = x2 - x0
        b = x3 - x0
        c = x3 - x1
        d = x2 - x1

        f1 = _cross3(a, b)
        f2 = _cross3(c, d)
        e = x3 - x2

        al = mx.sqrt(mx.maximum(_dot3(f1, f1), 1e-24))
        bl = mx.sqrt(mx.maximum(_dot3(f2, f2), 1e-24))
        el = mx.sqrt(mx.maximum(_dot3(e, e), 1e-24))
        valid = (al >= 1e-6) & (bl >= 1e-6) & (el >= 1e-6)

        safe_al = mx.where(valid, al, 1.0)[:, None]
        safe_bl = mx.where(valid, bl, 1.0)[:, None]
        safe_el = mx.where(valid, el, 1.0)[:, None]

        n1 = f1 / safe_al
        n2 = f2 / safe_bl
        t = e / safe_el

        cr = _cross3(n1, n2)
        cos_a = _dot3(n1, n2)
        sin_a = _dot3(t, cr)

        raw_angle = mx.arctan2(sin_a, cos_a) - rest_angle
        # Wrap difference into [-pi, pi] matching energyRef.ts:1374-1376
        angle = raw_angle - _TWO_PI * mx.round(raw_angle / _TWO_PI)
        angle = mx.where(valid, angle, 0.0)

        energy = mx.sum(0.5 * weight * mx.square(angle))

        denom = mx.maximum(cos_a * cos_a + sin_a * sin_a, 1e-12)
        scale = mx.where(valid, (weight * angle) / denom, 0.0)
        dc = (-sin_a * scale)[:, None]
        ds = (cos_a * scale)[:, None]

        raw1 = dc * n2 + ds * _cross3(n2, t)
        g1 = (raw1 - n1 * _dot3(n1, raw1)[:, None]) / safe_al

        raw2 = dc * n1 + ds * _cross3(t, n1)
        g2 = (raw2 - n2 * _dot3(n2, raw2)[:, None]) / safe_bl

        raw_e = ds * cr
        ge = (raw_e - t * _dot3(t, raw_e)[:, None]) / safe_el

        ga = _cross3(b, g1)
        gb = _cross3(g1, a)
        gc = _cross3(d, g2)
        gd = _cross3(g2, c)

        v_mask = valid[:, None].astype(mx.float32)
        gi = (-ga - gb) * v_mask
        gj = (-gc - gd) * v_mask
        gk = (ga + gd - ge) * v_mask
        gl = (gb + gc + ge) * v_mask

        grad = mx.zeros_like(x)
        grad = grad.at[self.h0].add(gi)
        grad = grad.at[self.h1].add(gj)
        grad = grad.at[self.h2].add(gk)
        grad = grad.at[self.h3].add(gl)
        return energy, grad

    def plane_contact_and_friction(
        self,
        x: mx.array,
        prev_x: mx.array,
        plane: ContactPlane,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Analytic half-space C^2 cubic contact barrier + IPC C^1 smoothed Coulomb friction."""
        n = plane.normal[None, :]  # (1, 3)
        gap = _dot3(x - plane.point[None, :], n)  # (V,)
        pen = mx.maximum(plane.radius - gap, 0.0)
        load = plane.stiffness * (pen / plane.radius) * pen
        e_contact = mx.sum((load * pen) / 3.0)
        g_contact = -load[:, None] * n

        # Smoothed Coulomb friction on tangential displacement r_t
        eps = max(self.friction_eps * self.dt, 1e-9)
        rel = x - prev_x
        rn = _dot3(rel, n)[:, None]
        tang = rel - rn * n
        dist = mx.sqrt(mx.maximum(_dot3(tang, tang), 1e-24))
        mu_load = plane.friction * load
        active = (load > 0.0) & (dist > 1e-12)

        ratio = dist / eps
        e_quad = mu_load * dist * ratio * (1.0 - ratio / 3.0)
        d_quad = mu_load * ratio * (2.0 - ratio)
        e_lin = mu_load * (dist - eps / 3.0)
        d_lin = mu_load

        e_fric_v = mx.where(active, mx.where(dist < eps, e_quad, e_lin), 0.0)
        deriv_v = mx.where(active, mx.where(dist < eps, d_quad, d_lin), 0.0)
        inv_d = mx.where(active, deriv_v / mx.maximum(dist, 1e-12), 0.0)
        g_fric = tang * inv_d[:, None]
        # Project numerical noise out of normal direction
        g_fric = g_fric - _dot3(g_fric, n)[:, None] * n

        return e_contact, mx.sum(e_fric_v), g_contact + g_fric

    def self_contact_energy_and_grad(
        self,
        x: mx.array,
        prev_x: mx.array,
        batch: SelfContactBatch,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Cloth self-contact C^2 cubic barrier + C^1 friction on pre-resolved VT/EE stencils."""
        if batch.ids.shape[0] == 0 or batch.stiffness <= 0.0:
            zero = mx.array(0.0, dtype=mx.float32)
            return zero, zero, mx.zeros_like(x)

        # Separation vector s = sum_{c=0..3} w_c * x[ids_c]
        pts = x[batch.ids]       # (C, 4, 3)
        prev_pts = prev_x[batch.ids]
        w = batch.weights[:, :, None]  # (C, 4, 1)
        sep = mx.sum(w * pts, axis=1)  # (C, 3)
        dist = mx.sqrt(mx.maximum(_dot3(sep, sep), 1e-24))
        active = (dist < batch.radius) & (dist > 1e-12)

        pen = mx.maximum(batch.radius - dist, 0.0)
        load = mx.where(active, batch.stiffness * (pen / batch.radius) * pen, 0.0)
        e_contact = mx.sum((load * pen) / 3.0)

        normal = sep / mx.maximum(dist, 1e-12)[:, None]
        force_n = -load[:, None] * normal  # (C, 3)

        # C^1 smoothed tangential friction
        eps = max(self.friction_eps * self.dt, 1e-9)
        rel = mx.sum(w * (pts - prev_pts), axis=1)
        rn = _dot3(rel, normal)[:, None]
        tang = rel - rn * normal
        t_dist = mx.sqrt(mx.maximum(_dot3(tang, tang), 1e-24))
        mu_load = batch.friction * load
        f_active = active & (t_dist > 1e-12) & (mu_load > 0.0)

        ratio = t_dist / eps
        e_fric_c = mx.where(
            f_active,
            mx.where(
                t_dist < eps,
                mu_load * t_dist * ratio * (1.0 - ratio / 3.0),
                mu_load * (t_dist - eps / 3.0),
            ),
            0.0,
        )
        deriv_c = mx.where(
            f_active,
            mx.where(t_dist < eps, mu_load * ratio * (2.0 - ratio), mu_load),
            0.0,
        )
        inv_td = mx.where(f_active, deriv_c / mx.maximum(t_dist, 1e-12), 0.0)
        force_f = tang * inv_td[:, None]
        force_f = force_f - _dot3(force_f, normal)[:, None] * normal

        total_force = force_n + force_f  # (C, 3)
        grad = mx.zeros_like(x)
        for corner in range(4):
            grad = grad.at[batch.ids[:, corner]].add(batch.weights[:, corner : corner + 1] * total_force)

        return e_contact, mx.sum(e_fric_c), grad

    def evaluate(
        self,
        x: mx.array,
        inertial: mx.array,
        prev_x: mx.array,
        *,
        hinge_rest_angle: mx.array | None = None,
        hinge_weight: mx.array | None = None,
        spring_indices: mx.array | None = None,
        spring_targets: mx.array | None = None,
        spring_stiffness: float = 0.0,
        plane: ContactPlane | None = None,
        self_contacts: SelfContactBatch | None = None,
    ) -> EnergyTermsResult:
        """Compute full incremental potential energy breakdown and analytical gradient dE/dx."""
        inv_dt2 = 1.0 / (self.dt * self.dt)
        disp = x - inertial
        mass_col = self.vertex_mass[:, None]

        # 1. Inertia
        e_inertia = 0.5 * inv_dt2 * mx.sum(self.vertex_mass * _dot3(disp, disp))
        grad = (inv_dt2 * mass_col) * disp

        # 2. Gravity (E = g * m * y, pulls toward -Y)
        if self.gravity != 0.0:
            e_gravity = self.gravity * mx.sum(self.vertex_mass * x[:, 1])
            g_grav = mx.stack(
                [
                    mx.zeros_like(self.vertex_mass),
                    self.gravity * self.vertex_mass,
                    mx.zeros_like(self.vertex_mass),
                ],
                axis=-1,
            )
            grad = grad + g_grav
        else:
            e_gravity = mx.array(0.0, dtype=mx.float32)

        # 3. Membrane stretching
        e_stretch, g_stretch = self.stretching_energy_and_grad(x)
        grad = grad + g_stretch

        # 4. Dihedral bending (stiff panels + soft creases with non-zero theta_rest)
        e_bend, g_bend = self.bending_energy_and_grad(
            x, hinge_rest_angle=hinge_rest_angle, hinge_weight=hinge_weight
        )
        grad = grad + g_bend

        # 5. Actuation point springs
        if spring_indices is not None and spring_targets is not None and spring_stiffness > 0.0:
            s_diff = x[spring_indices] - spring_targets
            e_spring = 0.5 * spring_stiffness * mx.sum(s_diff * s_diff)
            grad = grad.at[spring_indices].add(spring_stiffness * s_diff)
        else:
            e_spring = mx.array(0.0, dtype=mx.float32)

        # 6. Analytic plane / folding-mat contact & friction
        if plane is not None and plane.stiffness > 0.0:
            e_pcontact, e_pfric, g_plane = self.plane_contact_and_friction(x, prev_x, plane)
            grad = grad + g_plane
        else:
            e_pcontact = mx.array(0.0, dtype=mx.float32)
            e_pfric = mx.array(0.0, dtype=mx.float32)

        # 7. Multi-layer cloth self-contact
        if self_contacts is not None:
            e_scontact, e_sfric, g_sc = self.self_contact_energy_and_grad(x, prev_x, self_contacts)
            grad = grad + g_sc
        else:
            e_scontact = mx.array(0.0, dtype=mx.float32)
            e_sfric = mx.array(0.0, dtype=mx.float32)

        terms = {
            "inertia": e_inertia,
            "gravity": e_gravity,
            "stretching": e_stretch,
            "bending": e_bend,
            "springs": e_spring,
            "plane_contact": e_pcontact,
            "plane_friction": e_pfric,
            "self_contact": e_scontact,
            "self_friction": e_sfric,
        }
        total = (
            e_inertia
            + e_gravity
            + e_stretch
            + e_bend
            + e_spring
            + e_pcontact
            + e_pfric
            + e_scontact
            + e_sfric
        )
        return EnergyTermsResult(total=total, gradient=grad, terms=terms)

    def loss(
        self,
        x: mx.array,
        inertial: mx.array,
        prev_x: mx.array,
        *,
        pinned: mx.array | None = None,
        hinge_rest_angle: mx.array | None = None,
        hinge_weight: mx.array | None = None,
        spring_indices: mx.array | None = None,
        spring_targets: mx.array | None = None,
        spring_stiffness: float = 0.0,
        plane: ContactPlane | None = None,
        self_contacts: SelfContactBatch | None = None,
    ) -> mx.array:
        """Differentiable scalar incremental potential using exact analytical VJP.

        Mirrors `zhojyu/nedo/nedo/train/batch.py:_TotalEnergy` — avoids fragile autograd
        through `atan2`/`sqrt` and zeros gradient on pinned vertices.
        """
        potential = self

        @mx.custom_function
        def _energy_fn(pos: mx.array) -> mx.array:
            res = potential.evaluate(
                pos,
                inertial,
                prev_x,
                hinge_rest_angle=hinge_rest_angle,
                hinge_weight=hinge_weight,
                spring_indices=spring_indices,
                spring_targets=spring_targets,
                spring_stiffness=spring_stiffness,
                plane=plane,
                self_contacts=self_contacts,
            )
            return res.total

        @_energy_fn.vjp
        def _energy_vjp(primals, cotangent, outputs):
            del outputs
            pos = primals[0] if isinstance(primals, (tuple, list)) else primals
            res = potential.evaluate(
                pos,
                inertial,
                prev_x,
                hinge_rest_angle=hinge_rest_angle,
                hinge_weight=hinge_weight,
                spring_indices=spring_indices,
                spring_targets=spring_targets,
                spring_stiffness=spring_stiffness,
                plane=plane,
                self_contacts=self_contacts,
            )
            g = res.gradient
            if pinned is not None:
                g = mx.where(pinned[:, None], 0.0, g)
            return cotangent * g

        return _energy_fn(x)


def detect_self_contact_vt_pairs(
    positions: np.ndarray,
    faces: np.ndarray,
    edges: np.ndarray,
    *,
    radius: float = 0.0015,
    stiffness: float = 2000.0,
    friction: float = 0.45,
) -> SelfContactBatch:
    """CPU broadphase + closest-point VT stencil builder (excludes 1-ring topological neighbors).

    Suitable for training-scale paper meshes (100-1,000 vertices) undergoing multi-layer folding.
    """
    pos = np.asarray(positions, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int32)
    edg = np.asarray(edges, dtype=np.int32)
    num_v = len(pos)

    # 1-ring adjacency mask to exclude vertices touching the triangle
    adj: list[set[int]] = [{i} for i in range(num_v)]
    for u, v in edg:
        adj[int(u)].add(int(v))
        adj[int(v)].add(int(u))

    tri_verts = pos[tris]  # (F, 3, 3)
    tri_min = np.min(tri_verts, axis=1) - radius  # (F, 3)
    tri_max = np.max(tri_verts, axis=1) + radius  # (F, 3)

    ids_list: list[tuple[int, int, int, int]] = []
    w_list: list[tuple[float, float, float, float]] = []

    for v in range(num_v):
        p = pos[v]
        # Vectorized AABB cull against all triangles
        hit = np.all((p >= tri_min) & (p <= tri_max), axis=-1)
        cand_faces = np.flatnonzero(hit)
        nbrs = adj[v]
        for f in cand_faces:
            i0, i1, i2 = int(tris[f, 0]), int(tris[f, 1]), int(tris[f, 2])
            if i0 in nbrs or i1 in nbrs or i2 in nbrs:
                continue
            a, b, c = pos[i0], pos[i1], pos[i2]
            b0, b1, b2 = _triangle_closest_bary(p, a, b, c)
            closest = b0 * a + b1 * b + b2 * c
            dist = float(np.linalg.norm(p - closest))
            if 1e-12 < dist < radius:
                ids_list.append((v, i0, i1, i2))
                w_list.append((1.0, -b0, -b1, -b2))

    if not ids_list:
        return SelfContactBatch(
            ids=mx.zeros((0, 4), dtype=mx.int32),
            weights=mx.zeros((0, 4), dtype=mx.float32),
            radius=radius,
            stiffness=stiffness,
            friction=friction,
        )
    return SelfContactBatch(
        ids=mx.array(np.asarray(ids_list, dtype=np.int32), dtype=mx.int32),
        weights=mx.array(np.asarray(w_list, dtype=np.float32), dtype=mx.float32),
        radius=radius,
        stiffness=stiffness,
        friction=friction,
    )


def _triangle_closest_bary(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> tuple[float, float, float]:
    """Ericson Real-Time Collision Detection closest point barycentric coords on triangle (a,b,c)."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return (1.0, 0.0, 0.0)

    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return (0.0, 1.0, 0.0)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return (1.0 - v, v, 0.0)

    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return (0.0, 0.0, 1.0)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return (1.0 - w, 0.0, w)

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return (0.0, 1.0 - w, w)

    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    return (1.0 - v - w, v, w)
