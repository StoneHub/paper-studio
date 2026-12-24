"""Stiff-paper procedural curriculum sampler for unsupervised NeDO fine-tuning.

Generates diverse, zero-disk-footprint training episodes spanning 70-120 gsm A4 & origami
sheets across all 6 canonical presets plus randomized oblique creases:
  1. `hinged_fold`: single-crease Rodrigues fold trajectories with tabletop contact
  2. `multi_crease_fold`: pre-folded primary crease(s) + active secondary crease fold (multi-layer VT self-contact)
  3. `plastic_relaxation`: zero actuation springs, non-zero plastic `theta_rest` springback & panel flatness
  4. `deep_stack_contact`: near-180° folded sheets stressing multi-layer VT self-contact + friction
  5. `cold_start_disturbed`: buckled/stretched stiff sheets recovering under varying `dt`
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

from nedo_paper.energy import ContactPlane
from nedo_paper.paper_mesh import (
    A4_HEIGHT_M,
    A4_WIDTH_M,
    ORIGAMI_SQUARE_M,
    CreaseLine,
    CreasedPaperMesh,
    HingedFoldFrame,
    HingedFoldTrajectory,
    PaperMaterial,
    PaperPreset,
    _calibrated_crease_angle,
    _fold_pose_single_crease,
    _side_of_crease_xz,
    build_crease_aligned_sheet,
    build_preset_paper_mesh,
    generate_hinged_fold_trajectory,
    rodrigues_rotate,
)

EpisodeArchetype = Literal[
    "hinged_fold",
    "multi_crease_fold",
    "plastic_relaxation",
    "deep_stack_contact",
    "cold_start_disturbed",
]

ALL_PRESETS: tuple[PaperPreset, ...] = (
    "half_fold",
    "letter_trifold",
    "accordion_z",
    "diagonal_origami",
    "airplane_nose",
    "waterbomb",
)

MULTI_CREASE_PRESETS: tuple[PaperPreset, ...] = (
    "letter_trifold",
    "accordion_z",
    "airplane_nose",
    "waterbomb",
)


@dataclass(frozen=True)
class CurriculumConfig:
    """Sampling ranges for ultra-stiff plastically creasing paper (70-120 gsm)."""

    gsm_range: tuple[float, float] = (70.0, 120.0)
    tri_ke_range: tuple[float, float] = (500.0, 5000.0)
    tri_ka_range: tuple[float, float] = (1000.0, 10000.0)
    panel_edge_ke_range: tuple[float, float] = (0.02, 0.25)
    crease_edge_ke_range: tuple[float, float] = (1e-4, 3e-3)
    uniform_edge_ke_prob: float = 0.15
    friction_range: tuple[float, float] = (0.30, 0.65)
    dt_choices: tuple[float, ...] = (1.0 / 300.0, 1.0 / 240.0, 1.0 / 120.0)
    a4_resolutions: tuple[tuple[int, int], ...] = ((6, 8), (8, 10), (10, 14))
    square_resolutions: tuple[tuple[int, int], ...] = ((6, 6), (8, 8), (10, 10))
    iters_per_frame_range: tuple[int, int] = (12, 24)
    num_frames_range: tuple[int, int] = (14, 30)
    plane_radius: float = 0.002
    plane_stiffness_range: tuple[float, float] = (1500.0, 4000.0)
    self_contact_radius: float = 0.0025
    self_contact_stiffness: float = 2500.0
    curriculum_warmup_frac: float = 0.25
    random_oblique_prob: float = 0.12


@dataclass(frozen=True)
class EpisodeSpec:
    """Self-contained specification for spawning an `ActiveEpisode` in the trainer pool."""

    preset_name: str
    archetype: EpisodeArchetype
    mesh: CreasedPaperMesh
    trajectory: HingedFoldTrajectory
    plane: ContactPlane | None
    enable_self_contact: bool
    self_contact_radius: float
    self_contact_stiffness: float
    self_contact_friction: float
    iters_per_frame: int
    initial_frame_index: int = 0
    use_kinematic_init: bool = True
    initial_noise_std: float = 0.0
    damping_rate: float = 2.0


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


def sample_paper_material(
    rng: np.random.Generator,
    cfg: CurriculumConfig,
    *,
    progress: float = 1.0,
) -> PaperMaterial:
    """Sample physically realistic 70-120 gsm stiff paper material with curriculum ramp."""
    p = max(0.0, min(1.0, progress))
    ramp = min(1.0, p / max(cfg.curriculum_warmup_frac, 1e-6))

    gsm = float(rng.uniform(cfg.gsm_range[0], cfg.gsm_range[1]))

    # Smoothly expand upper stiffness ceiling during early curriculum warmup
    ke_lo, ke_hi_full = cfg.tri_ke_range
    ke_hi = ke_lo * ((ke_hi_full / ke_lo) ** (0.35 + 0.65 * ramp))
    tri_ke = _log_uniform(rng, ke_lo, ke_hi)

    ka_lo, ka_hi_full = cfg.tri_ka_range
    ka_lo_eff = max(ka_lo, 1.2 * tri_ke)
    ka_hi_eff = min(ka_hi_full, max(ka_lo_eff * 1.1, 2.5 * tri_ke))
    tri_ka = _log_uniform(rng, ka_lo_eff, ka_hi_eff)

    # Panel bending scales roughly with (gsm / 80)^2 * log-uniform jitter
    gsm_scale = (gsm / 80.0) ** 1.5
    p_lo, p_hi_full = cfg.panel_edge_ke_range
    p_hi = p_lo * ((p_hi_full / p_lo) ** (0.4 + 0.6 * ramp))
    panel_ke = min(p_hi_full, _log_uniform(rng, p_lo, p_hi) * gsm_scale)

    if rng.random() < cfg.uniform_edge_ke_prob:
        # Uniform edge_ke regime matching `nedo-web-sim@0.5.0`'s single-material cloth mode
        crease_ke = panel_ke
    else:
        c_lo, c_hi = cfg.crease_edge_ke_range
        crease_ke = min(panel_ke * 0.1, _log_uniform(rng, c_lo, c_hi))

    friction = float(rng.uniform(cfg.friction_range[0], cfg.friction_range[1]))
    return PaperMaterial(
        gsm=gsm,
        tri_ke=tri_ke,
        tri_ka=tri_ka,
        panel_edge_ke=panel_ke,
        crease_edge_ke=crease_ke,
        friction=friction,
    )


def _sample_random_oblique_sheet(
    rng: np.random.Generator,
    material: PaperMaterial,
    cfg: CurriculumConfig,
) -> tuple[str, CreasedPaperMesh]:
    """Generate a random A4 or origami sheet with 1-2 oblique/off-center creases."""
    is_square = bool(rng.random() < 0.45)
    if is_square:
        w = h = ORIGAMI_SQUARE_M
        nx, nz = cfg.square_resolutions[int(rng.integers(len(cfg.square_resolutions)))]
    else:
        w, h = A4_WIDTH_M, A4_HEIGHT_M
        nx, nz = cfg.a4_resolutions[int(rng.integers(len(cfg.a4_resolutions)))]

    hw, hh = 0.5 * w, 0.5 * h
    angle = float(rng.uniform(0.0, math.pi))
    offset = float(rng.uniform(-0.22, 0.22)) * min(w, h)
    dx, dz = math.cos(angle), math.sin(angle)
    nx_l, nz_l = -dz, dx
    span = math.hypot(w, h)
    cx, cz = offset * nx_l, offset * nz_l
    p0 = (cx - span * dx, cz - span * dz)
    p1 = (cx + span * dx, cz + span * dz)
    # Clip line endpoints nicely to sheet box bounds so segment covers the sheet
    fold_type: Literal["valley", "mountain"] = "valley" if rng.random() < 0.7 else "mountain"
    moving_side: Literal["left", "right"] = "left" if rng.random() < 0.5 else "right"
    target = float(rng.uniform(math.pi * 0.35, math.pi * 0.96))
    crease = CreaseLine(a=p0, b=p1, target_angle=target, fold_type=fold_type, moving_side=moving_side)
    mesh = build_crease_aligned_sheet(
        width=w, height=h, nx=nx, nz=nz, creases=(crease,), material=material
    )
    return "random_oblique", mesh


def _fold_pose_sequential(
    rest: np.ndarray,
    creases: tuple[CreaseLine, ...],
    angles: list[float],
) -> np.ndarray:
    """Apply a sequence of rigid Rodrigues folds cleanly for multi-crease presets.

    Each crease rotates its moving side in the current 3D frame (axis transformed by any
    prior fold on the crease's own endpoints is approximated in rest XZ for non-crossing
    parallel/symmetric panels, which holds accurately for trifold, accordion, and nose folds).
    """
    pos = np.asarray(rest, dtype=np.float64).copy()
    rest_xz = np.asarray(rest[:, [0, 2]], dtype=np.float64)
    for crease, angle in zip(creases, angles):
        if abs(angle) < 1e-8:
            continue
        side_vals = _side_of_crease_xz(rest_xz, crease)
        moving_mask = side_vals > 1e-7 if crease.moving_side == "left" else side_vals < -1e-7
        if not np.any(moving_mask):
            continue
        origin = np.array([crease.a[0], 0.0, crease.a[1]], dtype=np.float64)
        vec = np.array([crease.b[0] - crease.a[0], 0.0, crease.b[1] - crease.a[1]], dtype=np.float64)
        axis = vec / max(float(np.linalg.norm(vec)), 1e-12)
        probe = rodrigues_rotate(pos[moving_mask], origin, axis, 0.1)
        # Positive angle lifts moving flap toward +Y (valley); negative bends toward -Y (mountain)
        sign = 1.0 if float(np.mean(probe[:, 1] - pos[moving_mask, 1])) >= 0.0 else -1.0
        pos[moving_mask] = rodrigues_rotate(pos[moving_mask], origin, axis, sign * angle)
    return pos.astype(np.float32)


def build_multi_crease_trajectory(
    mesh: CreasedPaperMesh,
    *,
    primary_crease: int = 0,
    secondary_crease: int = 1,
    primary_angle: float | None = None,
    secondary_target: float | None = None,
    num_steps: int = 24,
    dt: float = 1.0 / 300.0,
    plasticity: float = 0.88,
    yield_angle: float = math.pi / 12.0,
    spring_stiffness: float = 140.0,
    max_spring_vertices: int = 6,
) -> HingedFoldTrajectory:
    """Fold `secondary_crease` while `primary_crease` holds a pre-folded plastic `theta_rest`."""
    c0 = mesh.creases[primary_crease]
    c1 = mesh.creases[secondary_crease]
    rest = mesh.topology.rest
    rest_xz = rest[:, [0, 2]]

    ang0 = c0.signed_target_angle if primary_angle is None else float(primary_angle)
    ang1_final = c1.signed_target_angle if secondary_target is None else float(secondary_target)

    # Identify vertices on the stationary center/base panel (not on either moving flap)
    s0 = _side_of_crease_xz(rest_xz, c0)
    s1 = _side_of_crease_xz(rest_xz, c1)
    m0 = s0 > 1e-7 if c0.moving_side == "left" else s0 < -1e-7
    m1 = s1 > 1e-7 if c1.moving_side == "left" else s1 < -1e-7
    base_mask = (~m0) & (~m1)
    if np.sum(base_mask) < 3:
        # Fallback: stationary side of secondary crease
        base_dist = -s1 if c1.moving_side == "left" else s1
        base_mask = base_dist >= 0.35 * float(np.max(base_dist))
    if not np.any(base_mask):
        base_mask[0] = True
    pin_indices = np.flatnonzero(base_mask).astype(np.int32)

    # Grab handles on secondary crease's moving flap
    moving1_dist = s1 if c1.moving_side == "left" else -s1
    max_m1 = float(np.max(moving1_dist))
    cand = np.flatnonzero(moving1_dist >= 0.80 * max_m1)
    if len(cand) == 0:
        cand = np.array([int(np.argmax(moving1_dist))], dtype=np.int32)
    if len(cand) > max_spring_vertices:
        pick = np.linspace(0, len(cand) - 1, max_spring_vertices).round().astype(np.int32)
        cand = cand[pick]
    spring_indices = cand.astype(np.int32)

    # Calibrated dihedral signs for both creases
    h0_idx = np.flatnonzero(mesh.hinge_crease_id == primary_crease)
    h1_idx = np.flatnonzero(mesh.hinge_crease_id == secondary_crease)
    sign0 = _calibrated_crease_angle(rest, mesh.topology.hinges[h0_idx], c0, 1.0)
    sign1 = _calibrated_crease_angle(rest, mesh.topology.hinges[h1_idx], c1, 1.0)

    # Primary crease already has plastic rest angle
    p0_mag = plasticity * max(0.0, abs(ang0) - yield_angle)
    p0_signed = math.copysign(p0_mag, ang0) if p0_mag > 0.0 else 0.0

    # Ensure primary crease pose stays above floor (shift +y if mountain fold dips negative)
    frames: list[HingedFoldFrame] = []
    max_abs1 = 0.0
    for step in range(num_steps):
        u = step / float(max(num_steps - 1, 1))
        ramp = 1.0 if u >= 0.75 else 0.5 * (1.0 - math.cos(math.pi * (u / 0.75)))
        phi1 = ang1_final * ramp
        max_abs1 = max(max_abs1, abs(phi1))

        p1_mag = plasticity * max(0.0, max_abs1 - yield_angle)
        p1_signed = math.copysign(p1_mag, ang1_final) if p1_mag > 0.0 else 0.0

        rest_angles = mesh.hinge_rest_angle.copy()
        if len(h0_idx) > 0:
            rest_angles[h0_idx] = sign0 * p0_signed
        if len(h1_idx) > 0:
            rest_angles[h1_idx] = sign1 * p1_signed

        pose = _fold_pose_sequential(rest, (c0, c1), [ang0, phi1])
        # Shift pins & pose slightly in +Y if any vertex dipped below y=0 (e.g., accordion mountain)
        min_y = float(np.min(pose[:, 1]))
        if min_y < 0.001:
            pose = pose.copy()
            pose[:, 1] += 0.001 - min_y

        frames.append(
            HingedFoldFrame(
                step=step,
                time=step * dt,
                fold_angle=phi1,
                hinge_rest_angle=rest_angles,
                pin_targets=pose[pin_indices].copy(),
                spring_targets=pose[spring_indices].copy(),
                kinematic_pose=pose,
            )
        )

    return HingedFoldTrajectory(
        mesh=mesh,
        dt=dt,
        crease_index=secondary_crease,
        pinned=base_mask.astype(np.bool_),
        pin_indices=pin_indices,
        spring_indices=spring_indices,
        spring_stiffness=spring_stiffness,
        frames=tuple(frames),
    )


def build_relaxation_trajectory(
    mesh: CreasedPaperMesh,
    *,
    crease_angles: list[float],
    num_steps: int = 16,
    dt: float = 1.0 / 300.0,
    initial_angle_scale: float = 0.75,
) -> HingedFoldTrajectory:
    """Free springback/settling trajectory with zero actuation springs and non-zero plastic `theta_rest`."""
    rest = mesh.topology.rest
    c0 = mesh.creases[0]
    side_vals = _side_of_crease_xz(rest[:, [0, 2]], c0)
    base_dist = -side_vals if c0.moving_side == "left" else side_vals
    pinned = base_dist >= 0.45 * float(np.max(base_dist))
    if not np.any(pinned):
        pinned[int(np.argmax(base_dist))] = True
    pin_indices = np.flatnonzero(pinned).astype(np.int32)

    rest_angles = mesh.hinge_rest_angle.copy()
    for c_idx, (crease, ang) in enumerate(zip(mesh.creases, crease_angles)):
        h_idx = np.flatnonzero(mesh.hinge_crease_id == c_idx)
        if len(h_idx) > 0:
            signs = _calibrated_crease_angle(rest, mesh.topology.hinges[h_idx], crease, 1.0)
            rest_angles[h_idx] = signs * ang

    init_angles = [a * initial_angle_scale for a in crease_angles]
    init_pose = _fold_pose_sequential(rest, mesh.creases[: len(init_angles)], init_angles)
    min_y = float(np.min(init_pose[:, 1]))
    if min_y < 0.001:
        init_pose = init_pose.copy()
        init_pose[:, 1] += 0.001 - min_y

    pin_targets = init_pose[pin_indices].copy()
    empty_sp_idx = np.zeros((0,), dtype=np.int32)
    empty_sp_tgt = np.zeros((0, 3), dtype=np.float32)

    frames = tuple(
        HingedFoldFrame(
            step=step,
            time=step * dt,
            fold_angle=crease_angles[0],
            hinge_rest_angle=rest_angles.copy(),
            pin_targets=pin_targets.copy(),
            spring_targets=empty_sp_tgt,
            kinematic_pose=init_pose.copy(),
        )
        for step in range(num_steps)
    )
    return HingedFoldTrajectory(
        mesh=mesh,
        dt=dt,
        crease_index=0,
        pinned=pinned,
        pin_indices=pin_indices,
        spring_indices=empty_sp_idx,
        spring_stiffness=0.0,
        frames=frames,
    )


def sample_curriculum_episode(
    rng: np.random.Generator,
    cfg: CurriculumConfig | None = None,
    *,
    progress: float = 1.0,
) -> EpisodeSpec:
    """Sample a diverse, physically valid stiff-paper training episode."""
    c = cfg or CurriculumConfig()
    material = sample_paper_material(rng, c, progress=progress)
    dt = float(c.dt_choices[int(rng.integers(len(c.dt_choices)))])
    iters_per_frame = int(rng.integers(c.iters_per_frame_range[0], c.iters_per_frame_range[1] + 1))
    num_frames = int(rng.integers(c.num_frames_range[0], c.num_frames_range[1] + 1))

    # Choose archetype
    u = float(rng.random())
    if u < 0.45:
        archetype: EpisodeArchetype = "hinged_fold"
    elif u < 0.65:
        archetype = "multi_crease_fold"
    elif u < 0.80:
        archetype = "plastic_relaxation"
    elif u < 0.90:
        archetype = "deep_stack_contact"
    else:
        archetype = "cold_start_disturbed"

    # Build mesh for archetype
    if archetype == "multi_crease_fold":
        preset = MULTI_CREASE_PRESETS[int(rng.integers(len(MULTI_CREASE_PRESETS)))]
        is_sq = preset in ("diagonal_origami", "waterbomb")
        nx, nz = (
            c.square_resolutions[int(rng.integers(len(c.square_resolutions)))]
            if is_sq
            else c.a4_resolutions[int(rng.integers(len(c.a4_resolutions)))]
        )
        mesh = build_preset_paper_mesh(preset, nx=nx, nz=nz, material=material)
        preset_name = preset
    elif rng.random() < c.random_oblique_prob and archetype != "deep_stack_contact":
        preset_name, mesh = _sample_random_oblique_sheet(rng, material, c)
    else:
        preset = ALL_PRESETS[int(rng.integers(len(ALL_PRESETS)))]
        is_sq = preset in ("diagonal_origami", "waterbomb")
        nx, nz = (
            c.square_resolutions[int(rng.integers(len(c.square_resolutions)))]
            if is_sq
            else c.a4_resolutions[int(rng.integers(len(c.a4_resolutions)))]
        )
        mesh = build_preset_paper_mesh(preset, nx=nx, nz=nz, material=material)
        preset_name = preset

    plane_k = float(rng.uniform(c.plane_stiffness_range[0], c.plane_stiffness_range[1]))
    plane: ContactPlane | None = ContactPlane.floor(
        y=-0.0005,
        radius=c.plane_radius,
        stiffness=plane_k,
        friction=material.friction,
    )

    if archetype == "hinged_fold":
        c_idx = int(rng.integers(len(mesh.creases)))
        sign = 1.0 if rng.random() < 0.78 else -1.0
        target_angle = sign * float(rng.uniform(math.pi * 0.25, math.pi * 0.95))
        spring_k = _log_uniform(rng, 60.0, 300.0)
        traj = generate_hinged_fold_trajectory(
            mesh,
            crease_index=c_idx,
            num_steps=num_frames,
            dt=dt,
            target_angle=target_angle,
            plasticity=float(rng.uniform(0.65, 0.95)),
            spring_stiffness=spring_k,
        )
        # If mountain fold goes below floor, lift floor out of the way so mountain fold is unimpeded
        if sign < 0.0:
            plane = ContactPlane.floor(y=-0.25, radius=c.plane_radius, stiffness=plane_k, friction=material.friction)
        # Start either at frame 0 or mid-trajectory for rich deep-fold coverage
        start_idx = 0 if rng.random() < 0.55 else int(rng.integers(1, max(2, num_frames // 2)))
        noise = 0.0 if start_idx == 0 else float(rng.uniform(0.0005, 0.0025))
        return EpisodeSpec(
            preset_name=preset_name,
            archetype=archetype,
            mesh=mesh,
            trajectory=traj,
            plane=plane,
            enable_self_contact=abs(target_angle) > math.pi * 0.80,
            self_contact_radius=c.self_contact_radius,
            self_contact_stiffness=c.self_contact_stiffness,
            self_contact_friction=material.friction,
            iters_per_frame=iters_per_frame,
            initial_frame_index=start_idx,
            use_kinematic_init=start_idx > 0,
            initial_noise_std=noise,
        )

    if archetype == "multi_crease_fold":
        n_c = len(mesh.creases)
        c0 = 0
        c1 = 1 if n_c == 2 else int(rng.integers(1, n_c))
        ang0 = mesh.creases[c0].signed_target_angle * float(rng.uniform(0.65, 0.98))
        ang1 = mesh.creases[c1].signed_target_angle * float(rng.uniform(0.75, 1.02))
        ang1 = max(-math.pi * 0.97, min(math.pi * 0.97, ang1))
        traj = build_multi_crease_trajectory(
            mesh,
            primary_crease=c0,
            secondary_crease=c1,
            primary_angle=ang0,
            secondary_target=ang1,
            num_steps=num_frames,
            dt=dt,
            spring_stiffness=_log_uniform(rng, 80.0, 260.0),
        )
        return EpisodeSpec(
            preset_name=preset_name,
            archetype=archetype,
            mesh=mesh,
            trajectory=traj,
            plane=plane,
            enable_self_contact=True,
            self_contact_radius=c.self_contact_radius,
            self_contact_stiffness=c.self_contact_stiffness,
            self_contact_friction=material.friction,
            iters_per_frame=iters_per_frame,
            initial_frame_index=0,
            use_kinematic_init=True,
            initial_noise_std=float(rng.uniform(0.0002, 0.0012)),
        )

    if archetype == "plastic_relaxation":
        n_active = min(len(mesh.creases), 2)
        angles = [
            mesh.creases[i].signed_target_angle * float(rng.uniform(0.45, 0.95))
            for i in range(n_active)
        ]
        traj = build_relaxation_trajectory(
            mesh,
            crease_angles=angles,
            num_steps=max(10, num_frames // 2),
            dt=dt,
            initial_angle_scale=float(rng.uniform(0.55, 1.25)),
        )
        return EpisodeSpec(
            preset_name=preset_name,
            archetype=archetype,
            mesh=mesh,
            trajectory=traj,
            plane=plane,
            enable_self_contact=any(abs(a) > math.pi * 0.80 for a in angles),
            self_contact_radius=c.self_contact_radius,
            self_contact_stiffness=c.self_contact_stiffness,
            self_contact_friction=material.friction,
            iters_per_frame=iters_per_frame,
            initial_frame_index=0,
            use_kinematic_init=True,
            initial_noise_std=float(rng.uniform(0.0008, 0.003)),
        )

    if archetype == "deep_stack_contact":
        c_idx = int(rng.integers(len(mesh.creases)))
        target_angle = float(rng.uniform(math.pi * 0.92, math.pi * 0.99))
        traj = generate_hinged_fold_trajectory(
            mesh,
            crease_index=c_idx,
            num_steps=max(12, num_frames // 2),
            dt=dt,
            target_angle=target_angle,
            plasticity=0.92,
            spring_stiffness=_log_uniform(rng, 100.0, 280.0),
        )
        start_idx = max(1, len(traj.frames) // 2)
        return EpisodeSpec(
            preset_name=preset_name,
            archetype=archetype,
            mesh=mesh,
            trajectory=traj,
            plane=plane,
            enable_self_contact=True,
            self_contact_radius=max(c.self_contact_radius, 0.0035),
            self_contact_stiffness=max(c.self_contact_stiffness, 3000.0),
            self_contact_friction=material.friction,
            iters_per_frame=iters_per_frame,
            initial_frame_index=start_idx,
            use_kinematic_init=True,
            initial_noise_std=float(rng.uniform(0.0003, 0.0015)),
        )

    # cold_start_disturbed: high-strain membrane + bending perturbation recovery
    c_idx = int(rng.integers(len(mesh.creases)))
    target_angle = float(rng.uniform(math.pi * 0.3, math.pi * 0.85))
    traj = generate_hinged_fold_trajectory(
        mesh,
        crease_index=c_idx,
        num_steps=max(10, num_frames // 2),
        dt=dt,
        target_angle=target_angle,
        plasticity=0.85,
        spring_stiffness=_log_uniform(rng, 60.0, 220.0),
    )
    start_idx = int(rng.integers(0, max(1, len(traj.frames) // 2)))
    return EpisodeSpec(
        preset_name=preset_name,
        archetype=archetype,
        mesh=mesh,
        trajectory=traj,
        plane=plane,
        enable_self_contact=False,
        self_contact_radius=c.self_contact_radius,
        self_contact_stiffness=c.self_contact_stiffness,
        self_contact_friction=material.friction,
        iters_per_frame=iters_per_frame,
        initial_frame_index=start_idx,
        use_kinematic_init=True,
        initial_noise_std=float(rng.uniform(0.002, 0.006)),
    )
