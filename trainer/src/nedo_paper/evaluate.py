"""Quantitative stiff-paper benchmark suite for evaluating `.nedw` NeDO checkpoints.

Compares stock `nedo-2026-12-05` vs fine-tuned paper checkpoints across 9 deterministic
held-out stiff-paper scenarios (70-120 gsm, tri_ke 600-5000 N/m, tri_ka 1200-10000 N/m,
all 6 presets, multi-layer VT self-contact, plastic relaxation, and uniform `nedo-web-sim`
mode), measuring:
  - Energy & gradient-norm reduction at 10, 20, and 30 inner iterations
  - Membrane edge stretch strain & triangle area strain (%)
  - Panel flatness (non-crease dihedral RMS, degrees)
  - Crease angle tracking error vs target plastic `theta_rest` (degrees)
  - Multi-frame sequential rollout stability (10 frames x 20 iters)
  - FP32 vs FP16 `.nedw` quantization delta
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Sequence

import mlx.core as mx
import numpy as np

from nedo_paper.curriculum import build_multi_crease_trajectory, build_relaxation_trajectory
from nedo_paper.energy import (
    ContactPlane,
    PaperIncrementalPotential,
    SelfContactBatch,
    detect_self_contact_vt_pairs,
)
from nedo_paper.model import LearnedOptimizer, MLXGraph, OptimizerHistory
from nedo_paper.nedw import NedwWeights, read_nedw
from nedo_paper.paper_mesh import (
    CreasedPaperMesh,
    HingedFoldTrajectory,
    PaperMaterial,
    build_preset_paper_mesh,
    generate_hinged_fold_trajectory,
)
from nedo_paper.topology import compute_dihedral_angles


@dataclass(frozen=True)
class BenchmarkScenario:
    """Single held-out stiff-paper evaluation scenario."""

    name: str
    mesh: CreasedPaperMesh
    trajectory: HingedFoldTrajectory
    plane: ContactPlane
    enable_self_contact: bool
    self_contact_radius: float
    self_contact_stiffness: float
    single_frame_index: int
    single_frame_noise_std: float
    rollout_start_frame: int
    rollout_num_frames: int
    seed: int


@dataclass(frozen=True)
class ScenarioMetrics:
    """Quantitative metrics for one benchmark scenario."""

    name: str
    num_vertices: int
    tri_ke: float
    panel_edge_ke: float
    crease_edge_ke: float
    # Single-frame convergence (10 / 20 / 30 iters)
    e_init: float
    e_10: float
    e_20: float
    e_30: float
    e_ratio_10: float
    e_ratio_20: float
    e_ratio_30: float
    grad_norm_init: float
    grad_norm_20: float
    grad_ratio_20: float
    edge_strain_rms_pct: float
    edge_strain_max_pct: float
    area_strain_rms_pct: float
    panel_flatness_rms_deg: float
    crease_error_deg: float
    # 10-frame x 20-iter rollout
    rollout_finite: bool
    rollout_mean_e_ratio: float
    rollout_edge_strain_rms_pct: float
    rollout_area_strain_rms_pct: float
    rollout_panel_flatness_rms_deg: float
    rollout_crease_error_deg: float
    rollout_max_pen_mm: float


@dataclass(frozen=True)
class BenchmarkSummary:
    """Aggregate benchmark report for a single checkpoint."""

    label: str
    scenarios: tuple[ScenarioMetrics, ...]
    geomean_e_ratio_10: float
    geomean_e_ratio_20: float
    geomean_e_ratio_30: float
    geomean_grad_ratio_20: float
    geomean_rollout_e_ratio: float
    mean_edge_strain_rms_pct: float
    mean_area_strain_rms_pct: float
    mean_panel_flatness_deg: float
    mean_crease_error_deg: float
    all_finite: bool

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "aggregate": {
                "geomean_e_ratio_10": self.geomean_e_ratio_10,
                "geomean_e_ratio_20": self.geomean_e_ratio_20,
                "geomean_e_ratio_30": self.geomean_e_ratio_30,
                "geomean_grad_ratio_20": self.geomean_grad_ratio_20,
                "geomean_rollout_e_ratio": self.geomean_rollout_e_ratio,
                "mean_edge_strain_rms_pct": self.mean_edge_strain_rms_pct,
                "mean_area_strain_rms_pct": self.mean_area_strain_rms_pct,
                "mean_panel_flatness_deg": self.mean_panel_flatness_deg,
                "mean_crease_error_deg": self.mean_crease_error_deg,
                "all_finite": self.all_finite,
            },
            "scenarios": [asdict(s) for s in self.scenarios],
        }


@dataclass(frozen=True)
class QuantizationDelta:
    """FP32 vs FP16 `.nedw` parity metrics on the benchmark suite."""

    max_vertex_pos_diff_m: float
    mean_vertex_pos_diff_m: float
    max_rel_energy_diff: float
    fp32_geomean_e_ratio_20: float
    fp16_geomean_e_ratio_20: float


def _lift_trajectory_above_floor(traj: HingedFoldTrajectory, min_clearance: float = 0.002) -> HingedFoldTrajectory:
    """Shift trajectory frames slightly in +Y so all rest poses sit cleanly at y >= min_clearance."""
    min_y = min(float(np.min(f.kinematic_pose[:, 1])) for f in traj.frames)
    shift = max(0.0, min_clearance - min_y)
    if shift <= 0.0:
        return traj
    delta = np.array([0.0, shift, 0.0], dtype=np.float32)
    from nedo_paper.paper_mesh import HingedFoldFrame

    new_frames = tuple(
        HingedFoldFrame(
            step=f.step,
            time=f.time,
            fold_angle=f.fold_angle,
            hinge_rest_angle=f.hinge_rest_angle,
            pin_targets=f.pin_targets + delta,
            spring_targets=f.spring_targets + delta if len(f.spring_targets) > 0 else f.spring_targets,
            kinematic_pose=f.kinematic_pose + delta,
        )
        for f in traj.frames
    )
    return HingedFoldTrajectory(
        mesh=traj.mesh,
        dt=traj.dt,
        crease_index=traj.crease_index,
        pinned=traj.pinned,
        pin_indices=traj.pin_indices,
        spring_indices=traj.spring_indices,
        spring_stiffness=traj.spring_stiffness,
        frames=new_frames,
    )


def build_benchmark_suite() -> tuple[BenchmarkScenario, ...]:
    """Construct the 9 deterministic held-out stiff-paper evaluation scenarios."""
    plane_std = ContactPlane.floor(y=0.0, radius=0.002, stiffness=2500.0, friction=0.45)

    # 1. Standard 80 gsm A4 half-fold
    m1 = build_preset_paper_mesh(
        "half_fold",
        nx=8,
        nz=10,
        material=PaperMaterial(gsm=80.0, tri_ke=1000.0, tri_ka=2000.0, panel_edge_ke=0.05, crease_edge_ke=5e-4),
    )
    t1 = _lift_trajectory_above_floor(
        generate_hinged_fold_trajectory(m1, crease_index=0, num_steps=24, dt=1.0 / 300.0, target_angle=math.pi * 0.88, spring_stiffness=140.0)
    )

    # 2. Ultra-stiff 120 gsm cardstock half-fold
    m2 = build_preset_paper_mesh(
        "half_fold",
        nx=8,
        nz=10,
        material=PaperMaterial(gsm=120.0, tri_ke=5000.0, tri_ka=10000.0, panel_edge_ke=0.20, crease_edge_ke=1e-3),
    )
    t2 = _lift_trajectory_above_floor(
        generate_hinged_fold_trajectory(m2, crease_index=0, num_steps=24, dt=1.0 / 300.0, target_angle=math.pi * 0.90, spring_stiffness=220.0)
    )

    # 3. 90 gsm A4 letter trifold (multi-layer + VT self-contact)
    m3 = build_preset_paper_mesh(
        "letter_trifold",
        nx=8,
        nz=10,
        material=PaperMaterial(gsm=90.0, tri_ke=1500.0, tri_ka=3000.0, panel_edge_ke=0.08, crease_edge_ke=5e-4),
    )
    t3 = _lift_trajectory_above_floor(
        build_multi_crease_trajectory(
            m3,
            primary_crease=0,
            secondary_crease=1,
            primary_angle=math.pi * 0.90,
            secondary_target=math.pi * 0.92,
            num_steps=20,
            dt=1.0 / 300.0,
            spring_stiffness=160.0,
        )
    )

    # 4. 100 gsm A4 accordion Z-fold (valley + mountain multi-layer + VT self-contact)
    m4 = build_preset_paper_mesh(
        "accordion_z",
        nx=8,
        nz=10,
        material=PaperMaterial(gsm=100.0, tri_ke=2000.0, tri_ka=4000.0, panel_edge_ke=0.10, crease_edge_ke=8e-4),
    )
    t4 = _lift_trajectory_above_floor(
        build_multi_crease_trajectory(
            m4,
            primary_crease=0,
            secondary_crease=1,
            primary_angle=math.pi * 0.85,
            secondary_target=-math.pi * 0.85,
            num_steps=20,
            dt=1.0 / 300.0,
            spring_stiffness=160.0,
        )
    )

    # 5. 70 gsm diagonal origami square
    m5 = build_preset_paper_mesh(
        "diagonal_origami",
        nx=8,
        nz=8,
        material=PaperMaterial(gsm=70.0, tri_ke=600.0, tri_ka=1200.0, panel_edge_ke=0.03, crease_edge_ke=3e-4),
    )
    t5 = _lift_trajectory_above_floor(
        generate_hinged_fold_trajectory(m5, crease_index=0, num_steps=24, dt=1.0 / 300.0, target_angle=math.pi * 0.94, spring_stiffness=120.0)
    )

    # 6. 100 gsm A4 airplane nose (oblique 45° nose fold)
    m6 = build_preset_paper_mesh(
        "airplane_nose",
        nx=8,
        nz=10,
        material=PaperMaterial(gsm=100.0, tri_ke=2500.0, tri_ka=5000.0, panel_edge_ke=0.12, crease_edge_ke=6e-4),
    )
    t6 = _lift_trajectory_above_floor(
        generate_hinged_fold_trajectory(m6, crease_index=1, num_steps=20, dt=1.0 / 300.0, target_angle=math.pi * 0.90, spring_stiffness=180.0)
    )

    # 7. 80 gsm waterbomb origami square (oblique crease)
    m7 = build_preset_paper_mesh(
        "waterbomb",
        nx=8,
        nz=8,
        material=PaperMaterial(gsm=80.0, tri_ke=1200.0, tri_ka=2400.0, panel_edge_ke=0.06, crease_edge_ke=4e-4),
    )
    t7 = _lift_trajectory_above_floor(
        generate_hinged_fold_trajectory(m7, crease_index=0, num_steps=20, dt=1.0 / 300.0, target_angle=math.pi * 0.78, spring_stiffness=140.0)
    )

    # 8. 100 gsm free plastic relaxation (zero springs, strong theta_rest=135°)
    m8 = build_preset_paper_mesh(
        "half_fold",
        nx=8,
        nz=10,
        material=PaperMaterial(gsm=100.0, tri_ke=3000.0, tri_ka=6000.0, panel_edge_ke=0.15, crease_edge_ke=8e-4),
    )
    t8 = _lift_trajectory_above_floor(
        build_relaxation_trajectory(m8, crease_angles=[math.pi * 0.75], num_steps=14, dt=1.0 / 300.0, initial_angle_scale=0.68)
    )

    # 9. 90 gsm uniform edge_ke mode (exact `nedo-web-sim@0.5.0` single clothMat.edgeKe compatibility)
    m9 = build_preset_paper_mesh(
        "half_fold",
        nx=8,
        nz=10,
        material=PaperMaterial(gsm=90.0, tri_ke=1500.0, tri_ka=3000.0, panel_edge_ke=0.04, crease_edge_ke=0.04),
    )
    t9 = _lift_trajectory_above_floor(
        generate_hinged_fold_trajectory(m9, crease_index=0, num_steps=24, dt=1.0 / 300.0, target_angle=math.pi * 0.85, spring_stiffness=150.0)
    )

    return (
        BenchmarkScenario("half_fold_80gsm", m1, t1, plane_std, False, 0.0025, 2500.0, 12, 0.0018, 4, 10, 101),
        BenchmarkScenario("half_fold_120gsm", m2, t2, plane_std, False, 0.0025, 2500.0, 12, 0.0018, 4, 10, 102),
        BenchmarkScenario("trifold_90gsm_vt", m3, t3, plane_std, True, 0.003, 2500.0, 12, 0.0012, 6, 10, 103),
        BenchmarkScenario("accordion_100gsm_vt", m4, t4, plane_std, True, 0.003, 2500.0, 10, 0.0012, 5, 10, 104),
        BenchmarkScenario("diagonal_70gsm", m5, t5, plane_std, True, 0.003, 2500.0, 14, 0.0015, 6, 10, 105),
        BenchmarkScenario("airplane_nose_100gsm", m6, t6, plane_std, False, 0.0025, 2500.0, 10, 0.0015, 4, 10, 106),
        BenchmarkScenario("waterbomb_80gsm", m7, t7, plane_std, False, 0.0025, 2500.0, 10, 0.0015, 4, 10, 107),
        BenchmarkScenario("plastic_relax_100gsm", m8, t8, plane_std, False, 0.0025, 2500.0, 0, 0.0020, 0, 10, 108),
        BenchmarkScenario("uniform_edgeke_90gsm", m9, t9, plane_std, False, 0.0025, 2500.0, 12, 0.0018, 4, 10, 109),
    )


def compute_geometry_metrics(
    positions: np.ndarray,
    mesh: CreasedPaperMesh,
    hinge_rest_angle: np.ndarray,
    *,
    plane: ContactPlane | None = None,
    self_contacts: SelfContactBatch | None = None,
) -> dict[str, float]:
    """Compute physical quality metrics (stretch/area strain, panel flatness, crease accuracy, contact pen)."""
    pos = np.asarray(positions, dtype=np.float64)
    topo = mesh.topology

    # Edge length stretch strain
    e0 = pos[topo.edges[:, 0]]
    e1 = pos[topo.edges[:, 1]]
    cur_len = np.linalg.norm(e1 - e0, axis=-1)
    rest_len = np.maximum(topo.rest_edge_length.astype(np.float64), 1e-8)
    edge_strain = np.abs(cur_len - rest_len) / rest_len

    # Triangle area strain
    f0 = pos[topo.faces[:, 0]]
    f1 = pos[topo.faces[:, 1]]
    f2 = pos[topo.faces[:, 2]]
    cur_area = 0.5 * np.linalg.norm(np.cross(f1 - f0, f2 - f0), axis=-1)
    rest_area = np.maximum(topo.face_area.astype(np.float64), 1e-12)
    area_strain = np.abs(cur_area - rest_area) / rest_area

    # Dihedral angles
    dihedrals = compute_dihedral_angles(pos, topo.hinges).astype(np.float64)
    panel_mask = mesh.hinge_crease_id < 0
    if np.any(panel_mask):
        panel_rms_deg = float(np.degrees(np.sqrt(np.mean(np.square(dihedrals[panel_mask])))))
    else:
        panel_rms_deg = 0.0

    crease_mask = (mesh.hinge_crease_id >= 0) & (np.abs(hinge_rest_angle) > 1e-3)
    if np.any(crease_mask):
        raw_diff = dihedrals[crease_mask] - hinge_rest_angle[crease_mask].astype(np.float64)
        wrapped = raw_diff - 2.0 * math.pi * np.round(raw_diff / (2.0 * math.pi))
        crease_err_deg = float(np.degrees(np.mean(np.abs(wrapped))))
    else:
        crease_err_deg = 0.0

    max_pen_m = 0.0
    if plane is not None:
        p_pt = np.asarray(plane.point, dtype=np.float64)
        p_n = np.asarray(plane.normal, dtype=np.float64)
        gaps = np.sum((pos - p_pt[None, :]) * p_n[None, :], axis=-1)
        max_pen_m = max(max_pen_m, float(np.max(np.maximum(plane.radius - gaps, 0.0))))
    if self_contacts is not None and self_contacts.ids.shape[0] > 0:
        sc_ids = np.asarray(self_contacts.ids, dtype=np.int32)
        sc_w = np.asarray(self_contacts.weights, dtype=np.float64)
        sep = np.sum(sc_w[:, :, None] * pos[sc_ids], axis=1)
        dists = np.linalg.norm(sep, axis=-1)
        max_pen_m = max(max_pen_m, float(np.max(np.maximum(self_contacts.radius - dists, 0.0))))

    return {
        "edge_strain_rms_pct": float(np.sqrt(np.mean(np.square(edge_strain))) * 100.0),
        "edge_strain_max_pct": float(np.max(edge_strain) * 100.0),
        "area_strain_rms_pct": float(np.sqrt(np.mean(np.square(area_strain))) * 100.0),
        "panel_flatness_rms_deg": panel_rms_deg,
        "crease_error_deg": crease_err_deg,
        "max_pen_mm": max_pen_m * 1000.0,
    }


def _run_inner_iters(
    model: LearnedOptimizer,
    pot: PaperIncrementalPotential,
    graph: MLXGraph,
    x: mx.array,
    inertial: mx.array,
    prev_x: mx.array,
    history: OptimizerHistory,
    pinned: mx.array,
    pin_idx: mx.array,
    pin_tgt: mx.array,
    sp_idx: mx.array,
    sp_tgt: mx.array,
    sp_k: float,
    rest_angles: mx.array,
    plane: ContactPlane,
    self_contacts: SelfContactBatch | None,
    num_iters: int,
    checkpoints: tuple[int, ...] = (10, 20, 30),
) -> tuple[mx.array, OptimizerHistory, dict[int, float], float, float]:
    """Run deterministic inference iterations matching `nedo-web-sim`."""
    res0 = pot.evaluate(
        x,
        inertial,
        prev_x,
        hinge_rest_angle=rest_angles,
        spring_indices=sp_idx if sp_idx.size > 0 else None,
        spring_targets=sp_tgt if sp_idx.size > 0 else None,
        spring_stiffness=sp_k,
        plane=plane,
        self_contacts=self_contacts,
    )
    mx.eval(res0.total, res0.gradient)
    energies: dict[int, float] = {0: float(res0.total)}
    free_mask = (~pinned)[:, None]
    g0 = float(mx.sqrt(mx.sum(mx.square(mx.where(free_mask, res0.gradient, 0.0)))))
    g_at_20 = g0

    cur_grad = res0.gradient
    for it in range(1, num_iters + 1):
        upd, next_h = model(cur_grad, history, pinned, graph, use_normalize_backward=False)
        x_next = x + upd
        if pin_idx.size > 0:
            x_next = x_next.at[pin_idx].add(pin_tgt - x_next[pin_idx])
        accepted_upd = x_next - x
        history = OptimizerHistory(next_h.last_gradient, accepted_upd, next_h.log_scale)
        x = x_next

        res = pot.evaluate(
            x,
            inertial,
            prev_x,
            hinge_rest_angle=rest_angles,
            spring_indices=sp_idx if sp_idx.size > 0 else None,
            spring_targets=sp_tgt if sp_idx.size > 0 else None,
            spring_stiffness=sp_k,
            plane=plane,
            self_contacts=self_contacts,
        )
        mx.eval(res.total, res.gradient, x, history.log_scale)
        cur_grad = res.gradient
        if it in checkpoints:
            energies[it] = float(res.total)
        if it == 20 or (num_iters < 20 and it == num_iters):
            g_at_20 = float(mx.sqrt(mx.sum(mx.square(mx.where(free_mask, res.gradient, 0.0)))))

    return x, history, energies, g0, g_at_20


def evaluate_scenario(
    model: LearnedOptimizer,
    sc: BenchmarkScenario,
    *,
    return_final_pos: bool = False,
) -> ScenarioMetrics | tuple[ScenarioMetrics, np.ndarray]:
    """Evaluate `model` on a single held-out scenario (single-frame 10/20/30 + 10-frame rollout)."""
    mesh = sc.mesh
    traj = sc.trajectory
    pot = PaperIncrementalPotential(mesh, dt=traj.dt, gravity=9.81)
    graph = MLXGraph.from_csr(mesh.topology.graph)
    pinned = mx.array(traj.pinned, dtype=mx.bool_)
    pin_idx = mx.array(traj.pin_indices, dtype=mx.int32)
    sp_idx = mx.array(traj.spring_indices, dtype=mx.int32)

    # --- Part A: Single-frame perturbed equilibrium convergence (10 / 20 / 30 iters) ---
    rng = np.random.default_rng(sc.seed)
    f_sf = traj.frames[sc.single_frame_index]
    base_pose = f_sf.kinematic_pose.copy()
    noise = rng.normal(0.0, sc.single_frame_noise_std, size=base_pose.shape).astype(np.float32)
    noise[traj.pinned] = 0.0
    x0_np = base_pose + noise
    # Keep slightly above floor
    x0_np[:, 1] = np.maximum(x0_np[:, 1], 0.001)
    x0_np[traj.pin_indices] = f_sf.pin_targets

    x0 = mx.array(x0_np, dtype=mx.float32)
    pin_tgt = mx.array(f_sf.pin_targets, dtype=mx.float32)
    sp_tgt = mx.array(f_sf.spring_targets, dtype=mx.float32)
    rest_ang = mx.array(f_sf.hinge_rest_angle, dtype=mx.float32)
    self_c = (
        detect_self_contact_vt_pairs(
            x0_np,
            mesh.topology.faces,
            mesh.topology.edges,
            radius=sc.self_contact_radius,
            stiffness=sc.self_contact_stiffness,
            friction=mesh.material.friction,
        )
        if sc.enable_self_contact
        else None
    )

    x_sf, _, energies, g0, g20 = _run_inner_iters(
        model,
        pot,
        graph,
        x0,
        x0,
        x0,
        model.initial_history(len(x0_np)),
        pinned,
        pin_idx,
        pin_tgt,
        sp_idx,
        sp_tgt,
        traj.spring_stiffness,
        rest_ang,
        sc.plane,
        self_c,
        num_iters=30,
        checkpoints=(10, 20, 30),
    )
    x_sf_np = np.asarray(x_sf, dtype=np.float32)
    sf_geom = compute_geometry_metrics(
        x_sf_np, mesh, f_sf.hinge_rest_angle, plane=sc.plane, self_contacts=self_c
    )

    e_init = max(energies[0], 1e-12)
    e10 = energies[10]
    e20 = energies[20]
    e30 = energies[30]

    # --- Part B: Sequential multi-frame rollout (rollout_num_frames x 20 iters) ---
    start_f = sc.rollout_start_frame
    pos_r = mx.array(traj.frames[start_f].kinematic_pose, dtype=mx.float32)
    vel_r = mx.zeros_like(pos_r)
    hist_r = model.initial_history(len(x0_np))
    damping = math.exp(-2.0 * traj.dt)
    rollout_ratios: list[float] = []
    rollout_finite = True
    last_sc: SelfContactBatch | None = None
    end_f = min(len(traj.frames), start_f + sc.rollout_num_frames)
    last_frame = traj.frames[start_f]

    for fi in range(start_f, end_f):
        fr = traj.frames[fi]
        last_frame = fr
        inert = pos_r + (traj.dt * damping) * vel_r
        pt = mx.array(fr.pin_targets, dtype=mx.float32)
        if pin_idx.size > 0:
            inert = inert.at[pin_idx].add(pt - inert[pin_idx])
        st = mx.array(fr.spring_targets, dtype=mx.float32)
        ra = mx.array(fr.hinge_rest_angle, dtype=mx.float32)
        mx.eval(inert)
        last_sc = (
            detect_self_contact_vt_pairs(
                np.asarray(inert, dtype=np.float32),
                mesh.topology.faces,
                mesh.topology.edges,
                radius=sc.self_contact_radius,
                stiffness=sc.self_contact_stiffness,
                friction=mesh.material.friction,
            )
            if sc.enable_self_contact
            else None
        )
        cand, hist_r, e_map, _, _ = _run_inner_iters(
            model,
            pot,
            graph,
            inert,
            inert,
            pos_r,
            hist_r,
            pinned,
            pin_idx,
            pt,
            sp_idx,
            st,
            traj.spring_stiffness,
            ra,
            sc.plane,
            last_sc,
            num_iters=20,
            checkpoints=(20,),
        )
        e0_r = e_map[0]
        e20_r = e_map[20]
        if not (math.isfinite(e0_r) and math.isfinite(e20_r) and bool(mx.all(mx.isfinite(cand)))):
            rollout_finite = False
            rollout_ratios.append(1e3)
            break
        if e0_r > 1e-8:
            rollout_ratios.append(max(e20_r, 1e-12) / e0_r)
        vel_r = (cand - pos_r) / traj.dt
        pos_r = cand

    pos_r_np = np.asarray(pos_r, dtype=np.float32)
    if rollout_finite and np.all(np.isfinite(pos_r_np)):
        r_geom = compute_geometry_metrics(
            pos_r_np, mesh, last_frame.hinge_rest_angle, plane=sc.plane, self_contacts=last_sc
        )
    else:
        rollout_finite = False
        r_geom = {
            "edge_strain_rms_pct": float("nan"),
            "area_strain_rms_pct": float("nan"),
            "panel_flatness_rms_deg": float("nan"),
            "crease_error_deg": float("nan"),
            "max_pen_mm": float("nan"),
        }

    metrics = ScenarioMetrics(
        name=sc.name,
        num_vertices=len(x0_np),
        tri_ke=mesh.material.tri_ke,
        panel_edge_ke=mesh.material.panel_edge_ke,
        crease_edge_ke=mesh.material.crease_edge_ke,
        e_init=e_init,
        e_10=e10,
        e_20=e20,
        e_30=e30,
        e_ratio_10=e10 / e_init if math.isfinite(e10) else float("inf"),
        e_ratio_20=e20 / e_init if math.isfinite(e20) else float("inf"),
        e_ratio_30=e30 / e_init if math.isfinite(e30) else float("inf"),
        grad_norm_init=g0,
        grad_norm_20=g20,
        grad_ratio_20=g20 / max(g0, 1e-12) if math.isfinite(g20) else float("inf"),
        edge_strain_rms_pct=sf_geom["edge_strain_rms_pct"],
        edge_strain_max_pct=sf_geom["edge_strain_max_pct"],
        area_strain_rms_pct=sf_geom["area_strain_rms_pct"],
        panel_flatness_rms_deg=sf_geom["panel_flatness_rms_deg"],
        crease_error_deg=sf_geom["crease_error_deg"],
        rollout_finite=rollout_finite,
        rollout_mean_e_ratio=float(np.exp(np.mean(np.log(np.maximum(rollout_ratios, 1e-12)))))
        if rollout_ratios
        else 1.0,
        rollout_edge_strain_rms_pct=r_geom["edge_strain_rms_pct"],
        rollout_area_strain_rms_pct=r_geom["area_strain_rms_pct"],
        rollout_panel_flatness_rms_deg=r_geom["panel_flatness_rms_deg"],
        rollout_crease_error_deg=r_geom["crease_error_deg"],
        rollout_max_pen_mm=r_geom["max_pen_mm"],
    )
    if return_final_pos:
        return metrics, x_sf_np
    return metrics


def _geomean(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return float("inf")
    return float(np.exp(np.mean(np.log(np.maximum(arr, 1e-12)))))


def _safe_nanmean(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return float(np.mean(finite)) if len(finite) > 0 else float("nan")


def evaluate_model(
    model: LearnedOptimizer,
    *,
    label: str = "model",
    suite: Sequence[BenchmarkScenario] | None = None,
) -> BenchmarkSummary:
    """Evaluate a `LearnedOptimizer` across the entire stiff-paper benchmark suite."""
    scenarios = tuple(suite) if suite is not None else build_benchmark_suite()
    results = tuple(evaluate_scenario(model, sc) for sc in scenarios)
    all_finite = all(
        r.rollout_finite and math.isfinite(r.e_ratio_20) and math.isfinite(r.e_ratio_30)
        for r in results
    )
    return BenchmarkSummary(
        label=label,
        scenarios=results,
        geomean_e_ratio_10=_geomean([r.e_ratio_10 for r in results]),
        geomean_e_ratio_20=_geomean([r.e_ratio_20 for r in results]),
        geomean_e_ratio_30=_geomean([r.e_ratio_30 for r in results]),
        geomean_grad_ratio_20=_geomean([r.grad_ratio_20 for r in results]),
        geomean_rollout_e_ratio=_geomean([r.rollout_mean_e_ratio for r in results]),
        mean_edge_strain_rms_pct=_safe_nanmean([r.rollout_edge_strain_rms_pct for r in results]),
        mean_area_strain_rms_pct=_safe_nanmean([r.rollout_area_strain_rms_pct for r in results]),
        mean_panel_flatness_deg=_safe_nanmean([r.rollout_panel_flatness_rms_deg for r in results]),
        mean_crease_error_deg=_safe_nanmean([r.rollout_crease_error_deg for r in results]),
        all_finite=all_finite,
    )


def evaluate_checkpoint(
    source: str | Path | NedwWeights,
    *,
    label: str | None = None,
    suite: Sequence[BenchmarkScenario] | None = None,
) -> BenchmarkSummary:
    """Load a `.nedw` checkpoint and evaluate it on the stiff-paper benchmark suite."""
    model = LearnedOptimizer.from_nedw(source)
    name = label or (Path(source).name if isinstance(source, (str, Path)) else "nedw")
    return evaluate_model(model, label=name, suite=suite)


def measure_fp16_quantization_delta(
    fp32_path: str | Path,
    fp16_path: str | Path,
    *,
    suite: Sequence[BenchmarkScenario] | None = None,
) -> QuantizationDelta:
    """Measure exact vertex position and energy delta between FP32 and FP16 `.nedw` exports."""
    scenarios = tuple(suite) if suite is not None else build_benchmark_suite()
    m32 = LearnedOptimizer.from_nedw(fp32_path)
    m16 = LearnedOptimizer.from_nedw(fp16_path)

    max_pos_diff = 0.0
    pos_diffs: list[float] = []
    max_rel_e = 0.0
    e20_32: list[float] = []
    e20_16: list[float] = []

    for sc in scenarios:
        r32, p32 = evaluate_scenario(m32, sc, return_final_pos=True)
        r16, p16 = evaluate_scenario(m16, sc, return_final_pos=True)
        diff = np.linalg.norm(p32.astype(np.float64) - p16.astype(np.float64), axis=-1)
        max_pos_diff = max(max_pos_diff, float(np.max(diff)))
        pos_diffs.append(float(np.mean(diff)))
        rel_e = abs(r32.e_20 - r16.e_20) / max(abs(r32.e_20), 1e-12)
        max_rel_e = max(max_rel_e, rel_e)
        e20_32.append(r32.e_ratio_20)
        e20_16.append(r16.e_ratio_20)

    return QuantizationDelta(
        max_vertex_pos_diff_m=max_pos_diff,
        mean_vertex_pos_diff_m=float(np.mean(pos_diffs)),
        max_rel_energy_diff=max_rel_e,
        fp32_geomean_e_ratio_20=_geomean(e20_32),
        fp16_geomean_e_ratio_20=_geomean(e20_16),
    )


def format_comparison_table(baseline: BenchmarkSummary, candidate: BenchmarkSummary) -> str:
    """Render a concise Markdown comparison table for baseline vs fine-tuned checkpoint."""
    lines = [
        f"### Stiff-Paper Benchmark: `{baseline.label}` vs `{candidate.label}`",
        "",
        "| Scenario | E@10 ratio (base → new) | E@20 ratio (base → new) | E@30 ratio (base → new) | Rollout stretch % | Panel flat ° | Crease err ° |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b, c in zip(baseline.scenarios, candidate.scenarios):
        lines.append(
            f"| `{b.name}` "
            f"| {b.e_ratio_10:.4f} → **{c.e_ratio_10:.4f}** "
            f"| {b.e_ratio_20:.4f} → **{c.e_ratio_20:.4f}** "
            f"| {b.e_ratio_30:.4f} → **{c.e_ratio_30:.4f}** "
            f"| {b.rollout_edge_strain_rms_pct:.3f}% → {c.rollout_edge_strain_rms_pct:.3f}% "
            f"| {b.rollout_panel_flatness_rms_deg:.2f}° → {c.rollout_panel_flatness_rms_deg:.2f}° "
            f"| {b.rollout_crease_error_deg:.2f}° → {c.rollout_crease_error_deg:.2f}° |"
        )
    lines.append(
        f"| **GEOMEAN / MEAN** "
        f"| {baseline.geomean_e_ratio_10:.4f} → **{candidate.geomean_e_ratio_10:.4f}** "
        f"| {baseline.geomean_e_ratio_20:.4f} → **{candidate.geomean_e_ratio_20:.4f}** "
        f"| {baseline.geomean_e_ratio_30:.4f} → **{candidate.geomean_e_ratio_30:.4f}** "
        f"| {baseline.mean_edge_strain_rms_pct:.3f}% → {candidate.mean_edge_strain_rms_pct:.3f}% "
        f"| {baseline.mean_panel_flatness_deg:.2f}° → {candidate.mean_panel_flatness_deg:.2f}° "
        f"| {baseline.mean_crease_error_deg:.2f}° → {candidate.mean_crease_error_deg:.2f}° |"
    )
    return "\n".join(lines)
