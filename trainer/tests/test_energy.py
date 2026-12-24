"""Finite-difference gradient checks and MLX unsupervised training smoke tests."""

from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import pytest

from nedo_paper.energy import (
    ContactPlane,
    PaperIncrementalPotential,
    detect_self_contact_vt_pairs,
)
from nedo_paper.model import LearnedOptimizer, MLXGraph
from nedo_paper.paper_mesh import (
    PaperMaterial,
    build_preset_paper_mesh,
    generate_hinged_fold_trajectory,
)
from nedo_paper.trainer import init_episode_state, unsupervised_train_step

REPO_ROOT = Path(__file__).resolve().parents[1]
STOCK_FP32 = REPO_ROOT / "assets" / "weights" / "nedo-2026-12-05.fp32.nedw"


def _central_diff_grad(energy_fn, x_np: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    grad = np.zeros_like(x_np, dtype=np.float64)
    for v in range(x_np.shape[0]):
        for c in range(3):
            xp = x_np.copy()
            xm = x_np.copy()
            xp[v, c] += eps
            xm[v, c] -= eps
            ep = float(energy_fn(mx.array(xp, dtype=mx.float32)))
            em = float(energy_fn(mx.array(xm, dtype=mx.float32)))
            grad[v, c] = (ep - em) / (2.0 * eps)
    return grad.astype(np.float32)


def test_stretching_and_bending_analytical_gradients_match_finite_diff():
    # Small high-stiffness creased sheet with non-zero plastic rest angles (including near ±pi!)
    mat = PaperMaterial(
        gsm=100.0,
        tri_ke=800.0,
        tri_ka=1600.0,
        panel_edge_ke=0.1,
        crease_edge_ke=0.002,
    )
    mesh = build_preset_paper_mesh("half_fold", nx=3, nz=4, material=mat, apply_rest_angles=True)
    pot = PaperIncrementalPotential(mesh, dt=1.0 / 300.0, gravity=9.81)

    rng = np.random.default_rng(42)
    x_np = mesh.topology.rest.copy() + rng.normal(0.0, 0.004, size=mesh.topology.rest.shape).astype(np.float32)
    x = mx.array(x_np, dtype=mx.float32)

    # 1. Membrane stretching gradient check
    _, g_stretch = pot.stretching_energy_and_grad(x)
    mx.eval(g_stretch)
    fd_stretch = _central_diff_grad(lambda p: pot.stretching_energy_and_grad(p)[0], x_np, eps=2e-4)
    np.testing.assert_allclose(np.asarray(g_stretch), fd_stretch, rtol=2e-2, atol=2e-2)

    # 2. Dihedral bending gradient check with non-zero theta_rest (including ±0.9*pi wrap)
    rest_angles = mesh.hinge_rest_angle.copy()
    crease_mask = mesh.hinge_crease_id == 0
    rest_angles[crease_mask] = math.pi * 0.85
    rest_mx = mx.array(rest_angles, dtype=mx.float32)

    _, g_bend = pot.bending_energy_and_grad(x, hinge_rest_angle=rest_mx)
    mx.eval(g_bend)
    fd_bend = _central_diff_grad(
        lambda p: pot.bending_energy_and_grad(p, hinge_rest_angle=rest_mx)[0], x_np, eps=2e-4
    )
    np.testing.assert_allclose(np.asarray(g_bend), fd_bend, rtol=2e-2, atol=5e-3)


def test_total_potential_plane_contact_springs_and_custom_vjp():
    mat = PaperMaterial(gsm=80.0, tri_ke=500.0, tri_ka=1000.0, panel_edge_ke=0.05, crease_edge_ke=5e-4)
    mesh = build_preset_paper_mesh("diagonal_origami", nx=3, nz=3, material=mat, apply_rest_angles=True)
    pot = PaperIncrementalPotential(mesh, dt=1.0 / 300.0, gravity=9.81)

    rng = np.random.default_rng(123)
    prev_np = mesh.topology.rest.copy()
    x_np = prev_np + rng.normal(0.0, 0.002, size=prev_np.shape).astype(np.float32)
    # Push a few vertices slightly below plane radius to activate contact + friction
    x_np[:, 1] -= 0.001
    inertial_np = prev_np + rng.normal(0.0, 0.001, size=prev_np.shape).astype(np.float32)

    x = mx.array(x_np, dtype=mx.float32)
    prev_x = mx.array(prev_np, dtype=mx.float32)
    inertial = mx.array(inertial_np, dtype=mx.float32)
    spring_idx = mx.array([0, 1], dtype=mx.int32)
    spring_tgt = mx.array(x_np[:2] + np.array([[0.0, 0.01, 0.0], [0.0, 0.01, 0.0]], dtype=np.float32))
    plane = ContactPlane.floor(y=0.0, radius=0.003, stiffness=1500.0, friction=0.4)

    res = pot.evaluate(
        x,
        inertial,
        prev_x,
        spring_indices=spring_idx,
        spring_targets=spring_tgt,
        spring_stiffness=80.0,
        plane=plane,
    )
    mx.eval(res.total, res.gradient)
    assert float(res.terms["plane_contact"]) > 0.0
    assert float(res.terms["plane_friction"]) > 0.0
    assert float(res.terms["springs"]) > 0.0

    # Verify custom VJP matches analytical gradient exactly (and zeros pinned vertices)
    pinned = mx.array(np.arange(len(x_np)) < 2, dtype=mx.bool_)

    def _loss_fn(p):
        return pot.loss(
            p,
            inertial,
            prev_x,
            pinned=pinned,
            spring_indices=spring_idx,
            spring_targets=spring_tgt,
            spring_stiffness=80.0,
            plane=plane,
        )

    vjp_grad = mx.grad(_loss_fn)(x)
    mx.eval(vjp_grad)
    expected = np.asarray(res.gradient).copy()
    expected[:2] = 0.0
    np.testing.assert_allclose(np.asarray(vjp_grad), expected, rtol=1e-6, atol=1e-6)


def test_self_contact_vt_detection_and_gradient():
    # Fold a half-fold sheet nearly flat (176 deg) so moving flap approaches base panel within contact radius
    mesh = build_preset_paper_mesh("half_fold", nx=4, nz=6)
    traj = generate_hinged_fold_trajectory(mesh, crease_index=0, num_steps=4, target_angle=math.pi * 0.995)
    folded = traj.frames[-1].kinematic_pose
    sc = detect_self_contact_vt_pairs(
        folded,
        mesh.topology.faces,
        mesh.topology.edges,
        radius=0.004,
        stiffness=2000.0,
        friction=0.4,
    )
    assert sc.ids.shape[0] > 0

    pot = PaperIncrementalPotential(mesh)
    x = mx.array(folded, dtype=mx.float32)
    prev_x = mx.array(folded - np.array([0.0005, 0.0, 0.0], dtype=np.float32), dtype=mx.float32)
    ec, ef, g = pot.self_contact_energy_and_grad(x, prev_x, sc)
    mx.eval(ec, ef, g)
    assert float(ec) > 0.0
    assert float(ef) >= 0.0
    assert np.all(np.isfinite(np.asarray(g)))
    assert float(np.linalg.norm(np.asarray(g))) > 0.0


def test_unsupervised_mlx_fine_tune_step_and_export_roundtrip(tmp_path: Path):
    mat = PaperMaterial(gsm=90.0, tri_ke=600.0, tri_ka=1200.0, panel_edge_ke=0.06, crease_edge_ke=5e-4)
    mesh = build_preset_paper_mesh("half_fold", nx=4, nz=6, material=mat)
    traj = generate_hinged_fold_trajectory(mesh, crease_index=0, num_steps=10, target_angle=math.pi * 0.75)
    pot = PaperIncrementalPotential(mesh, dt=traj.dt, gravity=9.81)
    graph = MLXGraph.from_csr(mesh.topology.graph)

    model = LearnedOptimizer.from_nedw(STOCK_FP32)
    optimizer = optim.AdamW(learning_rate=1e-4, weight_decay=1e-6)
    state = init_episode_state(traj, model, frame_index=5)
    plane = ContactPlane.floor(y=-0.0005, radius=0.002, stiffness=1500.0)

    losses = []
    for _ in range(5):
        state, stats = unsupervised_train_step(
            model, optimizer, pot, graph, state, traj, plane=plane
        )
        assert stats.accepted
        assert math.isfinite(stats.loss_after)
        assert math.isfinite(stats.grad_norm) and stats.grad_norm > 0.0
        losses.append(stats.loss_after)

    # Energy must strictly decrease over 5 inner NeDO + fine-tune steps
    assert losses[-1] < losses[0]

    # Export fine-tuned model to .nedw v1 bundle and verify valid reload
    manifest = model.export_bundle(tmp_path, "paper-smoke", version=1)
    assert manifest["artifacts"]["fp16"]["byteLength"] == 227_180
    assert manifest["artifacts"]["fp32"]["byteLength"] == 454_328
    reloaded = LearnedOptimizer.from_nedw(tmp_path / "paper-smoke.fp16.nedw")
    assert reloaded.param_count() == 113_574
