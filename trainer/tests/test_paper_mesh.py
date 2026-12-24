"""Tests for procedural crease-aligned A4/origami meshes and hinged-fold trajectories."""

from __future__ import annotations

import math

import numpy as np
import pytest

from nedo_paper.paper_mesh import (
    A4_HEIGHT_M,
    A4_WIDTH_M,
    ORIGAMI_SQUARE_M,
    PaperMaterial,
    build_preset_paper_mesh,
    generate_hinged_fold_trajectory,
)
from nedo_paper.topology import compute_dihedral_angles


@pytest.mark.parametrize(
    "preset",
    [
        "half_fold",
        "letter_trifold",
        "accordion_z",
        "diagonal_origami",
        "airplane_nose",
        "waterbomb",
    ],
)
def test_all_presets_have_valid_area_mass_and_aligned_creases(preset):
    mat = PaperMaterial(gsm=90.0)
    mesh = build_preset_paper_mesh(preset, nx=8, nz=10, material=mat, apply_rest_angles=True)

    expected_area = (
        ORIGAMI_SQUARE_M * ORIGAMI_SQUARE_M
        if preset in ("diagonal_origami", "waterbomb")
        else A4_WIDTH_M * A4_HEIGHT_M
    )
    assert float(np.sum(mesh.topology.face_area)) == pytest.approx(expected_area, rel=1e-4)
    assert float(np.sum(mesh.vertex_mass)) == pytest.approx(expected_area * mat.density, rel=1e-4)

    # Every crease must have interior aligned hinges and lower stiffness than panels
    for c_idx in range(len(mesh.creases)):
        c_mask = mesh.hinge_crease_id == c_idx
        assert int(np.sum(c_mask)) >= 4, f"Crease {c_idx} in {preset} has too few aligned hinges"
        assert np.all(mesh.hinge_edge_ke[c_mask] < mat.panel_edge_ke)
        assert np.all(np.abs(mesh.hinge_rest_angle[c_mask]) > 0.1)

    # Panel hinges remain stiff with zero rest angle
    p_mask = mesh.hinge_crease_id == -1
    assert np.all(mesh.hinge_edge_ke[p_mask] == pytest.approx(mat.panel_edge_ke))
    assert np.all(mesh.hinge_rest_angle[p_mask] == 0.0)


def test_diagonal_crease_edge_coverage_is_exact():
    mesh = build_preset_paper_mesh("diagonal_origami", nx=8, nz=8)
    crease_mask = mesh.hinge_crease_id == 0
    total_crease_len = float(np.sum(mesh.topology.hinge_rest_length[crease_mask]))
    expected_diag = math.sqrt(2.0) * ORIGAMI_SQUARE_M
    assert total_crease_len == pytest.approx(expected_diag, rel=1e-4)


def test_hinged_fold_trajectory_and_dihedral_sign_consistency():
    mesh = build_preset_paper_mesh("half_fold", nx=8, nz=10)
    traj = generate_hinged_fold_trajectory(mesh, crease_index=0, num_steps=20, target_angle=math.pi * 0.75)

    assert len(traj.frames) == 20
    assert len(traj.pin_indices) > 0
    assert len(traj.spring_indices) > 0
    assert not np.any(traj.pinned[traj.spring_indices])

    # Frame 0 is flat; final frame matches exact target fold angle along all crease hinges
    f0 = traj.frames[0]
    f_last = traj.frames[-1]
    assert f0.fold_angle == pytest.approx(0.0)
    assert f_last.fold_angle == pytest.approx(math.pi * 0.75)

    crease_mask = mesh.hinge_crease_id == 0
    dihedrals = compute_dihedral_angles(f_last.kinematic_pose, mesh.topology.hinges)
    # Panel hinges must stay completely flat (~0 rad) under rigid fold
    np.testing.assert_allclose(dihedrals[~crease_mask], 0.0, atol=1e-5)
    # Crease hinges must all have identical magnitude and SAME sign as calibrated plastic theta_rest!
    crease_angles = dihedrals[crease_mask]
    np.testing.assert_allclose(np.abs(crease_angles), math.pi * 0.75, atol=1e-4)
    rest_angles = f_last.hinge_rest_angle[crease_mask]
    assert np.all(np.sign(crease_angles) == np.sign(rest_angles))
    assert np.all(np.abs(rest_angles) > 1.0)
