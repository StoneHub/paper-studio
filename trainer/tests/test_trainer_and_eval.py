"""Tests for Phase 2 curriculum, compiled rolling-pool trainer, MuonAdamW, and evaluation suite."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from nedo_paper.cli import eval_main, train_main
from nedo_paper.curriculum import (
    ALL_PRESETS,
    CurriculumConfig,
    sample_curriculum_episode,
)
from nedo_paper.evaluate import (
    build_benchmark_suite,
    evaluate_checkpoint,
    measure_fp16_quantization_delta,
)
from nedo_paper.model import LearnedOptimizer, MLXGraph, forward_with_params
from nedo_paper.nedw import read_nedw
from nedo_paper.paper_mesh import build_preset_paper_mesh
from nedo_paper.trainer import (
    ActiveEpisode,
    MuonAdamW,
    TrainConfig,
    cosine_warmup_lr,
    train_paper_optimizer,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STOCK_FP32 = REPO_ROOT / "assets" / "weights" / "nedo-2026-12-05.fp32.nedw"
STOCK_FP16 = REPO_ROOT / "assets" / "weights" / "nedo-2026-12-05.fp16.nedw"


def test_forward_with_params_matches_module_call():
    model = LearnedOptimizer.from_nedw(STOCK_FP32)
    mesh = build_preset_paper_mesh("half_fold", nx=4, nz=5)
    graph = MLXGraph.from_csr(mesh.topology.graph)
    num_v = len(mesh.topology.rest)
    rng = np.random.default_rng(7)
    grad = mx.array(rng.normal(0.0, 2.0, size=(num_v, 3)).astype(np.float32))
    pinned = mx.array(np.arange(num_v) < 5, dtype=mx.bool_)
    hist = model.initial_history(num_v)

    u_mod, h_mod = model(grad, hist, pinned, graph, use_normalize_backward=False)
    u_pure, h_pure = forward_with_params(
        model.trainable_parameters(), grad, hist, pinned, graph, use_normalize_backward=False
    )
    mx.eval(u_mod, u_pure, h_mod.log_scale, h_pure.log_scale)
    np.testing.assert_allclose(np.asarray(u_pure), np.asarray(u_mod), rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(h_pure.log_scale), np.asarray(h_mod.log_scale), rtol=0.0, atol=2e-6)


def test_curriculum_covers_all_presets_archetypes_and_stiff_bounds():
    rng = np.random.default_rng(1234)
    cfg = CurriculumConfig()
    seen_presets = set()
    seen_archetypes = set()
    max_tri_ke = 0.0
    max_tri_ka = 0.0
    saw_self_contact = False

    for i in range(60):
        spec = sample_curriculum_episode(rng, cfg, progress=min(1.0, i / 20.0))
        seen_presets.add(spec.preset_name)
        seen_archetypes.add(spec.archetype)
        mat = spec.mesh.material
        assert cfg.gsm_range[0] <= mat.gsm <= cfg.gsm_range[1]
        assert cfg.tri_ke_range[0] * 0.99 <= mat.tri_ke <= cfg.tri_ke_range[1] * 1.01
        assert cfg.tri_ka_range[0] * 0.99 <= mat.tri_ka <= cfg.tri_ka_range[1] * 1.01
        max_tri_ke = max(max_tri_ke, mat.tri_ke)
        max_tri_ka = max(max_tri_ka, mat.tri_ka)
        saw_self_contact = saw_self_contact or spec.enable_self_contact
        assert len(spec.trajectory.frames) >= 2
        assert len(spec.mesh.topology.rest) >= 20

    assert set(ALL_PRESETS).issubset(seen_presets)
    assert seen_archetypes == {
        "hinged_fold",
        "multi_crease_fold",
        "plastic_relaxation",
        "deep_stack_contact",
        "cold_start_disturbed",
    }
    assert max_tri_ke > 2500.0
    assert max_tri_ka > 4000.0
    assert saw_self_contact


def test_cosine_warmup_lr_schedule():
    assert cosine_warmup_lr(0, total_steps=100, lr_max=1e-3, lr_min=1e-5, warmup_steps=10) == 1e-4
    assert abs(cosine_warmup_lr(9, total_steps=100, lr_max=1e-3, lr_min=1e-5, warmup_steps=10) - 1e-3) < 1e-12
    mid = cosine_warmup_lr(55, total_steps=100, lr_max=1e-3, lr_min=1e-5, warmup_steps=10)
    assert 1e-5 < mid < 1e-3
    end = cosine_warmup_lr(100, total_steps=100, lr_max=1e-3, lr_min=1e-5, warmup_steps=10)
    assert abs(end - 1e-5) < 1e-12


def test_muon_adamw_updates_all_parameters_finitely():
    model = LearnedOptimizer.from_nedw(STOCK_FP32)
    opt = MuonAdamW(learning_rate=2e-4, muon_lr_mult=3.0)
    before = model.export_state_dict()
    grads = {}
    rng = np.random.default_rng(99)

    def _rand_like(arr):
        return mx.array(rng.normal(0.0, 0.05, size=arr.shape).astype(np.float32))

    from mlx.utils import tree_map

    grads = tree_map(_rand_like, model.trainable_parameters())
    opt.update(model, grads)
    mx.eval(model.parameters(), *opt.state_arrays())
    after = model.export_state_dict()

    for name in before:
        assert np.all(np.isfinite(after[name]))
        assert float(np.max(np.abs(after[name] - before[name]))) > 0.0


def test_active_episode_compiled_step_with_and_without_self_contact():
    model = LearnedOptimizer.from_nedw(STOCK_FP32)
    rng = np.random.default_rng(55)
    cfg = CurriculumConfig(a4_resolutions=((4, 6),), square_resolutions=((4, 4),))

    found_sc = False
    found_plain = False
    for _ in range(30):
        spec = sample_curriculum_episode(rng, cfg, progress=1.0)
        if spec.enable_self_contact and not found_sc:
            ep = ActiveEpisode(spec, model, rng=rng, use_compile=True)
            eb, ea, prop, nlg, nls, grads = ep.compute_step(model.trainable_parameters())
            mx.eval(eb, ea, prop, nlg, nls, grads)
            assert np.isfinite(float(eb)) and np.isfinite(float(ea))
            assert ep.advance_if_valid(
                loss_before=float(eb),
                loss_after=float(ea),
                proposal=prop,
                next_last_grad=nlg,
                next_log_scale=nls,
                rng=rng,
            )
            found_sc = True
        elif not spec.enable_self_contact and not found_plain:
            ep = ActiveEpisode(spec, model, rng=rng, use_compile=True)
            eb, ea, prop, nlg, nls, grads = ep.compute_step(model.trainable_parameters())
            mx.eval(eb, ea, prop, nlg, nls, grads)
            assert np.isfinite(float(eb)) and np.isfinite(float(ea))
            found_plain = True
        if found_sc and found_plain:
            break
    assert found_sc and found_plain


def test_mini_training_run_and_cli_eval_roundtrip(tmp_path: Path):
    mini_suite = build_benchmark_suite()[:2]
    cfg = TrainConfig(
        init_weights=STOCK_FP32,
        out_dir=tmp_path / "run",
        stem="mini-paper",
        total_steps=6,
        pool_size=3,
        batch_size=2,
        optimizer="muon",
        lr_max=2e-4,
        lr_min=5e-5,
        warmup_steps=2,
        eval_every=6,
        log_every=0,
        seed=77,
        curriculum=CurriculumConfig(
            a4_resolutions=((4, 6),),
            square_resolutions=((4, 4),),
            iters_per_frame_range=(4, 6),
            num_frames_range=(6, 8),
        ),
    )
    res = train_paper_optimizer(cfg, benchmark_suite=mini_suite, verbose=False)
    assert res.accepted_episode_steps >= 6
    assert res.fp16_path.stat().st_size == 227_180
    assert res.fp32_path.stat().st_size == 454_328
    assert res.manifest_path.exists()
    assert res.metrics_path.exists()

    parsed = read_nedw(res.fp16_path)
    assert parsed.param_count == 113_574

    # Verify CLI eval entrypoint runs cleanly and writes JSON
    json_out = tmp_path / "eval.json"
    rc = eval_main([str(STOCK_FP32), str(res.fp32_path), "--compare-fp16", str(res.fp16_path), "--json-out", str(json_out)])
    assert rc == 0
    report = json.loads(json_out.read_text())
    assert len(report["checkpoints"]) == 2
    assert "fp16_quantization_delta" in report

    # Verify stock FP32 vs FP16 quantization helper directly
    qd = measure_fp16_quantization_delta(STOCK_FP32, STOCK_FP16, suite=mini_suite)
    assert np.isfinite(qd.max_vertex_pos_diff_m)
    assert qd.max_vertex_pos_diff_m < 1e-3
