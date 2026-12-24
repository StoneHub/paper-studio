"""Parity tests for MLX LearnedOptimizer vs upstream PyTorch/NeDO-Web-Sim fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from nedo_paper.model import LearnedOptimizer, MLXGraph, OptimizerHistory, node_features, normalize_backward
from nedo_paper.nedw import NEDO_PARAM_COUNT, read_nedw
from nedo_paper.topology import build_csr_graph

REPO_ROOT = Path(__file__).resolve().parents[1]
STOCK_FP32 = REPO_ROOT / "assets" / "weights" / "nedo-2026-12-05.fp32.nedw"
GNN_PARITY = REPO_ROOT / "tests" / "fixtures" / "gnn-parity.json"


def test_mlx_model_matches_upstream_gnn_parity_fixture():
    fixture = json.loads(GNN_PARITY.read_text())
    model = LearnedOptimizer.from_nedw(STOCK_FP32)
    assert model.param_count() == NEDO_PARAM_COUNT

    for case in fixture["cases"]:
        num_v = case["num_vertices"]
        edges = np.asarray(case["undirected_edges"], dtype=np.int32)
        pinned = mx.array(np.asarray(case["pinned"], dtype=np.bool_))
        graph = MLXGraph.from_csr(build_csr_graph(edges, num_v))
        history = model.initial_history(num_v)

        for it_idx, it in enumerate(case["iterations"]):
            grad = mx.array(np.asarray(it["gradient"], dtype=np.float32))
            expected = it["expected"]

            features, _ = node_features(grad, history, pinned)
            normalized, direction = model.encode(features, graph)
            pooled = mx.mean(normalized, axis=0)
            update, next_history = model(grad, history, pinned, graph)
            mx.eval(features, direction, pooled, update, next_history.log_scale)

            np.testing.assert_allclose(
                np.asarray(features),
                np.asarray(expected["features"], dtype=np.float32),
                atol=1e-5,
                rtol=0.0,
                err_msg=f"features mismatch in {case['name']} iter {it_idx}",
            )
            np.testing.assert_allclose(
                np.asarray(direction),
                np.asarray(expected["direction"], dtype=np.float32),
                atol=1e-5,
                rtol=0.0,
                err_msg=f"direction mismatch in {case['name']} iter {it_idx}",
            )
            np.testing.assert_allclose(
                np.asarray(pooled),
                np.asarray(expected["pooled"], dtype=np.float32),
                atol=1e-4,
                rtol=0.0,
                err_msg=f"pooled mismatch in {case['name']} iter {it_idx}",
            )
            np.testing.assert_allclose(
                np.asarray(next_history.log_scale).reshape(3),
                np.asarray(expected["log_scale"], dtype=np.float32),
                atol=1e-5,
                rtol=0.0,
                err_msg=f"log_scale mismatch in {case['name']} iter {it_idx}",
            )
            np.testing.assert_allclose(
                np.asarray(update),
                np.asarray(expected["update"], dtype=np.float32),
                atol=1e-6,
                rtol=0.0,
                err_msg=f"update mismatch in {case['name']} iter {it_idx}",
            )

            next_upd = np.asarray(next_history.last_update, dtype=np.float32).copy()
            scale_v4 = it.get("accepted_scale_v4", 1.0)
            if scale_v4 != 1.0:
                next_upd[4] *= float(scale_v4)
            history = OptimizerHistory(
                last_gradient=mx.stop_gradient(next_history.last_gradient),
                last_update=mx.array(next_upd, dtype=mx.float32),
                log_scale=mx.stop_gradient(next_history.log_scale),
            )


def test_mlx_model_nedw_roundtrip_bit_exact():
    stock_raw = STOCK_FP32.read_bytes()
    model = LearnedOptimizer.from_nedw(read_nedw(STOCK_FP32))
    repacked = model.to_nedw_bytes(dtype="fp32", version=1)
    assert repacked == stock_raw


def test_normalize_backward_scale_invariance():
    x = mx.array([[1.0, -2.0, 0.5], [3.0, 0.0, -1.0]], dtype=mx.float32)

    def loss_fn(v, scale):
        y = normalize_backward(v)
        return mx.sum(y * (scale * mx.array([[2.0, -1.0, 4.0], [-3.0, 5.0, 0.5]], dtype=mx.float32)))

    grad_small = mx.grad(loss_fn)(x, mx.array(1e-3, dtype=mx.float32))
    grad_huge = mx.grad(loss_fn)(x, mx.array(1e6, dtype=mx.float32))
    mx.eval(grad_small, grad_huge)

    np.testing.assert_allclose(np.asarray(grad_small), np.asarray(grad_huge), rtol=1e-6, atol=1e-6)
    norm = float(np.linalg.norm(np.asarray(grad_huge)))
    assert abs(norm - 1.0) < 1e-6
