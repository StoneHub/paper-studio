"""Exact MLX implementation of NeDO's `LearnedOptimizer(width=96, depth=1)`.

Mirrors `zhojyu/nedo/nedo/nn/network.py` and `scottstts/NeDO-Web-Sim/src/core/cpu/nnRef.ts`:
- 113,574 parameters in exact canonical `.nedw` v1 order
- Overflow-safe peak-scaled `free_rms` + `soft_clip(x) = 10 * tanh(x / 10)`
- Exact `LayerNorm(eps=1e-5)`, `SiLU`, exact `GELU(0.5 * x * (1 + erf(x / sqrt(2))))`
- Undirected + self-loop CSR `neighbor_mean` message passing on Metal GPU
- Exact `normalize_backward` custom VJP for scale-invariant training across stiff regimes
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from nedo_paper.nedw import (
    NEDO_DEPTH,
    NEDO_INPUT_SIZE,
    NEDO_LAYER_NORM_EPS,
    NEDO_MIN_LOG_SCALE,
    NEDO_SCALE_SIZE,
    NEDO_VECTOR_SIZE,
    NEDO_WIDTH,
    NedwWeights,
    canonical_tensor_specs,
    export_nedw_bundle,
    read_nedw,
    serialize_nedw_bytes,
)
from nedo_paper.topology import CSRGraph

F32_TINY = float(np.finfo(np.float32).tiny)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def soft_clip(value: mx.array) -> mx.array:
    return 10.0 * mx.tanh(value * 0.1)


def exact_gelu(x: mx.array) -> mx.array:
    """Exact Gaussian Error Linear Unit matching PyTorch `nn.GELU(approximate='none')`."""
    return 0.5 * x * (1.0 + mx.erf(x * _INV_SQRT2))


def free_rms(value: mx.array, pinned: mx.array) -> mx.array:
    """Overflow-safe RMS over unpinned vertices.

    value: (V, 3), pinned: (V,) bool -> scalar array of shape (1, 1).
    """
    peak = mx.max(mx.abs(value))
    safe_peak = mx.where(peak > 0.0, peak, mx.array(1.0, dtype=value.dtype))
    scaled = value / safe_peak
    free_count = mx.maximum(mx.sum((~pinned).astype(value.dtype)) * value.shape[-1], mx.array(1.0, dtype=value.dtype))
    mean_sq = mx.sum(mx.square(scaled)) / free_count
    rms = peak * mx.sqrt(mx.maximum(mean_sq, F32_TINY))
    return mx.maximum(rms, F32_TINY).reshape(1, 1)


@mx.custom_function
def normalize_backward(value: mx.array) -> mx.array:
    """Identity forward; normalizes incoming gradient to unit L2 norm in backward.

    Exact MLX mirror of `zhojyu/nedo/nedo/nn/network.py:NormalizeBackward`.
    Critical for training stability when stiffness spans 6+ orders of magnitude.
    """
    return value


@normalize_backward.vjp
def _normalize_backward_vjp(primals, cotangent, outputs):
    del primals, outputs
    g = cotangent
    peak = mx.max(mx.abs(g))
    safe_peak = mx.where(peak > 0.0, peak, mx.array(1.0, dtype=g.dtype))
    scaled = g / safe_peak
    norm = mx.sqrt(mx.sum(mx.square(scaled)))
    safe_norm = mx.where(norm > 0.0, norm, mx.array(1.0, dtype=g.dtype))
    return (scaled / safe_norm,)


@dataclass(frozen=True)
class OptimizerHistory:
    """Per-iteration optimizer state carried across NeDO inner iterations."""

    last_gradient: mx.array  # (V, 3) float32
    last_update: mx.array    # (V, 3) float32
    log_scale: mx.array      # (1, 3) float32

    @classmethod
    def zeros(cls, num_vertices: int, initial_scale: float = 1e-4) -> "OptimizerHistory":
        return cls(
            last_gradient=mx.zeros((num_vertices, 3), dtype=mx.float32),
            last_update=mx.zeros((num_vertices, 3), dtype=mx.float32),
            log_scale=mx.full((1, 3), math.log(initial_scale), dtype=mx.float32),
        )

    def stop_gradient(self) -> "OptimizerHistory":
        return OptimizerHistory(
            last_gradient=mx.stop_gradient(self.last_gradient),
            last_update=mx.stop_gradient(self.last_update),
            log_scale=mx.stop_gradient(self.log_scale),
        )


@dataclass(frozen=True)
class MLXGraph:
    """Device-resident edge lists for vectorized Metal GPU neighbor mean aggregation."""

    num_vertices: int
    src_indices: mx.array  # (E_dir,) int32
    dst_indices: mx.array  # (E_dir,) int32
    inv_degree: mx.array   # (V, 1) float32

    @classmethod
    def from_csr(cls, csr: CSRGraph) -> "MLXGraph":
        return cls(
            num_vertices=csr.num_vertices,
            src_indices=mx.array(csr.col_indices, dtype=mx.int32),
            dst_indices=mx.array(csr.dst_indices, dtype=mx.int32),
            inv_degree=mx.array(csr.inv_degree, dtype=mx.float32),
        )

    def neighbor_mean(self, values: mx.array) -> mx.array:
        """Mean over each vertex's CSR neighborhood (including self-loop)."""
        gathered = values[self.src_indices]
        summed = mx.zeros_like(values).at[self.dst_indices].add(gathered)
        return summed * self.inv_degree


def node_features(
    gradient: mx.array,
    history: OptimizerHistory,
    pinned: mx.array,
) -> tuple[mx.array, mx.array]:
    """Compute 9-channel normalized vertex features and masked raw gradient."""
    mask = pinned[:, None]
    raw_gradient = mx.where(mask, 0.0, mx.stop_gradient(gradient))
    grad_rms = free_rms(raw_gradient, pinned)
    update_scale = mx.maximum(mx.exp(history.log_scale), F32_TINY)
    last_grad = mx.where(mask, 0.0, history.last_gradient)
    last_upd = mx.where(mask, 0.0, history.last_update)
    features = mx.concatenate(
        [
            soft_clip(raw_gradient / grad_rms),
            soft_clip(last_grad / grad_rms),
            soft_clip(last_upd / update_scale),
        ],
        axis=-1,
    )
    return features, raw_gradient


def _linear_pure(x: mx.array, layer_params: dict[str, mx.array]) -> mx.array:
    return mx.addmm(layer_params["bias"], x, layer_params["weight"].T)


def _layernorm_pure(x: mx.array, layer_params: dict[str, mx.array]) -> mx.array:
    return mx.fast.layer_norm(x, layer_params["weight"], layer_params["bias"], NEDO_LAYER_NORM_EPS)


def forward_with_params(
    params: dict,
    gradient: mx.array,
    history: OptimizerHistory,
    pinned: mx.array,
    graph: MLXGraph,
    *,
    use_normalize_backward: bool = True,
) -> tuple[mx.array, OptimizerHistory]:
    """Pure-functional `LearnedOptimizer` forward pass for side-effect-free `mx.compile`.

    Takes `params = model.trainable_parameters()` and matches `LearnedOptimizer.__call__`
    to machine FP32 precision (< 1e-8) without mutating any `nn.Module` state.
    """
    features, raw_gradient = node_features(gradient, history, pinned)
    h = _linear_pure(nn.silu(_linear_pure(features, params["enc0"])), params["enc2"])

    b0 = params["block0"]
    mean = graph.neighbor_mean(_layernorm_pure(h, b0["norm1"]))
    h = h + _linear_pure(mean, b0["projection"])
    h = h + _linear_pure(
        exact_gelu(_linear_pure(_layernorm_pure(h, b0["norm2"]), b0["mlp0"])),
        b0["mlp2"],
    )

    normalized = _layernorm_pure(h, params["output_norm"])
    direction = mx.tanh(_linear_pure(nn.silu(_linear_pure(normalized, params["dir0"])), params["dir2"]))
    if use_normalize_backward:
        direction = normalize_backward(direction)

    pooled = mx.mean(normalized, axis=0, keepdims=True)
    raw_scale = _linear_pure(nn.silu(_linear_pure(pooled, params["scale0"])), params["scale2"])
    controller = 2.0 * mx.tanh(raw_scale * 0.5) - 1.0
    if use_normalize_backward:
        controller = normalize_backward(controller)

    next_log_scale = mx.maximum(history.log_scale + controller, NEDO_MIN_LOG_SCALE)
    update = mx.exp(next_log_scale) * direction
    return update, OptimizerHistory(raw_gradient, update, next_log_scale)


class MeanGraphBlock(nn.Module):
    """Single NeDO MeanGraphBlock: LayerNorm -> neighbor_mean -> Linear + res -> LayerNorm -> MLP + res."""

    def __init__(self, width: int = NEDO_WIDTH):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=NEDO_LAYER_NORM_EPS)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width, eps=NEDO_LAYER_NORM_EPS)
        self.mlp0 = nn.Linear(width, 4 * width)
        self.mlp2 = nn.Linear(4 * width, width)

    def __call__(self, x: mx.array, graph: MLXGraph) -> mx.array:
        mean = graph.neighbor_mean(self.norm1(x))
        x = x + self.projection(mean)
        h = exact_gelu(self.mlp0(self.norm2(x)))
        return x + self.mlp2(h)


class LearnedOptimizer(nn.Module):
    """MLX implementation of NeDO's `LearnedOptimizer(width=96, depth=1)` (113,574 params)."""

    def __init__(
        self,
        width: int = NEDO_WIDTH,
        depth: int = NEDO_DEPTH,
        initial_scale: float = 1e-4,
        input_size: int = NEDO_INPUT_SIZE,
        vector_size: int = NEDO_VECTOR_SIZE,
        scale_size: int = NEDO_SCALE_SIZE,
    ):
        super().__init__()
        if depth != 1:
            raise ValueError(f"Only depth=1 is supported by .nedw v1/v2 (got depth={depth})")
        self.width = width
        self.depth = depth
        self.initial_scale = initial_scale
        self.input_size = input_size
        self.vector_size = vector_size
        self.scale_size = scale_size

        self.enc0 = nn.Linear(input_size, width)
        self.enc2 = nn.Linear(width, width)
        self.block0 = MeanGraphBlock(width)
        self.output_norm = nn.LayerNorm(width, eps=NEDO_LAYER_NORM_EPS)
        self.dir0 = nn.Linear(width, width)
        self.dir2 = nn.Linear(width, vector_size)
        self.scale0 = nn.Linear(width, width)
        self.scale2 = nn.Linear(width, scale_size)

        # Match upstream zero/log(3) initialization for training from scratch
        self.dir2.weight = mx.zeros_like(self.dir2.weight)
        self.dir2.bias = mx.zeros_like(self.dir2.bias)
        self.scale2.weight = mx.zeros_like(self.scale2.weight)
        self.scale2.bias = mx.full(self.scale2.bias.shape, math.log(3.0), dtype=mx.float32)

    def encode(self, features: mx.array, graph: MLXGraph) -> tuple[mx.array, mx.array]:
        h = self.enc2(nn.silu(self.enc0(features)))
        h = self.block0(h, graph)
        normalized = self.output_norm(h)
        direction = mx.tanh(self.dir2(nn.silu(self.dir0(normalized))))
        return normalized, direction

    def scale_controller(self, pooled: mx.array) -> mx.array:
        raw = self.scale2(nn.silu(self.scale0(pooled)))
        return 2.0 * mx.tanh(raw * 0.5) - 1.0

    def __call__(
        self,
        gradient: mx.array,
        history: OptimizerHistory,
        pinned: mx.array,
        graph: MLXGraph,
        *,
        use_normalize_backward: bool = True,
    ) -> tuple[mx.array, OptimizerHistory]:
        features, raw_gradient = node_features(gradient, history, pinned)
        normalized, direction = self.encode(features, graph)
        if use_normalize_backward:
            direction = normalize_backward(direction)
        pooled = mx.mean(normalized, axis=0, keepdims=True)
        controller = self.scale_controller(pooled)
        if use_normalize_backward:
            controller = normalize_backward(controller)
        next_log_scale = mx.maximum(history.log_scale + controller, NEDO_MIN_LOG_SCALE)
        update = mx.exp(next_log_scale) * direction
        return update, OptimizerHistory(raw_gradient, update, next_log_scale)

    def initial_history(self, num_vertices: int) -> OptimizerHistory:
        return OptimizerHistory.zeros(num_vertices, self.initial_scale)

    def _canonical_module_map(self) -> dict[str, tuple[nn.Module, str]]:
        return {
            "input_encoder.0.weight": (self.enc0, "weight"),
            "input_encoder.0.bias": (self.enc0, "bias"),
            "input_encoder.2.weight": (self.enc2, "weight"),
            "input_encoder.2.bias": (self.enc2, "bias"),
            "blocks.0.norm1.weight": (self.block0.norm1, "weight"),
            "blocks.0.norm1.bias": (self.block0.norm1, "bias"),
            "blocks.0.projection.weight": (self.block0.projection, "weight"),
            "blocks.0.projection.bias": (self.block0.projection, "bias"),
            "blocks.0.norm2.weight": (self.block0.norm2, "weight"),
            "blocks.0.norm2.bias": (self.block0.norm2, "bias"),
            "blocks.0.mlp.0.weight": (self.block0.mlp0, "weight"),
            "blocks.0.mlp.0.bias": (self.block0.mlp0, "bias"),
            "blocks.0.mlp.2.weight": (self.block0.mlp2, "weight"),
            "blocks.0.mlp.2.bias": (self.block0.mlp2, "bias"),
            "output_norm.weight": (self.output_norm, "weight"),
            "output_norm.bias": (self.output_norm, "bias"),
            "direction_head.0.weight": (self.dir0, "weight"),
            "direction_head.0.bias": (self.dir0, "bias"),
            "direction_head.2.weight": (self.dir2, "weight"),
            "direction_head.2.bias": (self.dir2, "bias"),
            "scale_head.0.weight": (self.scale0, "weight"),
            "scale_head.0.bias": (self.scale0, "bias"),
            "scale_head.2.weight": (self.scale2, "weight"),
            "scale_head.2.bias": (self.scale2, "bias"),
        }

    def export_state_dict(self) -> dict[str, np.ndarray]:
        """Extract canonical PyTorch/NEDW float32 numpy state_dict."""
        mapping = self._canonical_module_map()
        specs = canonical_tensor_specs(
            self.input_size, self.width, self.vector_size, self.scale_size
        )
        out: dict[str, np.ndarray] = {}
        for spec in specs:
            mod, attr = mapping[spec.name]
            val = getattr(mod, attr)
            mx.eval(val)
            arr = np.asarray(val, dtype=np.float32)
            assert tuple(arr.shape) == spec.shape, f"{spec.name}: {arr.shape} != {spec.shape}"
            out[spec.name] = arr.copy()
        return out

    def load_state_dict(self, state_dict: dict[str, np.ndarray]) -> None:
        """Load canonical PyTorch/NEDW numpy tensors into this MLX model."""
        mapping = self._canonical_module_map()
        specs = canonical_tensor_specs(
            self.input_size, self.width, self.vector_size, self.scale_size
        )
        for spec in specs:
            arr = np.asarray(state_dict[spec.name], dtype=np.float32)
            if tuple(arr.shape) != spec.shape:
                raise ValueError(f"Shape mismatch for {spec.name}: {arr.shape} != {spec.shape}")
            mod, attr = mapping[spec.name]
            setattr(mod, attr, mx.array(arr, dtype=mx.float32))

    @classmethod
    def from_nedw(cls, source: str | Path | NedwWeights) -> "LearnedOptimizer":
        """Instantiate and load weights from a `.nedw` file or `NedwWeights`."""
        parsed = source if isinstance(source, NedwWeights) else read_nedw(source)
        model = cls(
            width=parsed.width,
            depth=parsed.depth,
            initial_scale=parsed.initial_scale,
            input_size=parsed.input_size,
            vector_size=parsed.vector_size,
            scale_size=parsed.scale_size,
        )
        model.load_state_dict(parsed.to_state_dict())
        return model

    def to_nedw_bytes(self, *, dtype: str = "fp16", version: int = 1) -> bytes:
        return serialize_nedw_bytes(
            self.export_state_dict(),
            dtype=dtype,  # type: ignore[arg-type]
            version=version,
            width=self.width,
            depth=self.depth,
            input_size=self.input_size,
            vector_size=self.vector_size,
            scale_size=self.scale_size,
            initial_scale=self.initial_scale,
        )

    def export_bundle(self, out_dir: str | Path, stem: str, *, version: int = 1, metadata: dict | None = None) -> dict:
        return export_nedw_bundle(
            self.export_state_dict(),
            out_dir,
            stem,
            version=version,
            width=self.width,
            depth=self.depth,
            input_size=self.input_size,
            vector_size=self.vector_size,
            scale_size=self.scale_size,
            initial_scale=self.initial_scale,
            metadata=metadata,
        )

    def param_count(self) -> int:
        return sum(arr.size for arr in self.export_state_dict().values())
