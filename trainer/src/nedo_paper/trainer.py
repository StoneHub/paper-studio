"""Unsupervised MLX NeDO fine-tuning pipeline for ultra-stiff, plastically creasing paper.

Mirrors `zhojyu/nedo/nedo/train/runner.py` & `batch.py` while adding Apple Silicon MLX
optimizations:
- Pure-functional `@mx.compile` 1-step lookahead `value_and_grad` per rolling episode
- Rolling multi-episode pool across the 70-120 gsm stiff-paper curriculum (`curriculum.py`)
- Scale-invariant gradient accumulation via `normalize_backward` + global norm clipping
- Linear-warmup cosine LR schedule with both `AdamW` and hybrid `MuonAdamW` optimizers
- Dynamic padded VT self-contact stencils (zero recompilation across frames)
- Divergence/NaN guards, periodic held-out evaluation (`evaluate.py`), and `.nedw` v1 export
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Callable, Literal

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
import numpy as np

from nedo_paper.curriculum import CurriculumConfig, EpisodeSpec, sample_curriculum_episode
from nedo_paper.energy import (
    ContactPlane,
    PaperIncrementalPotential,
    SelfContactBatch,
    detect_self_contact_vt_pairs,
)
from nedo_paper.evaluate import (
    BenchmarkScenario,
    BenchmarkSummary,
    build_benchmark_suite,
    evaluate_model,
    format_comparison_table,
    measure_fp16_quantization_delta,
)
from nedo_paper.model import (
    LearnedOptimizer,
    MLXGraph,
    OptimizerHistory,
    forward_with_params,
)
from nedo_paper.paper_mesh import HingedFoldFrame, HingedFoldTrajectory

OptimizerKind = Literal["adamw", "muon"]


@dataclass
class EpisodeState:
    """Mutable rollout state for a single hinged-fold training episode."""

    positions: mx.array           # (V, 3) previous committed positions
    velocity: mx.array            # (V, 3)
    candidate: mx.array           # (V, 3) current iterate
    inertial: mx.array            # (V, 3) implicit-Euler inertial prediction
    history: OptimizerHistory
    frame_index: int = 0
    iteration: int = 0


@dataclass(frozen=True)
class TrainStepStats:
    loss_before: float
    loss_after: float
    grad_norm: float
    accepted: bool
    log_scale_mean: float


def _tree_is_finite(tree) -> bool:
    for _, arr in tree_flatten(tree):
        if not bool(mx.all(mx.isfinite(arr))):
            return False
    return True


def _tree_l2_norm(tree) -> float:
    acc = 0.0
    for _, arr in tree_flatten(tree):
        acc += float(mx.sum(mx.square(arr)))
    return math.sqrt(acc)


def _clip_grad_tree(grads, max_norm: float) -> tuple[object, float]:
    norm = _tree_l2_norm(grads)
    if not math.isfinite(norm):
        return grads, norm
    if max_norm > 0.0 and norm > max_norm:
        scale = mx.array(max_norm / (norm + 1e-12), dtype=mx.float32)
        return tree_map(lambda g: g * scale, grads), norm
    return grads, norm


def init_episode_state(
    trajectory: HingedFoldTrajectory,
    model: LearnedOptimizer,
    *,
    frame_index: int = 0,
    use_kinematic_init: bool = False,
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> EpisodeState:
    """Initialize an `EpisodeState` at the start of a trajectory frame."""
    frame = trajectory.frames[frame_index]
    base = (frame.kinematic_pose if use_kinematic_init else trajectory.mesh.topology.rest).copy()
    if noise_std > 0.0:
        gen = rng or np.random.default_rng(0)
        noise = gen.normal(0.0, noise_std, size=base.shape).astype(np.float32)
        noise[trajectory.pinned] = 0.0
        base = base + noise
    pos = mx.array(base, dtype=mx.float32)
    vel = mx.zeros_like(pos)
    inertial = pos
    candidate = pos
    if len(trajectory.pin_indices) > 0:
        pins = mx.array(trajectory.pin_indices, dtype=mx.int32)
        targets = mx.array(frame.pin_targets, dtype=mx.float32)
        inertial = inertial.at[pins].add(targets - inertial[pins])
        candidate = candidate.at[pins].add(targets - candidate[pins])
    return EpisodeState(
        positions=pos,
        velocity=vel,
        candidate=candidate,
        inertial=inertial,
        history=model.initial_history(len(base)),
        frame_index=frame_index,
        iteration=0,
    )


def prepare_frame(
    state: EpisodeState,
    trajectory: HingedFoldTrajectory,
    frame_index: int,
    *,
    damping_rate: float = 0.0,
    reset_history: bool = False,
    initial_scale: float = 1e-4,
) -> EpisodeState:
    """Advance inertial prediction to `frame_index` while preserving (or resetting) history."""
    dt = trajectory.dt
    damping = math.exp(-damping_rate * dt) if damping_rate else 1.0
    frame = trajectory.frames[frame_index]
    inertial = state.positions + (dt * damping) * state.velocity
    if len(trajectory.pin_indices) > 0:
        pins = mx.array(trajectory.pin_indices, dtype=mx.int32)
        targets = mx.array(frame.pin_targets, dtype=mx.float32)
        inertial = inertial.at[pins].add(targets - inertial[pins])
    history = (
        OptimizerHistory.zeros(state.positions.shape[0], initial_scale=initial_scale)
        if reset_history
        else state.history.stop_gradient()
    )
    return EpisodeState(
        positions=state.positions,
        velocity=state.velocity,
        candidate=inertial,
        inertial=inertial,
        history=history,
        frame_index=frame_index,
        iteration=0,
    )


def finish_frame(state: EpisodeState, dt: float) -> EpisodeState:
    """Commit candidate positions and update velocity via backward Euler."""
    vel = (state.candidate - state.positions) / dt
    return EpisodeState(
        positions=mx.stop_gradient(state.candidate),
        velocity=mx.stop_gradient(vel),
        candidate=mx.stop_gradient(state.candidate),
        inertial=mx.stop_gradient(state.candidate),
        history=state.history.stop_gradient(),
        frame_index=state.frame_index,
        iteration=0,
    )


def unsupervised_train_step(
    model: LearnedOptimizer,
    optimizer: optim.Optimizer,
    potential: PaperIncrementalPotential,
    graph: MLXGraph,
    state: EpisodeState,
    trajectory: HingedFoldTrajectory,
    *,
    plane: ContactPlane | None = None,
    self_contacts: SelfContactBatch | None = None,
) -> tuple[EpisodeState, TrainStepStats]:
    """Run one unsupervised 1-step incremental-potential optimization update on `model`."""
    frame: HingedFoldFrame = trajectory.frames[state.frame_index]
    pinned = mx.array(trajectory.pinned, dtype=mx.bool_)
    pin_indices = mx.array(trajectory.pin_indices, dtype=mx.int32)
    pin_targets = mx.array(frame.pin_targets, dtype=mx.float32)
    spring_indices = mx.array(trajectory.spring_indices, dtype=mx.int32)
    spring_targets = mx.array(frame.spring_targets, dtype=mx.float32)
    rest_angles = mx.array(frame.hinge_rest_angle, dtype=mx.float32)

    before_res = potential.evaluate(
        state.candidate,
        state.inertial,
        state.positions,
        hinge_rest_angle=rest_angles,
        spring_indices=spring_indices,
        spring_targets=spring_targets,
        spring_stiffness=trajectory.spring_stiffness,
        plane=plane,
        self_contacts=self_contacts,
    )
    cand_grad = mx.stop_gradient(before_res.gradient)
    loss_before = float(before_res.total)

    captured: dict[str, object] = {}

    def _step_loss(net: LearnedOptimizer) -> mx.array:
        update, next_hist = net(cand_grad, state.history, pinned, graph, use_normalize_backward=True)
        proposal = state.candidate + update
        if len(trajectory.pin_indices) > 0:
            proposal = proposal.at[pin_indices].add(pin_targets - proposal[pin_indices])
        captured["proposal"] = proposal
        captured["next_hist"] = next_hist
        return potential.loss(
            proposal,
            state.inertial,
            state.positions,
            pinned=pinned,
            hinge_rest_angle=rest_angles,
            spring_indices=spring_indices,
            spring_targets=spring_targets,
            spring_stiffness=trajectory.spring_stiffness,
            plane=plane,
            self_contacts=self_contacts,
        )

    loss_and_grad = nn.value_and_grad(model, _step_loss)
    loss_after_arr, grads = loss_and_grad(model)
    proposal = captured["proposal"]
    next_hist = captured["next_hist"]
    assert isinstance(proposal, mx.array)
    assert isinstance(next_hist, OptimizerHistory)
    mx.eval(loss_after_arr, grads, proposal, next_hist.log_scale)

    loss_after = float(loss_after_arr)
    finite_ok = (
        math.isfinite(loss_after)
        and bool(mx.all(mx.isfinite(proposal)))
        and bool(mx.all(mx.isfinite(next_hist.log_scale)))
        and _tree_is_finite(grads)
    )
    if not finite_ok:
        return state, TrainStepStats(
            loss_before=loss_before,
            loss_after=loss_after,
            grad_norm=float("nan"),
            accepted=False,
            log_scale_mean=float(mx.mean(state.history.log_scale)),
        )

    grad_norm = _tree_l2_norm(grads)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state)

    accepted_update = mx.stop_gradient(proposal - state.candidate)
    accepted_history = OptimizerHistory(
        last_gradient=mx.stop_gradient(next_hist.last_gradient),
        last_update=accepted_update,
        log_scale=mx.stop_gradient(next_hist.log_scale),
    )
    next_state = EpisodeState(
        positions=state.positions,
        velocity=state.velocity,
        candidate=mx.stop_gradient(proposal),
        inertial=state.inertial,
        history=accepted_history,
        frame_index=state.frame_index,
        iteration=state.iteration + 1,
    )
    return next_state, TrainStepStats(
        loss_before=loss_before,
        loss_after=loss_after,
        grad_norm=grad_norm,
        accepted=True,
        log_scale_mean=float(mx.mean(accepted_history.log_scale)),
    )


# ---------------------------------------------------------------------------
# Phase 2: LR schedules, hybrid Muon+AdamW optimizer, compiled rolling pool
# ---------------------------------------------------------------------------


def cosine_warmup_lr(
    step: int,
    *,
    total_steps: int,
    lr_max: float,
    lr_min: float = 1e-5,
    warmup_steps: int = 100,
) -> float:
    """Linear warmup followed by cosine annealing from `lr_max` down to `lr_min`."""
    if total_steps <= 1:
        return lr_max
    if warmup_steps > 0 and step < warmup_steps:
        return lr_max * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr_min + (lr_max - lr_min) * cosine


def _newton_schulz_orthogonalize(g: mx.array, steps: int = 5) -> mx.array:
    """Quintic Newton-Schulz orthogonalization of a 2D gradient matrix (Muon)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    transposed = g.shape[0] > g.shape[1]
    x = g.T if transposed else g
    norm = mx.sqrt(mx.sum(mx.square(x))) + 1e-7
    x = x / norm
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.T if transposed else x


class MuonAdamW:
    """Hybrid Muon (hidden 2D Linear weights) + AdamW (biases, LayerNorm, thin heads) in MLX.

    Mirrors `zhojyu/nedo`'s optimizer split while preserving stable fine-tuning dynamics
    on pretrained `.nedw` weights via RMS-matched Muon step scaling.
    """

    def __init__(
        self,
        *,
        learning_rate: float = 3e-4,
        muon_lr_mult: float = 1.0,
        momentum: float = 0.95,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 1e-5,
        ns_steps: int = 5,
    ):
        self.learning_rate = float(learning_rate)
        self.muon_lr_mult = float(muon_lr_mult)
        self.momentum = float(momentum)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.ns_steps = int(ns_steps)
        self.step_count = 0
        self.state: dict[str, dict[str, mx.array]] = {}

    def _use_muon(self, key: str, param: mx.array) -> bool:
        return param.ndim == 2 and min(param.shape) >= 8 and "weight" in key

    def update(self, model: nn.Module, grads: dict) -> None:
        self.step_count += 1
        t = self.step_count
        lr_adam = self.learning_rate
        lr_muon = self.learning_rate * self.muon_lr_mult
        bc1 = 1.0 - (self.beta1**t)
        bc2 = 1.0 - (self.beta2**t)

        flat_params = dict(tree_flatten(model.trainable_parameters()))
        flat_grads = dict(tree_flatten(grads))
        updated: list[tuple[str, mx.array]] = []

        for key, param in flat_params.items():
            g = flat_grads[key]
            st = self.state.get(key)
            if self._use_muon(key, param):
                if st is None:
                    buf = g
                else:
                    buf = self.momentum * st["buf"] + g
                self.state[key] = {"buf": buf}
                # Nesterov lookahead momentum + Newton-Schulz orthogonalization
                ortho = _newton_schulz_orthogonalize(g + self.momentum * buf, steps=self.ns_steps)
                # Keep per-element update RMS matched to lr_muon across rectangular layers
                rms_scale = 0.2 * math.sqrt(float(max(1.0, param.shape[0] / param.shape[1])))
                new_p = param * (1.0 - lr_muon * self.weight_decay) - (lr_muon * rms_scale) * ortho
            else:
                if st is None:
                    m = (1.0 - self.beta1) * g
                    v = (1.0 - self.beta2) * mx.square(g)
                else:
                    m = self.beta1 * st["m"] + (1.0 - self.beta1) * g
                    v = self.beta2 * st["v"] + (1.0 - self.beta2) * mx.square(g)
                self.state[key] = {"m": m, "v": v}
                m_hat = m / bc1
                v_hat = v / bc2
                wd = self.weight_decay if param.ndim >= 2 else 0.0
                new_p = param * (1.0 - lr_adam * wd) - lr_adam * m_hat / (mx.sqrt(v_hat) + self.eps)
            updated.append((key, new_p))

        model.update(tree_unflatten(updated))

    def state_arrays(self) -> list[mx.array]:
        out: list[mx.array] = []
        for entry in self.state.values():
            out.extend(entry.values())
        return out


def _pad_self_contacts(
    batch: SelfContactBatch | None,
    capacity: int,
) -> tuple[mx.array, mx.array]:
    """Pad or truncate VT self-contact pairs to fixed `(capacity, 4)` tensors for zero-recompile MLX."""
    if capacity <= 0:
        return mx.zeros((0, 4), dtype=mx.int32), mx.zeros((0, 4), dtype=mx.float32)
    ids_np = np.zeros((capacity, 4), dtype=np.int32)
    w_np = np.zeros((capacity, 4), dtype=np.float32)
    if batch is not None and batch.ids.shape[0] > 0:
        n = min(int(batch.ids.shape[0]), capacity)
        ids_np[:n] = np.asarray(batch.ids[:n], dtype=np.int32)
        w_np[:n] = np.asarray(batch.weights[:n], dtype=np.float32)
    return mx.array(ids_np, dtype=mx.int32), mx.array(w_np, dtype=mx.float32)


class ActiveEpisode:
    """GPU-resident rolling episode with `@mx.compile`-accelerated 1-step lookahead gradient."""

    def __init__(
        self,
        spec: EpisodeSpec,
        model: LearnedOptimizer,
        *,
        rng: np.random.Generator,
        use_compile: bool = True,
        sc_capacity: int = 512,
    ):
        self.spec = spec
        self.mesh = spec.mesh
        self.trajectory = spec.trajectory
        self.potential = PaperIncrementalPotential(self.mesh, dt=self.trajectory.dt, gravity=9.81)
        self.graph = MLXGraph.from_csr(self.mesh.topology.graph)
        self.plane = spec.plane
        self.sc_capacity = sc_capacity if spec.enable_self_contact else 0

        self.pinned = mx.array(self.trajectory.pinned, dtype=mx.bool_)
        self.pin_indices = mx.array(self.trajectory.pin_indices, dtype=mx.int32)
        self.spring_indices = mx.array(self.trajectory.spring_indices, dtype=mx.int32)
        self.has_pins = len(self.trajectory.pin_indices) > 0
        self.has_springs = len(self.trajectory.spring_indices) > 0 and self.trajectory.spring_stiffness > 0.0

        self.state = init_episode_state(
            self.trajectory,
            model,
            frame_index=spec.initial_frame_index,
            use_kinematic_init=spec.use_kinematic_init,
            noise_std=spec.initial_noise_std,
            rng=rng,
        )
        self.consecutive_rejects = 0
        self.steps_taken = 0
        self.finished = False

        # Per-frame cached MLX tensors (updated only when frame_index advances)
        self._frame_pin_targets = mx.zeros((0, 3), dtype=mx.float32)
        self._frame_spring_targets = mx.zeros((0, 3), dtype=mx.float32)
        self._frame_rest_angles = mx.zeros((self.potential.num_hinges,), dtype=mx.float32)
        self._sc_ids = mx.zeros((self.sc_capacity, 4), dtype=mx.int32)
        self._sc_weights = mx.zeros((self.sc_capacity, 4), dtype=mx.float32)
        self._sync_frame_buffers()

        self._step_fn = self._build_step_fn(use_compile=use_compile)

    def _sync_frame_buffers(self) -> None:
        frame = self.trajectory.frames[self.state.frame_index]
        self._frame_pin_targets = mx.array(frame.pin_targets, dtype=mx.float32)
        self._frame_spring_targets = mx.array(frame.spring_targets, dtype=mx.float32)
        self._frame_rest_angles = mx.array(frame.hinge_rest_angle, dtype=mx.float32)
        if self.sc_capacity > 0:
            mx.eval(self.state.candidate)
            cand_np = np.asarray(self.state.candidate, dtype=np.float32)
            sc = detect_self_contact_vt_pairs(
                cand_np,
                self.mesh.topology.faces,
                self.mesh.topology.edges,
                radius=self.spec.self_contact_radius,
                stiffness=self.spec.self_contact_stiffness,
                friction=self.spec.self_contact_friction,
            )
            self._sc_ids, self._sc_weights = _pad_self_contacts(sc, self.sc_capacity)

    def _build_step_fn(self, *, use_compile: bool) -> Callable:
        pot = self.potential
        graph = self.graph
        pinned = self.pinned
        pin_idx = self.pin_indices
        has_pins = self.has_pins
        sp_idx = self.spring_indices if self.has_springs else None
        sp_k = float(self.trajectory.spring_stiffness) if self.has_springs else 0.0
        plane = self.plane
        use_sc = self.sc_capacity > 0
        sc_rad = float(self.spec.self_contact_radius)
        sc_k = float(self.spec.self_contact_stiffness)
        sc_fric = float(self.spec.self_contact_friction)

        def _make_sc(sc_ids: mx.array, sc_w: mx.array) -> SelfContactBatch | None:
            if not use_sc:
                return None
            return SelfContactBatch(
                ids=sc_ids,
                weights=sc_w,
                radius=sc_rad,
                stiffness=sc_k,
                friction=sc_fric,
            )

        @mx.custom_function
        def energy_fn(pos, inert, prev, rest_a, sp_t, sc_ids, sc_w):
            return pot.evaluate(
                pos,
                inert,
                prev,
                hinge_rest_angle=rest_a,
                spring_indices=sp_idx,
                spring_targets=sp_t if sp_idx is not None else None,
                spring_stiffness=sp_k,
                plane=plane,
                self_contacts=_make_sc(sc_ids, sc_w),
            ).total

        @energy_fn.vjp
        def energy_vjp(primals, cotangent, outputs):
            del outputs
            pos, inert, prev, rest_a, sp_t, sc_ids, sc_w = primals
            g = pot.evaluate(
                pos,
                inert,
                prev,
                hinge_rest_angle=rest_a,
                spring_indices=sp_idx,
                spring_targets=sp_t if sp_idx is not None else None,
                spring_stiffness=sp_k,
                plane=plane,
                self_contacts=_make_sc(sc_ids, sc_w),
            ).gradient
            g = mx.where(pinned[:, None], 0.0, g)
            return (cotangent * g, None, None, None, None, None, None)

        def loss_fn(params, cand, cand_grad, last_g, last_u, log_s, inert, prev, rest_a, pin_t, sp_t, sc_ids, sc_w):
            hist = OptimizerHistory(last_g, last_u, log_s)
            upd, next_h = forward_with_params(
                params, cand_grad, hist, pinned, graph, use_normalize_backward=True
            )
            prop = cand + upd
            if has_pins:
                prop = prop.at[pin_idx].add(pin_t - prop[pin_idx])
            loss = energy_fn(prop, inert, prev, rest_a, sp_t, sc_ids, sc_w)
            return loss, (prop, next_h.last_gradient, next_h.log_scale)

        vg = mx.value_and_grad(loss_fn, argnums=0)

        def _raw_step(params, cand, last_g, last_u, log_s, inert, prev, rest_a, pin_t, sp_t, sc_ids, sc_w):
            before = pot.evaluate(
                cand,
                inert,
                prev,
                hinge_rest_angle=rest_a,
                spring_indices=sp_idx,
                spring_targets=sp_t if sp_idx is not None else None,
                spring_stiffness=sp_k,
                plane=plane,
                self_contacts=_make_sc(sc_ids, sc_w),
            )
            cand_grad = mx.stop_gradient(before.gradient)
            (loss_after, (prop, next_lg, next_ls)), grads = vg(
                params, cand, cand_grad, last_g, last_u, log_s, inert, prev, rest_a, pin_t, sp_t, sc_ids, sc_w
            )
            return before.total, loss_after, prop, next_lg, next_ls, grads

        return mx.compile(_raw_step) if use_compile else _raw_step

    def compute_step(self, params: dict):
        """Run one compiled 1-step lookahead evaluation + parameter gradient for this episode."""
        s = self.state
        return self._step_fn(
            params,
            s.candidate,
            s.history.last_gradient,
            s.history.last_update,
            s.history.log_scale,
            s.inertial,
            s.positions,
            self._frame_rest_angles,
            self._frame_pin_targets,
            self._frame_spring_targets,
            self._sc_ids,
            self._sc_weights,
        )

    def advance_if_valid(
        self,
        *,
        loss_before: float,
        loss_after: float,
        proposal: mx.array,
        next_last_grad: mx.array,
        next_log_scale: mx.array,
        rng: np.random.Generator,
        history_reset_prob: float = 0.15,
        initial_scale: float = 1e-4,
    ) -> bool:
        """Accept proposal if finite & bounded, advance frame/episode state, return accepted flag."""
        finite_ok = (
            math.isfinite(loss_before)
            and math.isfinite(loss_after)
            and bool(mx.all(mx.isfinite(proposal)))
            and bool(mx.all(mx.isfinite(next_log_scale)))
        )
        max_coord = float(mx.max(mx.abs(proposal))) if finite_ok else float("inf")
        bounded_ok = max_coord < 2.5 and loss_after <= 50.0 * max(abs(loss_before), 1.0)
        if not (finite_ok and bounded_ok):
            self.consecutive_rejects += 1
            if self.consecutive_rejects >= 2 or max_coord >= 2.5:
                self.finished = True
            return False

        self.consecutive_rejects = 0
        self.steps_taken += 1
        accepted_upd = mx.stop_gradient(proposal - self.state.candidate)
        accepted_hist = OptimizerHistory(
            last_gradient=mx.stop_gradient(next_last_grad),
            last_update=accepted_upd,
            log_scale=mx.stop_gradient(next_log_scale),
        )
        self.state = EpisodeState(
            positions=self.state.positions,
            velocity=self.state.velocity,
            candidate=mx.stop_gradient(proposal),
            inertial=self.state.inertial,
            history=accepted_hist,
            frame_index=self.state.frame_index,
            iteration=self.state.iteration + 1,
        )

        if self.state.iteration >= self.spec.iters_per_frame:
            next_frame = self.state.frame_index + 1
            if next_frame >= len(self.trajectory.frames):
                self.finished = True
            else:
                committed = finish_frame(self.state, self.trajectory.dt)
                reset_h = bool(rng.random() < history_reset_prob)
                self.state = prepare_frame(
                    committed,
                    self.trajectory,
                    next_frame,
                    damping_rate=self.spec.damping_rate,
                    reset_history=reset_h,
                    initial_scale=initial_scale,
                )
                self._sync_frame_buffers()
        return True


@dataclass(frozen=True)
class TrainConfig:
    """Configuration for Phase 2 scaled Apple Silicon MLX fine-tuning."""

    init_weights: Path | None = None
    out_dir: Path = Path("outputs/paper-v1")
    stem: str = "nedo-paper-v1"
    total_steps: int = 2500
    pool_size: int = 24
    batch_size: int = 8
    optimizer: OptimizerKind = "adamw"
    lr_max: float = 6e-5
    lr_min: float = 3e-6
    warmup_steps: int = 150
    weight_decay: float = 1e-5
    muon_lr_mult: float = 1.0
    max_grad_norm: float = 2.0
    ema_decay: float = 0.995
    history_reset_prob: float = 0.25
    use_compile: bool = True
    eval_every: int = 250
    log_every: int = 100
    seed: int = 2026
    curriculum: CurriculumConfig = CurriculumConfig()


@dataclass
class TrainResult:
    """Final artifacts and before/after benchmark reports from `train_paper_optimizer`."""

    baseline_eval: BenchmarkSummary
    best_eval: BenchmarkSummary
    final_eval: BenchmarkSummary
    best_step: int
    total_steps: int
    elapsed_sec: float
    accepted_episode_steps: int
    rejected_episode_steps: int
    episodes_spawned: int
    fp32_path: Path
    fp16_path: Path
    manifest_path: Path
    metrics_path: Path
    quantization_delta: dict


def _eval_score(summary: BenchmarkSummary) -> float:
    """Lower-is-better composite validation score for checkpoint selection."""
    if not summary.all_finite:
        return float("inf")
    return (
        summary.geomean_e_ratio_20
        * math.sqrt(max(summary.geomean_rollout_e_ratio, 1e-6))
        * (1.0 + 0.05 * max(0.0, summary.mean_edge_strain_rms_pct - 0.5))
    )


def train_paper_optimizer(
    config: TrainConfig,
    *,
    benchmark_suite: tuple[BenchmarkScenario, ...] | None = None,
    verbose: bool = True,
) -> TrainResult:
    """Run full unsupervised multi-episode MLX fine-tuning and export verified `.nedw` v1 bundle."""
    rng = np.random.default_rng(config.seed)
    t_start = time.perf_counter()

    if config.init_weights is not None:
        model = LearnedOptimizer.from_nedw(config.init_weights)
        init_label = Path(config.init_weights).name
    else:
        model = LearnedOptimizer()
        init_label = "random-init"

    suite = benchmark_suite if benchmark_suite is not None else build_benchmark_suite()
    baseline_eval = evaluate_model(model, label=init_label, suite=suite)
    if verbose:
        print(
            f"[eval step=0] baseline ({init_label}): "
            f"E@10={baseline_eval.geomean_e_ratio_10:.4f} "
            f"E@20={baseline_eval.geomean_e_ratio_20:.4f} "
            f"E@30={baseline_eval.geomean_e_ratio_30:.4f} "
            f"rolloutE={baseline_eval.geomean_rollout_e_ratio:.4f} "
            f"stretch={baseline_eval.mean_edge_strain_rms_pct:.3f}% "
            f"flat={baseline_eval.mean_panel_flatness_deg:.2f}° "
            f"crease={baseline_eval.mean_crease_error_deg:.2f}°"
        )

    best_score = _eval_score(baseline_eval)
    best_eval = baseline_eval
    best_step = 0
    best_state_dict = model.export_state_dict()
    ema_enabled = config.ema_decay > 0.0 and config.total_steps >= 50
    ema_params = tree_map(lambda x: mx.array(x), model.trainable_parameters()) if ema_enabled else None
    eval_model = (
        LearnedOptimizer(
            width=model.width,
            depth=model.depth,
            initial_scale=model.initial_scale,
            input_size=model.input_size,
            vector_size=model.vector_size,
            scale_size=model.scale_size,
        )
        if ema_enabled
        else model
    )

    if config.optimizer == "muon":
        optimizer: optim.Optimizer | MuonAdamW = MuonAdamW(
            learning_rate=config.lr_max,
            muon_lr_mult=config.muon_lr_mult,
            weight_decay=config.weight_decay,
        )
    else:
        optimizer = optim.AdamW(
            learning_rate=config.lr_max,
            weight_decay=config.weight_decay,
        )

    # Spawn initial rolling episode pool
    pool: list[ActiveEpisode] = []
    episodes_spawned = 0
    for _ in range(config.pool_size):
        spec = sample_curriculum_episode(rng, config.curriculum, progress=0.0)
        pool.append(ActiveEpisode(spec, model, rng=rng, use_compile=config.use_compile))
        episodes_spawned += 1

    accepted_total = 0
    rejected_total = 0
    window_ratios: list[float] = []
    window_grad_norms: list[float] = []
    window_log_scales: list[float] = []
    history_log: list[dict] = [
        {"step": 0, "eval": baseline_eval.to_dict()["aggregate"], "score": best_score}
    ]

    for step in range(1, config.total_steps + 1):
        progress = float(step) / float(max(config.total_steps, 1))
        lr = cosine_warmup_lr(
            step - 1,
            total_steps=config.total_steps,
            lr_max=config.lr_max,
            lr_min=config.lr_min,
            warmup_steps=config.warmup_steps,
        )
        optimizer.learning_rate = lr

        # Sample minibatch of distinct pool slots
        b_size = min(config.batch_size, len(pool))
        slot_indices = rng.choice(len(pool), size=b_size, replace=False)
        params = model.trainable_parameters()

        # Enqueue all episodes in the batch lazily before a single synchronized mx.eval
        pending = []
        for slot in slot_indices:
            ep = pool[int(slot)]
            pending.append((int(slot), ep, ep.compute_step(params)))

        eval_targets = []
        for _, _, out in pending:
            eval_targets.extend(out)
        mx.eval(*eval_targets)

        acc_grads = None
        valid_count = 0
        for slot, ep, (eb_arr, ea_arr, prop, next_lg, next_ls, grads) in pending:
            eb = float(eb_arr)
            ea = float(ea_arr)
            grads_ok = _tree_is_finite(grads)
            accepted = grads_ok and ep.advance_if_valid(
                loss_before=eb,
                loss_after=ea,
                proposal=prop,
                next_last_grad=next_lg,
                next_log_scale=next_ls,
                rng=rng,
                history_reset_prob=config.history_reset_prob,
                initial_scale=model.initial_scale,
            )
            if accepted:
                accepted_total += 1
                valid_count += 1
                if eb > 1e-8:
                    window_ratios.append(max(ea, 1e-12) / eb)
                window_log_scales.append(float(mx.mean(next_ls)))
                acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)
            else:
                rejected_total += 1

            if ep.finished:
                new_spec = sample_curriculum_episode(rng, config.curriculum, progress=progress)
                pool[slot] = ActiveEpisode(new_spec, model, rng=rng, use_compile=config.use_compile)
                episodes_spawned += 1

        if valid_count > 0 and acc_grads is not None:
            inv_n = mx.array(1.0 / float(valid_count), dtype=mx.float32)
            mean_grads = tree_map(lambda g: g * inv_n, acc_grads)
            clipped_grads, gnorm = _clip_grad_tree(mean_grads, config.max_grad_norm)
            if math.isfinite(gnorm):
                window_grad_norms.append(gnorm)
                optimizer.update(model, clipped_grads)
                if ema_enabled and ema_params is not None:
                    # Ramp EMA decay from 0 -> ema_decay over early steps so EMA tracks smoothly
                    eff_decay = min(config.ema_decay, float(step + 1) / float(step + 10))
                    d_arr = mx.array(eff_decay, dtype=mx.float32)
                    one_m = mx.array(1.0 - eff_decay, dtype=mx.float32)
                    ema_params = tree_map(
                        lambda e, p: e * d_arr + p * one_m,
                        ema_params,
                        model.trainable_parameters(),
                    )
                if isinstance(optimizer, MuonAdamW):
                    to_eval = [model.parameters(), *optimizer.state_arrays()]
                else:
                    to_eval = [model.parameters(), optimizer.state]
                if ema_enabled and ema_params is not None:
                    to_eval.append(ema_params)
                mx.eval(*to_eval)

        if verbose and config.log_every > 0 and (step % config.log_every == 0 or step == config.total_steps):
            elapsed = time.perf_counter() - t_start
            med_ratio = float(np.median(window_ratios)) if window_ratios else float("nan")
            mean_gn = float(np.mean(window_grad_norms)) if window_grad_norms else float("nan")
            mean_ls = float(np.mean(window_log_scales)) if window_log_scales else float("nan")
            steps_per_sec = (accepted_total + rejected_total) / max(elapsed, 1e-6)
            print(
                f"[step {step:5d}/{config.total_steps}] lr={lr:.2e} "
                f"step_ratio_med={med_ratio:.4f} grad_norm={mean_gn:.3f} "
                f"log_scale={mean_ls:.2f} acc={accepted_total} rej={rejected_total} "
                f"ep_steps/s={steps_per_sec:.1f} ({elapsed:.1f}s)"
            )
            window_ratios.clear()
            window_grad_norms.clear()
            window_log_scales.clear()

        if config.eval_every > 0 and (step % config.eval_every == 0 or step == config.total_steps):
            if ema_enabled and ema_params is not None:
                eval_model.update(ema_params)
                ev = evaluate_model(eval_model, label=f"{config.stem}@step{step}", suite=suite)
            else:
                ev = evaluate_model(model, label=f"{config.stem}@step{step}", suite=suite)
            score = _eval_score(ev)
            history_log.append(
                {"step": step, "lr": lr, "eval": ev.to_dict()["aggregate"], "score": score}
            )
            is_best = score < best_score
            if is_best:
                best_score = score
                best_eval = ev
                best_step = step
                best_state_dict = (eval_model if ema_enabled else model).export_state_dict()
            if verbose:
                marker = " *BEST*" if is_best else ""
                print(
                    f"[eval step={step}] "
                    f"E@10={ev.geomean_e_ratio_10:.4f} "
                    f"E@20={ev.geomean_e_ratio_20:.4f} "
                    f"E@30={ev.geomean_e_ratio_30:.4f} "
                    f"rolloutE={ev.geomean_rollout_e_ratio:.4f} "
                    f"stretch={ev.mean_edge_strain_rms_pct:.3f}% "
                    f"flat={ev.mean_panel_flatness_deg:.2f}° "
                    f"crease={ev.mean_crease_error_deg:.2f}°{marker}"
                )

    if ema_enabled and ema_params is not None:
        eval_model.update(ema_params)
        final_eval = evaluate_model(eval_model, label=f"{config.stem}@final", suite=suite)
    else:
        final_eval = evaluate_model(model, label=f"{config.stem}@final", suite=suite)
    elapsed_total = time.perf_counter() - t_start

    # Restore best weights before exporting canonical .nedw v1 bundle
    model.load_state_dict(best_state_dict)
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "baseCheckpoint": init_label,
        "optimizer": config.optimizer,
        "totalSteps": config.total_steps,
        "bestStep": best_step,
        "batchSize": config.batch_size,
        "poolSize": config.pool_size,
        "lrMax": config.lr_max,
        "lrMin": config.lr_min,
        "seed": config.seed,
        "acceptedEpisodeSteps": accepted_total,
        "rejectedEpisodeSteps": rejected_total,
        "episodesSpawned": episodes_spawned,
        "elapsedSec": round(elapsed_total, 2),
        "baselineAggregate": baseline_eval.to_dict()["aggregate"],
        "bestAggregate": best_eval.to_dict()["aggregate"],
    }
    model.export_bundle(out_dir, config.stem, version=1, metadata=metadata)
    fp32_path = out_dir / f"{config.stem}.fp32.nedw"
    fp16_path = out_dir / f"{config.stem}.fp16.nedw"
    manifest_path = out_dir / f"{config.stem}.manifest.json"

    q_delta = measure_fp16_quantization_delta(fp32_path, fp16_path, suite=suite)
    q_dict = asdict(q_delta)

    # Re-embed quantization delta into manifest & write full metrics report
    manifest = json.loads(manifest_path.read_text())
    manifest["metadata"]["fp16QuantizationDelta"] = q_dict
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    metrics_path = out_dir / f"{config.stem}.metrics.json"
    metrics_payload = {
        "config": {
            "init_weights": str(config.init_weights) if config.init_weights else None,
            "stem": config.stem,
            "total_steps": config.total_steps,
            "pool_size": config.pool_size,
            "batch_size": config.batch_size,
            "optimizer": config.optimizer,
            "lr_max": config.lr_max,
            "lr_min": config.lr_min,
            "warmup_steps": config.warmup_steps,
            "weight_decay": config.weight_decay,
            "seed": config.seed,
        },
        "best_step": best_step,
        "elapsed_sec": elapsed_total,
        "accepted_episode_steps": accepted_total,
        "rejected_episode_steps": rejected_total,
        "episodes_spawned": episodes_spawned,
        "baseline": baseline_eval.to_dict(),
        "best": best_eval.to_dict(),
        "final": final_eval.to_dict(),
        "fp16_quantization_delta": q_dict,
        "eval_history": history_log,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n")

    if verbose:
        print()
        print(format_comparison_table(baseline_eval, best_eval))
        print(
            f"\nExported {fp16_path} ({fp16_path.stat().st_size} B) & "
            f"{fp32_path} ({fp32_path.stat().st_size} B) "
            f"| FP16 max pos diff = {q_delta.max_vertex_pos_diff_m:.2e} m, "
            f"max rel E diff = {q_delta.max_rel_energy_diff:.2e}"
        )

    return TrainResult(
        baseline_eval=baseline_eval,
        best_eval=best_eval,
        final_eval=final_eval,
        best_step=best_step,
        total_steps=config.total_steps,
        elapsed_sec=elapsed_total,
        accepted_episode_steps=accepted_total,
        rejected_episode_steps=rejected_total,
        episodes_spawned=episodes_spawned,
        fp32_path=fp32_path,
        fp16_path=fp16_path,
        manifest_path=manifest_path,
        metrics_path=metrics_path,
        quantization_delta=q_dict,
    )
