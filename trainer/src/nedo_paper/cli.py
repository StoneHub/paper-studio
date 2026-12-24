"""CLI entrypoints for unsupervised MLX NeDO paper fine-tuning and evaluation."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence

from nedo_paper.evaluate import (
    build_benchmark_suite,
    evaluate_checkpoint,
    format_comparison_table,
    measure_fp16_quantization_delta,
)
from nedo_paper.trainer import TrainConfig, train_paper_optimizer

DEFAULT_STOCK_WEIGHTS = Path("assets/weights/nedo-2026-12-05.fp32.nedw")


def train_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nedo-paper-train",
        description="Unsupervised Apple Silicon (MLX) NeDO fine-tuning for ultra-stiff paper.",
    )
    parser.add_argument(
        "--init-weights",
        type=Path,
        default=DEFAULT_STOCK_WEIGHTS,
        help="Path to starting `.nedw` checkpoint (use 'none' for random init).",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/paper-v1"))
    parser.add_argument("--stem", type=str, default="nedo-paper-v1")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--pool-size", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--lr-min", type=float, default=3e-6)
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--muon-lr-mult", type=float, default=1.0)
    parser.add_argument("--max-grad-norm", type=float, default=2.0)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    init_weights: Path | None = None if str(args.init_weights).lower() == "none" else args.init_weights
    cfg = TrainConfig(
        init_weights=init_weights,
        out_dir=args.out_dir,
        stem=args.stem,
        total_steps=args.steps,
        pool_size=args.pool_size,
        batch_size=args.batch_size,
        optimizer=args.optimizer,
        lr_max=args.lr,
        lr_min=args.lr_min,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        muon_lr_mult=args.muon_lr_mult,
        max_grad_norm=args.max_grad_norm,
        ema_decay=args.ema_decay,
        use_compile=not args.no_compile,
        eval_every=args.eval_every,
        log_every=args.log_every,
        seed=args.seed,
    )
    train_paper_optimizer(cfg, verbose=not args.quiet)
    return 0


def eval_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nedo-paper-eval",
        description="Evaluate `.nedw` checkpoints on the held-out stiff-paper benchmark suite.",
    )
    parser.add_argument("checkpoints", nargs="+", type=Path, help="One or more `.nedw` files to evaluate.")
    parser.add_argument("--compare-fp16", type=Path, default=None, help="Optional FP16 twin of the last checkpoint.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write full JSON report.")
    args = parser.parse_args(argv)

    suite = build_benchmark_suite()
    summaries = [evaluate_checkpoint(path, label=path.name, suite=suite) for path in args.checkpoints]

    for summary in summaries:
        print(
            f"{summary.label:36s} | E@10={summary.geomean_e_ratio_10:.4f} "
            f"E@20={summary.geomean_e_ratio_20:.4f} E@30={summary.geomean_e_ratio_30:.4f} "
            f"rollE={summary.geomean_rollout_e_ratio:.4f} "
            f"stretch={summary.mean_edge_strain_rms_pct:.3f}% "
            f"flat={summary.mean_panel_flatness_deg:.2f}° "
            f"crease={summary.mean_crease_error_deg:.2f}° "
            f"finite={summary.all_finite}"
        )

    if len(summaries) >= 2:
        print()
        print(format_comparison_table(summaries[0], summaries[-1]))

    q_dict = None
    if args.compare_fp16 is not None:
        q_delta = measure_fp16_quantization_delta(args.checkpoints[-1], args.compare_fp16, suite=suite)
        q_dict = asdict(q_delta)
        print(
            f"\nFP32 vs FP16 quantization delta: "
            f"max_pos_diff={q_delta.max_vertex_pos_diff_m:.2e} m, "
            f"mean_pos_diff={q_delta.mean_vertex_pos_diff_m:.2e} m, "
            f"max_rel_E_diff={q_delta.max_rel_energy_diff:.2e}"
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"checkpoints": [s.to_dict() for s in summaries]}
        if q_dict is not None:
            payload["fp16_quantization_delta"] = q_dict
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(train_main())
