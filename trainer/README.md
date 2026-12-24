# Paper trainer

Part of [Paper Studio](../README.md). Run every command below from this `trainer/` folder.

Unsupervised Apple Silicon (**MLX / Metal**) training and fine-tuning workshop for custom **NeDO** (Neural Deformable Optimizer) checkpoints tuned specifically for **ultra-stiff, plastically creasing paper** (70–120 gsm A4 & origami sheets), exporting drop-in `.nedw` v1/v2 weights (`227,180 B` FP16 / `454,328 B` FP32) for `nedo-web-sim@0.5.0` inside **Paper Studio** (Mac WebGPU + Galaxy Z Fold 6 WebGPU).

## Phase 2 Results (`nedo-paper-v1` vs Stock `nedo-2026-12-05`)

Fine-tuned on Apple M5 Pro (`2,500` minibatch steps × `8` rolling episodes = `20,000` episode-steps, `AdamW + EMA 0.995`, cosine LR `6e-5 → 3e-6`, `~83 ep-steps/s`, `99.965%` step acceptance, `4m14s` total):

| Benchmark Suite | Metric | Stock `nedo-2026-12-05` | `nedo-paper-v1` | Delta |
| --- | --- | ---: | ---: | ---: |
| 9-scenario stiff-paper suite (3-trial mean) | Single-frame `E@10` ratio | `0.0032` | **`0.0030`** | `-6.3%` |
| 9-scenario stiff-paper suite (3-trial mean) | Single-frame `E@20` ratio | `0.0017` | **`0.0016`** | `-5.9%` |
| 9-scenario stiff-paper suite (3-trial mean) | Single-frame `E@30` ratio | `0.0014` | **`0.0013`** | `-7.1%` |
| 9-scenario stiff-paper suite (3-trial mean) | 10-frame rollout `E` ratio | `0.0759 ± 0.0015` | **`0.0561 ± 0.0003`** | **`-26.1%`** |
| 9-scenario stiff-paper suite (3-trial mean) | Rollout edge stretch RMS | `1.295% ± 0.175%` | **`0.409% ± 0.013%`** | **`3.17× lower`** |
| 9-scenario stiff-paper suite (3-trial mean) | Rollout panel flatness RMS | `24.38° ± 0.23°` | **`17.34° ± 0.10°`** | **`-28.9%`** |
| 9-scenario stiff-paper suite (3-trial mean) | Rollout crease error | `75.48° ± 0.21°` | **`65.41° ± 0.37°`** | **`-10.1°`** |
| `nedo-web-sim@0.5.0` CPU-ref drop-in (100 gsm A4, 135° fold, 30×15 iters) | Edge stretch RMS (max) | `11.460%` (`58.82%`) | **`0.059%` (`0.23%`)** | **`194× lower`** |
| `nedo-web-sim@0.5.0` CPU-ref drop-in (target `0.1070 m`) | Flap tip lift height | `0.1449 m` (`+37.9 mm`) | **`0.1062 m` (`-0.8 mm`)** | **sub-mm arc** |
| FP32 vs FP16 `.nedw` parity (9-scenario suite) | Max vertex position delta | — | **`8.44e-4 m`** | sub-mm |

## Compute Stack Decision (Apple Silicon)

- **Selected stack:** Pure **MLX (`mlx>=0.30`) + NumPy** on Python 3.12 (`uv`).
- **Why MLX over PyTorch MPS / Warp:**
  - `warp-lang` (used by upstream `zhojyu/nedo`) has no Apple Metal GPU backend (CUDA/CPU only).
  - Pure MLX keeps `.venv` at **~289 MB** (well below the 2 GB budget), runs natively on Apple Silicon unified memory with zero CPU↔GPU copies, and supports `@mx.custom_function` VJPs and `@mx.compile` for exact `NormalizeBackward` and analytical incremental-potential gradients.
  - **Apple M5+ TF32 note:** `nedo_paper/__init__.py` defaults `MLX_ENABLE_TF32=0` before importing MLX so Metal matmuls preserve full IEEE-754 FP32 precision and match `nedo-web-sim`'s upstream PyTorch parity fixtures to `< 1e-6`.

## Repository Layout

- `src/nedo_paper/nedw.py` — Exact `.nedw` v1 (32-byte header) & v2 (64-byte header) FP32/FP16 reader, writer, CRC32 validator, canonical 24-tensor offset table (`113,574` params), and JSON manifest bundler.
- `src/nedo_paper/topology.py` — Cloth rest geometry (`dm_inv`, `face_area`, `vertex_area`), consistently oriented interior dihedral hinges, and undirected+self-loop CSR graph builder.
- `src/nedo_paper/model.py` — Exact MLX `LearnedOptimizer(width=96, depth=1)` + pure-functional `forward_with_params` for `@mx.compile`, `normalize_backward` custom VJP, and `.nedw` import/export.
- `src/nedo_paper/paper_mesh.py` — Procedural A4 (`0.210 × 0.297 m`) & origami square (`0.200 × 0.200 m`) crease-aligned mesh generator (`half_fold`, `letter_trifold`, `accordion_z`, `diagonal_origami`, `airplane_nose`, `waterbomb`) and Rodrigues hinged-fold trajectory generator with elasto-plastic `theta_rest`.
- `src/nedo_paper/curriculum.py` — Stiff-paper curriculum sampler (70–120 gsm, `tri_ke` `500–5000 N/m`, `tri_ka` `1000–10000 N/m`, per-hinge panel/crease stiffness + uniform `nedo-web-sim` mode, multi-crease stacking, plastic relaxation, VT self-contact, and disturbed recovery).
- `src/nedo_paper/energy.py` — Unsupervised implicit-Euler incremental potential in MLX (inertia, gravity, high-stiffness 2D membrane stretching, per-hinge dihedral bending with wrapped `theta_rest ∈ [-π, π]`, analytic plane C² contact + IPC C¹ friction, flap actuation springs, and multi-layer VT self-contact) with analytical gradients and `@mx.custom_function` VJP.
- `src/nedo_paper/trainer.py` — Scaled `@mx.compile` multi-episode rolling-pool trainer with `AdamW` & hybrid `MuonAdamW`, linear-warmup cosine schedule, EMA weight tracking, divergence guards, and automatic best `.nedw` v1 bundle export.
- `src/nedo_paper/evaluate.py` — 9-scenario held-out stiff-paper benchmark suite (10/20/30-iter convergence, 10-frame rollouts, stretch/area strain, panel flatness, crease error, and FP16 quantization delta).
- `src/nedo_paper/cli.py` — Console scripts `nedo-paper-train` and `nedo-paper-eval`.
- `scripts/verify_nedo_web_sim.mjs` — End-to-end drop-in compatibility verifier against `nedo-web-sim@0.5.0`.
- `assets/weights/` — Stock upstream `nedo-2026-12-05` and fine-tuned `nedo-paper-v1` weights. The FP32 files live here. The FP16 files and manifests are links to `../public/nedo/`, the one copy the app ships.
- `docs/paper-studio-integration.md` — How Paper Studio loads the weights.

## Quickstart

```bash
uv sync --python 3.12
uv run pytest -v

# Evaluate stock vs fine-tuned paper checkpoint
uv run nedo-paper-eval \
  assets/weights/nedo-2026-12-05.fp32.nedw \
  assets/weights/nedo-paper-v1.fp32.nedw \
  --compare-fp16 assets/weights/nedo-paper-v1.fp16.nedw

# Run full Apple Silicon fine-tuning
uv run nedo-paper-train \
  --init-weights assets/weights/nedo-2026-12-05.fp32.nedw \
  --out-dir outputs/paper-run \
  --stem nedo-paper-v1 \
  --steps 2500 --pool-size 24 --batch-size 8 --optimizer adamw --lr 6e-5
```

## References

- Upstream NeDO (Apache-2.0): `https://github.com/zhojyu/nedo`
- WebGPU runtime & `.nedw` format (Apache-2.0): `https://github.com/scottstts/NeDO-Web-Sim` (`nedo-web-sim@0.5.0`)
- Consumer: [Paper Studio](../README.md)
