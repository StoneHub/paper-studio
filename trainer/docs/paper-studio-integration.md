# Paper Studio Integration Path (`nedo-web-sim@0.5.0`)

Verified drop-in handoff notes for integrating `assets/weights/nedo-paper-v1.fp16.nedw` (`227,180 B`, CRC32 `0x5eb6e1bf`) into Paper Studio (Linear `MON-11`).

## 1. Static Asset Placement

The FP16 weights and manifest live in `public/nedo/`; `trainer/assets/weights/` links to them. After a training run, copy the new FP16 file and manifest from `outputs/` into `public/nedo/`. Vite serves `public/` verbatim, so no `vite.config.ts` changes are needed:

```ts
const weights = new Uint8Array(await (await fetch('/nedo/nedo-paper-v1.fp16.nedw')).arrayBuffer());
const world = await createWorld({
  backend: 'webgpu',
  precision: 'auto', // shader-f16 on Mac & Galaxy Z Fold 6 WebGPU when available
  weights,
  fixedDt: 1 / 300,
  solverIterations: 15,
  initialization: 'inertial',
  contact: {
    dat: true,
    selfContact: true,
    clothContactRadius: 0.002,
    clothContactStiffness: 2000,
    bodyContactRadius: 0.002,
    bodyContactStiffness: 2000,
  },
});
```

## 2. Coordinate & Unit Mapping

- Both `paper-studio` (`src/engine/PaperEngine.ts`) and the trainer (`paper_mesh.py`) place the flat sheet in the **XZ plane** (`y = 0`, `+Y` normal, CCW-positive winding).
- `nedo-web-sim@0.5.0` expects SI meters (`0.210 × 0.297 m` for A4); scale `PaperEngine` world coordinates by the uniform conversion factor (`~0.105` world units/m, or `~9.52` m/world-unit inverse) at the solver boundary.
- `Document` already serializes paper GSM (`70`, `80`, `120`), mapping directly to `density = gsm * 1e-3` kg/m², `triKe = 1000–5000` N/m, `triKa = 2000–10000` N/m, `edgeKe = 0.03–0.15`.

## 3. Recommended Seam in `paper-studio`

- Keep `PaperEngine` as the authoritative fold/crease/layer document (`uv` material coordinates remain intact for TSL shading, `engine.grab()` raycasts, and `Document` serdes).
- Add a sibling `SoftSheetSolver` under `src/engine/nedo/` that builds a crease-aligned triangulated mesh from `PaperEngine`'s active creases, passes `preserveRestCurvature: true` when initializing pre-folded plastic rest angles, and drives active drags via `world.addSpring(...)` / `world.grab(...)`.
- **WebGPU Worker constraint:** if `nedo-web-sim` runs inside a Web Worker, request a dedicated `GPUDevice` inside the worker; Three.js's main-thread `GPUDevice` cannot be transferred across workers.
- **Per-hinge crease stiffness note:** `nedo-web-sim@0.5.0` computes `hingeWeight = clothMat.edgeKe * hingeRestLength` uniformly per cloth body. `nedo-paper-v1` was trained across both per-hinge panel/crease stiffness ratios (`20×–400×`) and uniform `edgeKe` regimes, so it works out of the box on stock `nedo-web-sim@0.5.0` and is ready if per-hinge crease weights are added upstream.
