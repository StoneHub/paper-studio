# Paper Studio

**Interactive 3D paper-folding studio with live WebGPU neural stiff-paper physics.**

[![Deploy to GitHub Pages](https://github.com/StoneHub/paper-studio/actions/workflows/pages.yml/badge.svg)](https://github.com/StoneHub/paper-studio/actions/workflows/pages.yml)

**[Launch Live Studio → https://stonehub.github.io/paper-studio/](https://stonehub.github.io/paper-studio/)**  
*(WebGPU recommended for 60 fps live flex; automatically falls back to WebGL 2 + CPU solver.)*

![Live WebGPU pointer drag flexing a 7-fold paper dart with custom trained NeDO weights](docs/screenshots/dart-webgpu-trained-drag.png)

---

## Why This Exists

Most browser paper tools are trapped in one of two worlds: purely rigid panels (crisp, but lifeless) or generic cloth solvers (stretchy and unstable at real paper stiffness).

**Paper Studio** combines both:
1. **Exact area-preserving fold construction** (`PaperEngine`): split, rotate, and stack one uncut A4 sheet through 7-step Dart/Glider recipes or your own freeform creases with full multi-layer stack order, undo, and JSON save/reopen.
2. **Reversible Live Flex on WebGPU** (`SoftSheetSolver` + `nedo-web-sim@0.5.0`): toggle **Live flex** at any time to weld the folded panels into a manifold SI-meter mesh (`0.210 × 0.297 m`) and bend the wings live with a **227 KB custom-trained neural optimizer** (`nedo-paper-v1.fp16.nedw`) tuned specifically for 70–120 gsm stiff cellulose paper — running at **~6 ms/step on WebGPU** without ever mutating your canonical fold document.

---

## Custom Paper Weights vs. Stock Cloth Weights

On an actual 7-fold 80 gsm A4 dart (`249` vertices, `416` triangles, `triKe = 1500 N/m`, `triKa = 3000 N/m`, `edgeKe = 0.04`), stock cloth-trained NeDO (`nedo-2026-12-05.fp16.nedw`) explodes on wing release. Our stiff-paper checkpoint (`nedo-paper-v1.fp16.nedw`) stays crisp and snaps back cleanly — and you can toggle **Trained vs. Stock** live inside the studio to see it happen in real time.

| Trained `nedo-paper-v1.fp16.nedw` (Post-Flex Recovery) | Stock `nedo-2026-12-05.fp16.nedw` (Same Flex Pulse) |
| :---: | :---: |
| ![Trained nedo-paper-v1 recovered cleanly on WebGPU](docs/screenshots/dart-webgpu-trained-recovered.png) | ![Stock nedo-2026-12-05 exploded on WebGPU](docs/screenshots/dart-webgpu-stock-recovered.png) |
| **`0.036%` RMS stretch strain · `5.8 ms/step` · intact** | **`1,522%` RMS stretch strain · `4,790 mm` blowup · shredded** |

### Measured Benchmarks (7-Fold Dart, 80 gsm)

| Test (249 verts / 416 tris, 12 solver iters/substep) | Stock `nedo-2026-12-05` | Trained `nedo-paper-v1` |
| --- | ---: | ---: |
| Node `cpu-ref` replay: wing flex release + 26 recovery substeps | `821.8%` RMS (`10,026%` max) | **`0.007%` RMS (`0.08%` max)** |
| Chromium WebGPU: live pointer wing drag | — | **`6.8 ms/step` · `0.024%` RMS · `57 mm` flex** |
| Chromium WebGPU: symmetric wing pulse (loaded) | `405.5%` RMS (explodes) | **`0.258%` RMS · `34 mm` · `6.1 ms/step`** |
| Chromium WebGPU: symmetric wing pulse (recovered) | `1,522.2%` RMS (explodes) | **`0.036%` RMS · `30.5 mm` · `5.8 ms/step`** |
| WebGL fallback (`?renderer=webgl` → `cpu-ref`) | — | `443 ms/step` · `0.005%` RMS · finite |

---

## Studio Features

- **Fold studio & freeform creases:** Seven-step Dart and Glider recipes, pointer-driven hinge grabbing, layer-aware flap selection ("Top flap" to "Whole stack"), custom creases on any flat state, exploded layer view, and validated JSON save/open.
- **Reversible Live Flex (WebGPU):** Grab any wing to bend and twist it in real time, trigger a symmetric `Flex wings` impulse, switch paper weight (`70 / 80 / 120 gsm`) or stiffness live, and compare `Trained (paper-v1)` vs `Stock (2026-12-05)`. Turning Live Flex off—or pressing Undo/Next/Draw Crease—instantly restores the canonical rigid sheet untouched.
- **Wind tunnel preview:** Adjustable airspeed, angle of attack, dynamic pressure (`q = ½ρv²`), Reynolds number, and A4 sheet mass with kinematic smoke streaks deflecting along the folded surface.
- **Procedural TSL paper & WebAudio foley:** Front/back tonal paper fibers via Three.js TSL nodes (invariant UVs across folding and live flex) plus zero-asset synthesized paper rustle and crease-press sounds.

| Canonical Fold Studio | Wind Tunnel Smoke Preview |
| :---: | :---: |
| ![Canonical 7-fold dart in Paper Studio](docs/screenshots/dart-canonical.png) | ![Wind tunnel smoke trails over folded paper](docs/screenshots/wind-tunnel.png) |

---

## Run Locally

Requires Node 22+ (`npm ci` / `npm install`).

```bash
npm install
npm run dev          # Local dev server (WebGPU requires localhost or HTTPS)
npm test             # 24 tests: PaperEngine invariants + replayable stock vs trained dart benchmark
npm run build        # Typecheck + production Vite bundle (lazy-loads nedo-web-sim on demand)
```

Browser verification suites (Playwright + Chromium):

```bash
npm run test:browser # Document lifecycle, custom creases, import/recovery, desktop & mobile regressions
npm run test:flex    # Live WebGPU pointer drag, trained vs stock comparison, reversibility & CPU fallback
```

Set `CHROMIUM_EXECUTABLE_PATH` to use an existing Chromium/Chrome binary instead of downloading Playwright's bundle.

---

## Architecture & Honest Boundaries

- [`src/engine/PaperEngine.ts`](src/engine/PaperEngine.ts) — Area-preserving convex-panel construction engine, stack layer order, tear-free flap grouping, and v2 JSON document serdes.
- [`src/engine/nedo/foldedMesh.ts`](src/engine/nedo/foldedMesh.ts) — T-junction-free `uv`-welded manifold cloth builder (`WORLD_TO_METERS = 0.105`) and `exportFoldedGeometryHandoff` for external 3D stages ([`docs/nedo-flex-handoff.md`](docs/nedo-flex-handoff.md)).
- [`src/engine/nedo/SoftSheetSolver.ts`](src/engine/nedo/SoftSheetSolver.ts) — Lazy-loaded `nedo-web-sim@0.5.0` WebGPU/CPU-ref wrapper with serialized async readback and strict reversibility.
- [`src/scene/StudioScene.ts`](src/scene/StudioScene.ts) & [`src/main.ts`](src/main.ts) — Three.js `WebGPURenderer`, TSL paper shader, wind-tunnel smoke rake, and studio UI.
- [`public/nedo/`](public/nedo/) — `nedo-paper-v1.fp16.nedw` (`227 KB`) and stock `nedo-2026-12-05.fp16.nedw` (`227 KB`) with SHA-256/CRC32 manifests.

**Current boundaries:**
- Live Flex previews elastic wing deformation around the folded dart's rest dihedral (`preserveRestCurvature: true`) with the 8-layer fuselage keel pinned and uniform `edgeKe`; intra-body nose self-contact is disabled in preview to prevent coplanar layer chatter.
- Wind tunnel smoke is a kinematic surface-deflection illustration (not a CFD pressure/lift solver) and currently runs on the canonical rigid mesh.
- `nedo-web-sim@0.5.0` is dynamically imported only when Live Flex is activated (`index` stays ~260 KB gzipped; the on-demand solver chunk is ~4.2 MB gzipped).

## Credits & References

- [Three.js WebGPURenderer & TSL](https://threejs.org/)
- [`nedo-web-sim`](https://github.com/scottstts/NeDO-Web-Sim) (Apache-2.0) — WebGPU NeDO runtime and `.nedw` format
- [NeDO](https://github.com/zhojyu/nedo) (Apache-2.0) — Neural Deformable Optimizer architecture
