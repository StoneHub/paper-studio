# NeDO Live Paper Flex & Stage Handoff (`MON-11` Step A)

Minimal contract for external stage consumers (`splat-tools`) and runtime/performance notes for Paper Studio's reversible `nedo-web-sim@0.5.0` live paper flex preview (`nedo-paper-v1.fp16.nedw`).

## 1. Folded Geometry Handoff (`exportFoldedGeometryHandoff`)

Call `exportFoldedGeometryHandoff(engine.panels(), meta)` in [foldedMesh.ts](../src/engine/nedo/foldedMesh.ts) (or `window.studio.exportHandoff()` in dev) to obtain a welded, manifold, UV-preserving JSON payload (`format: 'paper-studio-folded-geometry'`, `version: 1`):

```ts
{
  format: 'paper-studio-folded-geometry',
  version: 1,
  design: 'dart' | 'glider',
  progress: number,            // canonical PaperEngine fold progress (e.g. 7 for finished dart)
  gsm: number,                 // 70 | 80 | 120
  paper: string,               // 'ivory' | 'blue' | 'coral' | 'sage'
  coordinateSystem: {
    handedness: 'right-handed',
    flatPlane: 'XZ',
    flatNormal: '+Y',
    worldToMeters: 0.105,      // 1 Paper Studio world unit = 0.105 m (2.0 wu = 0.210 m A4 width)
    metersToWorld: 9.5238095,  // 1 m = 9.5238 Paper Studio world units
    uprightRollRad: -1.570796, // local Z roll standing dart upright on spine (-pi/2 at fold >= 5)
    groupPositionWorld: [0, 0.62, 0],
    groupYawRad: -0.4,
  },
  vertexCount: number,         // 73 verts / 104 tris (subdivisions=1) or 249 verts / 416 tris (subdivisions=2)
  triangleCount: number,
  positionsWorld: number[],    // flat [x, y, z, ...] in Paper Studio group-local world units
  positionsMeters: number[],   // flat [x, y, z, ...] in SI meters (= positionsWorld * 0.105)
  renderUvs: number[],         // normalized [u, v, ...] in [0, 1]^2 matching Paper Studio TSL paper shader
  triangles: number[],         // 0-based CCW triangle index triplets [i0, i1, i2, ...]
  creaseEdges: number[],       // vertex index pairs [a0, b0, ...] along panel creases & outer borders
  pinnedVertices: number[],    // fuselage keel/spine anchor indices for live flex
}
```

### Coordinate & Scaling Rules for `splat-tools`
1. **Local → SI meters:** Multiply `positionsWorld` by `0.105` (or use `positionsMeters` directly). A flat A4 sheet spans `x ∈ [-0.105, +0.105] m` (`0.210 m`) and `z ∈ [-0.1485, +0.1485] m` (`0.297 m`).
2. **Upright Dart orientation:** In Paper Studio local space (`positionsWorld` / `positionsMeters`), the dart fuselage keel lies along `x ≈ 0, y ≈ 0, z ∈ [-1.414, +1.414]` (nose at `-Z`, tail at `+Z`) and wings extend along `±Y` with slight negative-`X` dihedral (`x ≈ -0.225`). Applying a Z rotation of `uprightRollRad = -Math.PI / 2` stands the dart upright with nose at `-Z`, wings along `±X`, and positive upward `+Y` dihedral.
3. **Gravity in local coordinates:** `[-9.81 * sin(uprightRollRad), -9.81 * cos(uprightRollRad), 0]` (`[+9.81, 0, 0]` when upright).
4. **UV preservation:** `renderUvs` map material coordinates `u_mat ∈ [-1, 1], v_mat ∈ [-1.414, 1.414]` via `u = (u_mat + 1) / 2, v = (v_mat + 1.414) / 2.828`, staying invariant under both rigid folding and live NeDO flex.

## 2. Stock vs Trained Comparison (Actual 7-Fold Dart, 80 gsm, 249 verts / 416 tris)

| Environment / Phase | Stock `nedo-2026-12-05.fp16.nedw` | Trained `nedo-paper-v1.fp16.nedw` |
| --- | --- | --- |
| Node `cpu-ref` replay (`npm test`), loaded 20 substeps | `0.219%` RMS strain (`1.79%` max), `23.7 mm` | `0.228%` RMS strain (`1.83%` max), `29.4 mm` |
| Node `cpu-ref` replay (`npm test`), release + 26 recovery substeps | **Explodes:** `821.8%` RMS (`10,026%` max), `2,856 mm` | **Stable:** **`0.007%`** RMS (`0.08%` max), `13.3 mm` |
| Browser WebGPU (`npm run test:flex`), pointer wing drag | — | **`6.8 ms/step`**, `0.024%` RMS strain, `57.0 mm` flex |
| Browser WebGPU (`npm run test:flex`), wing pulse loaded | **Explodes:** `405.5%` RMS (`7,778%` max), `494 mm` | **Stable:** `0.258%` RMS (`1.27%` max), `34.0 mm`, `6.1 ms/step` |
| Browser WebGPU (`npm run test:flex`), wing pulse recovered | **Explodes:** `1,522.2%` RMS (`18,179%` max), `4,790 mm` | **Stable:** **`0.036%`** RMS (`0.35%` max), `30.5 mm`, **`5.8 ms/step`** |
| Browser WebGL fallback (`?renderer=webgl` -> `cpu-ref`) | — | **`443 ms/step`** (`~70×` slower than WebGPU), `0.005%` RMS |

## 3. Runtime & Performance Limitations
- **WebGPU vs CPU fallback gap:** On Apple M5 Pro Chromium WebGPU, 2 substeps × 12 solver iterations on the 249-vertex dart take **`5.8–8.9 ms`** (comfortable 60 fps). When WebGPU is unavailable (`?renderer=webgl` or unsupported browser), `SoftSheetSolver` falls back cleanly to `nedo-web-sim`'s `cpu-ref` backend, which takes **`~440 ms` per 2-substep sync** (~2 Hz preview, usable as fallback but not 60 fps).
- **Bundle chunk size:** `nedo-web-sim@0.5.0` is lazy-loaded via dynamic `import('nedo-web-sim')` so Paper Studio's initial bundle stays at `935 KB` (`259 KB` gzip). The on-demand `nedo-web-sim` chunk is `6.2 MB` (`4.2 MB` gzip) because upstream `nedo-web-sim@0.5.0` inlines its default deformable/rigid weight buffers.
- **Uniform `edgeKe` & self-contact on stacked dart nose:** `nedo-web-sim@0.5.0` applies a single scalar `clothMat.edgeKe` across all hinges of a cloth body (no per-hinge crease-softening buffer yet) and uses `preserveRestCurvature: true` for folded dihedral memory. Because an 8-layer flat-folded dart nose has tightly packed coplanar layers (`~0.26 mm` apart), Live Flex pins the fuselage keel strip (`165/249` vertices) and disables intra-body self-contact/DAT for the preview so the stacked nose layers do not chatter while both wings (`84` free vertices) flex freely.
- **Readback synchronization:** `SoftSheetSolver` serializes async GPU `readPositions()` readbacks (non-reentrant guard) and defers `world.dispose()` until any in-flight `mapAsync` settles to prevent `GPUBuffer` unmap errors when toggling flex mode or switching weights mid-frame.
- **WebGPU worker constraint:** If moved to a Web Worker in a future pass, `nedo-web-sim` must request its own `GPUDevice` inside the worker because Three.js's main-thread `GPUDevice` cannot be shared across workers.
