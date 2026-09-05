# Paper Studio

A new browser studio for constructing and inspecting a paper airplane. The original experiments are preserved on `main` at `3fdb737`, and under `legacy/src` on the rebuild branch. This repository currently has no remote; both recovery points are local.

```sh
npm install
npm run dev -- --host 0.0.0.0 --port 5186 --strictPort
npm test
npm run build
```

Requires Node 22.12+ or a compatible newer release. Open the URL printed by Vite. WebGPU is preferred; Three.js falls back to WebGL 2. A secure origin is required for WebGPU, so a phone using a plain LAN HTTP URL will normally use WebGL 2. Fonts come from Google Fonts with local fallbacks; the 3D scene has no remote assets.

Read [the fresh project prompt](REBOOT-PROMPT.md) for the full direction.

## This first rebuild

- Seven-step dart and broader-wing glider recipes, each built by splitting and rotating one sheet.
- Material coordinates remain attached to every panel through construction and reversal.
- A damped spring controls fold response; stiffness is adjustable.
- WebGPU/TSL fiber shading, front/reverse tonal variation, shadows, orbit and top views.
- Drag paper vertically to advance or reverse folds; drag the background to orbit and scroll/pinch to zoom. The timeline gives precise control. Space plays or pauses; arrow keys step when focus is outside a control.
- Fresh sheet → Draw crease → drag a line across the sheet → scrub its angle. Custom creation currently supports one crease on a flat sheet.
- Exploded layers, wireframe, four paper colors, local autosave, JSON download and validated reopen.
- Wind illustration with adjustable speed, dynamic pressure at standard air density, and A4 mass from paper weight.

## Engine boundaries

This is an area-preserving rigid-panel construction engine with spring-controlled playback. It does not implement elastic paper deformation, general nested/crossing freeform edits, self-collision, crumpling, crease plasticity, or validated aerodynamics. The preset wing operations select original material halves; this is not a general layer-selection solver. Small visual layer offsets prevent z-fighting but are not physical thickness. Paper weight changes the calculated mass; it does not yet change deformation. Airflow particles are an analytic illustration, not a geometry-derived flow field.

The primary modules are `src/engine/PaperEngine.ts`, `src/scene/StudioScene.ts`, and `src/main.ts`. Engine tests check conserved total and per-panel material area, crease-axis invariants, repeatable reverse scrubbing, bounded spring integration, custom creases, serialization, and malformed imports.

The next useful milestone is selecting and refolding arbitrary stacked layers, then adding a measured XPBD bending/contact implementation. See [the build prompt](REBOOT-PROMPT.md) for acceptance criteria.

## Technology references

- [Three.js WebGPURenderer](https://threejs.org/manual/en/webgpurenderer): WebGPU with WebGL 2 fallback.
- [Three.js TSL](https://threejs.org/docs/pages/TSL.html): procedural material nodes shared between backends.
- [Rabbit Ear](https://github.com/rabbit-ear/rabbit-ear): candidate for future origami topology and FOLD tooling; not a dependency in this build.
- [Origami Simulator](https://amandaghassaei.com/projects/origami_simulator/): reference for constraint-based paper simulation; its solver is not used here.

`legacy/`, the Android probe, and older tuning scripts are retained for reference. They are excluded from the new app's TypeScript and Vite entry points. To run the exact original web experiment with its original dependencies, switch to the baseline branch in a separate worktree and use its lockfile.
