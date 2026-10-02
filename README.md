# Paper Studio

A browser studio for constructing and inspecting a paper airplane. `main` is the studio. The original experiments are preserved at the `original-experiments` tag (`3fdb737`) and under `legacy/src`.

## Screenshots

The folding studio with a completed dart, paper settings, and reversible fold controls.

![Paper Studio showing a completed dart airplane and fold controls](docs/screenshots/fold-studio.png)

The wind tunnel illustrates smoke paths around the folded paper. It is not a predictive aerodynamic simulation.

![Wind tunnel showing smoke trails, air speed, and angle-of-attack controls](docs/screenshots/wind-tunnel.png)

## Run locally

```sh
npm install
npm run dev -- --host 0.0.0.0 --port 5186 --strictPort
npm test
npm run build
```

The document lifecycle browser regressions use an isolated Chromium profile and synthetic designs:

```sh
npx playwright install chromium
npm run test:browser
```

They cover literal imported labels, removal and recreation of the only crease, empty-sheet autosave/reload, export/reopen, and failed recovery. Screenshots and the report are written to ignored `output/document-regressions/`. Set `CHROMIUM_EXECUTABLE_PATH` to use an already installed Chromium, or `PAPER_BROWSER_PORT` if port 5195 is busy.

Requires Node 22.12+ or a compatible newer release. Open the URL printed by Vite. WebGPU is preferred; Three.js falls back to WebGL 2. A secure origin is required for WebGPU, so a phone using a plain LAN HTTP URL will normally use WebGL 2. Fonts come from Google Fonts with local fallbacks; the 3D scene has no remote assets.

Read [the fresh project prompt](REBOOT-PROMPT.md) for the full direction.

## What the studio does now

- Seven-step dart and broader-wing glider recipes, each built by splitting and rotating one sheet.
- Material coordinates remain attached to every panel through construction and reversal.
- Every panel carries a stack layer. A flat fold lands the lifted paper on top of the rest, reversed, so the exploded view shows the real top-to-bottom order.
- Grab a flap and pull it: the hinge angle follows your pointer along the flap's arc, forward or back. Release near either end and the crease presses home. Dragging the paper away from a flap still scrubs; the timeline gives precise control. Space plays or pauses; arrow keys step when focus is outside a control.
- Draw crease works at any step that still has flat paper, not only on a fresh sheet. Drawing after step N keeps the first N folds and starts your own design from there. The smaller flat side lifts; you can flip it, and you can leave the crease open at any angle from 15° to flat, which is how a custom plane gets wings.
- On stacked paper the engine lists which flaps can lift without tearing or passing through other layers, from the top flap to the whole stack, and you choose. Paper still attached to a standing flap is refused with an explanation. The wing steps of both recipes use the same selection.
- A damped spring controls fold response; stiffness is adjustable.
- WebGPU/TSL fiber shading, front/reverse tonal variation, shadows, orbit and top views, exploded layers, wireframe, four paper colors, local autosave, JSON download and validated reopen (version 1 files migrate).
- Paper sounds synthesised from filtered noise: a rustle that follows how fast paper moves under the pointer or around a hinge, crackle grains, and a press when a fold lands on a step. No audio files; a toggle in the view tools remembers your choice.
- Wind tunnel with a smoke rake, adjustable air speed and angle of attack, dynamic pressure, Reynolds number, and A4 mass from paper weight. Streaks that meet the folded surface slide along it and warm up, so you can see where the flow attaches on your own design.

## Engine boundaries

Portable designs support 0–24 folds and crease endpoints within ±3 of the sheet center in engine coordinates. Editor commands enforce the same bounds as reopening a design; step back to replace later folds when the sequence is full. Removing the final crease leaves a usable flat sheet that can save and reopen. If a browser save cannot be recovered, autosave pauses and the original text stays untouched. Download that unrecovered save before explicitly choosing to replace it with the current design.

This is an area-preserving rigid-panel construction engine with spring-controlled playback and a flat-stack layer model. Flap selection is derived, not guessed: pieces joined by a material edge inside the lifting region move together, and a flap always carries every piece stacked beyond it. The layer order is one consistent global order, not a per-region height map, so a lifted flap is always placed above (or below) everything that stays. Creases can only be pressed into flat states; the finished plane with its wings open is not flat, so step back to fold again. There is no elastic deformation, self-contact for non-flat panels, crumpling, crease plasticity, or validated aerodynamics. Small visual layer offsets prevent z-fighting but are not physical thickness. Paper weight changes the calculated mass; it does not yet change deformation. The smoke is a kinematic illustration: each streak rides a uniform stream and, when it is about to meet the real folded surface, has its velocity turned along that surface, then relaxes back with a little wake jitter. It reads the geometry but computes no pressure field, lift, drag, stability, or turbulence, so it cannot tell a good plane from a bad one; it only shows where the stream would touch the paper at the chosen angle of attack.

The primary modules are `src/engine/PaperEngine.ts`, `src/scene/StudioScene.ts`, and `src/main.ts`. Engine tests check conserved total and per-panel material area, crease-axis invariants, repeatable reverse scrubbing, bounded spring integration, the recorded recipe geometry, layer order after flat and mountain folds, tear-free flap grouping, creases beside and against standing flaps, custom crease angles, grab paths, serialization, migration, and malformed imports. Sound is in `src/audio/PaperAudio.ts`.

The next useful milestone is reopening and refolding a crease that is not the newest one, then a measured XPBD bending/contact implementation. See [the build prompt](REBOOT-PROMPT.md) for acceptance criteria.

## Technology references

- [Three.js WebGPURenderer](https://threejs.org/manual/en/webgpurenderer): WebGPU with WebGL 2 fallback.
- [Three.js TSL](https://threejs.org/docs/pages/TSL.html): procedural material nodes shared between backends.
- [Rabbit Ear](https://github.com/rabbit-ear/rabbit-ear): candidate for future origami topology and FOLD tooling; not a dependency in this build.
- [Origami Simulator](https://amandaghassaei.com/projects/origami_simulator/): reference for constraint-based paper simulation; its solver is not used here.

`legacy/`, the Android probe, and older tuning scripts are retained for reference. They are excluded from the new app's TypeScript and Vite entry points. To run the exact original web experiment with its original dependencies, switch to the baseline branch in a separate worktree and use its lockfile.
