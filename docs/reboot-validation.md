# Rebuild validation · September 5, 2026

`npm test`: 8 passing engine tests. They cover total and per-panel area throughout both seven-step recipes, deterministic reversal, fixed hinge axes, bounded spring integration, custom-crease serialization, and invalid-import rejection.

`npm run build`: TypeScript and Vite 8 production build pass. Main JavaScript is approximately 247 KB gzip. `npm audit` after the toolchain update reported zero vulnerabilities; the final production-only audit also reported zero.

The local preview returned HTTP 200 on port 5186. Headed Chromium rendered the app with WebGPU. The explicit `?renderer=webgl` compatibility path rendered with WebGL 2 at 390 × 844, with zero console errors or warnings and no horizontal page overflow. Desktop layout was inspected at 1440 × 1000. The narrow-screen camera was widened after the first inspection found a clipped wing.

Browser interaction checks covered recipe stepping, paper color, layer inspection, wind mode, custom-crease creation through pointer dragging, JSON download, reopening that downloaded file, and restoration of the completed blue design after page reload. Captures and the exported test document are in ignored `output/playwright/`; additional browser captures are in ignored `.playwright-cli/`.

These are local browser and mathematical-invariant checks. No physical phone, two-finger pin-and-fold workflow, full elastic-paper solver, self-contact, or predictive flight model has been validated. The wind visualization is illustrative and the UI says so.

## Direct manipulation and stacked creases · September 5, 2026

`npm test`: 14 passing engine tests. New coverage: both recipes reproduce a recorded geometry fixture (`src/engine/fixtures/recipe-golden.json`, generated from the previous engine with only the wing lift direction changed), layer order after flat and mountain folds, flap grouping that refuses to tear paper across an earlier spine, grab paths landing where the fold lands, crease refusal on non-flat states, and version 1 document migration.

`npm run build`: TypeScript and Vite production build pass, main JavaScript approximately 250 KB gzip.

Browser checks in the in-app browser pane on the local preview with WebGPU: grabbing the sheet's right corner and dragging along its arc drove fold progress one-to-one at eight sample points and snapped to the completed step on release; drawing a crease parallel to the spine of a half-folded sheet produced the top-flap and whole-stack choices, and choosing the top flap gave three physical layers in the exploded view; the finished dart reports eight fuselage layers. A zero-width resize no longer produces WebGPU texture errors. The pane was hidden during these checks, so animation frames were driven from a script rather than watched live; mobile layout was inspected through DOM measurements only.

One recipe correction: the old wing folds rotated the top layer down through the bottom layer and the bottom layer up through the top, which rigid panels never revealed. Both wings now lift away from the stack; the finished silhouette is mirrored across the spine relative to the earlier build.

## Sounds, custom angles, smoke rake · September 5, 2026

`npm test`: 15 passing engine tests. New: a crease beside a standing wing succeeds while a crease into paper attached to it is refused with a reason; a custom crease can be held at 90° and later creases avoid it; documents with custom angles round trip.

`npm run build`: passes.

Browser checks on a freshly started dev server (WebGPU, no console errors at all, including across viewport resizes): tunnel mode yaws the model head-on and pitches it 8°; after 120 driven frames 52 smoke streaks had touched the paper and rendered warm; the audio context created, ran the rustle and press voices without exceptions; the crease bar's angle slider changed a fresh-sheet crease to 90° and the flap stood upright.

Findings while building: the WebGPU line material silently ignored per-vertex colours, so the smoke uses two line sets instead. At zero angle of attack the streamlines run parallel to the wing surfaces and never touch them, which is why the tunnel now has an angle-of-attack control. Sounds were verified for absence of errors only; nobody has listened to them yet.
