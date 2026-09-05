# Rebuild validation · September 5, 2026

`npm test`: 8 passing engine tests. They cover total and per-panel area throughout both seven-step recipes, deterministic reversal, fixed hinge axes, bounded spring integration, custom-crease serialization, and invalid-import rejection.

`npm run build`: TypeScript and Vite 8 production build pass. Main JavaScript is approximately 247 KB gzip. `npm audit` after the toolchain update reported zero vulnerabilities; the final production-only audit also reported zero.

The local preview returned HTTP 200 on port 5186. Headed Chromium rendered the app with WebGPU. The explicit `?renderer=webgl` compatibility path rendered with WebGL 2 at 390 × 844, with zero console errors or warnings and no horizontal page overflow. Desktop layout was inspected at 1440 × 1000. The narrow-screen camera was widened after the first inspection found a clipped wing.

Browser interaction checks covered recipe stepping, paper color, layer inspection, wind mode, custom-crease creation through pointer dragging, JSON download, reopening that downloaded file, and restoration of the completed blue design after page reload. Captures and the exported test document are in ignored `output/playwright/`; additional browser captures are in ignored `.playwright-cli/`.

These are local browser and mathematical-invariant checks. No physical phone, two-finger pin-and-fold workflow, full elastic-paper solver, self-contact, or predictive flight model has been validated. The wind visualization is illustrative and the UI says so.
