# Paper Studio

Interactive 3D paper-folding web app (Three.js + Vite + TypeScript; integrating NeDO `.nedw` physics checkpoints). `CLAUDE.md` only imports this file.

## Commands
- Dev: `npm run dev` (or `npm run dev:qr` for phone testing)
- Build & typecheck: `npm run build`
- Unit tests: `npm test`
- Browser regressions: `npm run test:browser`
- Paper weights trainer (Apple Silicon, Python): `cd trainer && uv run pytest`; see `trainer/README.md`

## Conventions
- Include before/after screenshots or short captures on visual/physics PRs.
- Keep repo bugs in GitHub Issues (`Closes #<n>`); cross-project milestones live in Linear (`MON-11`).
