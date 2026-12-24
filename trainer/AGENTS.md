# NeDO Paper Trainer

Apple Silicon (MLX / Metal) unsupervised NeDO fine-tuning pipeline producing `.nedw` v1/v2 weights for `paper-studio` (`nedo-web-sim@0.5.0`). `CLAUDE.md` only imports this file.

## Commands
- Run from `trainer/`. Test: `uv run pytest`
- Keep disk footprint lean (< 2 GB venv, < 50 MB procedural meshes).

## Conventions
- Never commit `.venv/`, large datasets, or secrets.
- Include before/after metrics (loss, stiffness, `.nedw` round-trip verification) in PRs.
- Cross-project queue lives in Linear (`MON-11`); repo-specific code bugs stay in GitHub Issues.
