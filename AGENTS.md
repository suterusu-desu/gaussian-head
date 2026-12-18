# Gaussian Head Repository Rules

- Inspect `pyproject.toml`, `gaussian_head/`, and `tests/` directly as the source of truth; keep diffs tightly scoped to the requested task.
- Keep all repository source MIT-licensed and use synthetic CPU fixtures for repository tests.
- Never commit private character projects, actor captures, likenesses, trained checkpoints (`.pt`/`.npz`/`.ply`), videos, credentials, `NoAI` content, or non-commercial (`CC BY-NC`, GPL/LGPL, research-only) code, weights, or data.
- Never replace real photographed anatomy (eyes, teeth, skin, hair) with synthetic procedural stand-ins.
- Never trust cropped or part-label-only metrics (`hair_idx` alone); always verify uncropped multi-camera full-head renders and part-label-independent anatomical-band displacement across all splats.
- Run `pytest` (with `CUDA_VISIBLE_DEVICES=-1`) and `uv build` after modifying shipped behavior.
- Report exact files modified and exact verification commands run.
