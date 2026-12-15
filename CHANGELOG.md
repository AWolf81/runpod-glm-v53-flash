# Changelog

## Unreleased

- Project skeleton (M1): `pins.env`, Dockerfile stage on top of Mia's recipe image,
  `docker-bake.hcl`, GitHub Actions build that pushes to GHCR, `entrypoint.sh`.
- `entrypoint.sh` follows Mia's start.sh: config.json overlay (symlinked model view), chat template
  effort line, rank command lines and environment, CONTEXT=auto retry, P2P check, smoke test.
- Build passes `ZIG_SHA256`, `ZIG_VERSION`, `TF_REPO`, `SM` and `PATCHES_HASH` from the recipe's
  `config.sh`; image tag uses Mia's patches hash.
- First pod test (M2/M3, 2026-12-15): T1-T9 pass on 2× RTX PRO 6000 with `CONTEXT=524288`; results,
  pelicans and cost tables in the README. Test scripts `scripts/axel_suite.py`, `scripts/bench.py`
  (adapted to TensorFold) and `scripts/mia_dec.py` (Mia's decode benchmark), prompts from the
  DeepSeek repo. Found: `CONTEXT=auto` restart loop on RunPod's cards.
