# Changelog

## Unreleased

- Project skeleton (M1): `pins.env`, Dockerfile stage on top of Mia's recipe image,
  `docker-bake.hcl`, GitHub Actions build that pushes to GHCR, `entrypoint.sh`.
- `entrypoint.sh` follows Mia's start.sh: config.json overlay (symlinked model view), chat template
  effort line, rank command lines and environment, CONTEXT=auto retry, P2P check, smoke test.
- Build passes `ZIG_SHA256`, `ZIG_VERSION`, `TF_REPO`, `SM` and `PATCHES_HASH` from the recipe's
  `config.sh`; image tag uses Mia's patches hash.
