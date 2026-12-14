# GLM-5.3-Flash on a RunPod Pod (TensorFold, 2× RTX PRO 6000)

> [!WARNING]
> **Work in progress, nothing tested yet.** See [PRD.md](PRD.md) for the plan.

Runs [Mia's AI Lab recipe](https://github.com/MiaAI-Lab/GLM-5.3-Flash-2x-RTX-PRO-6000-TensorFold)
for GLM-5.3-Flash (TensorFold engine, EXL3 4bpw, TP=2) on a rented 2× RTX PRO 6000 pod and serves
an OpenAI-compatible API with an API key. Mia reports 245.5 tok/s single-stream decode with both
cards capped at 400 W; this repo measures what RunPod hardware gets, and what it costs per result,
with the same tests as [runpod-deepseek-v41-flash](https://github.com/AWolf81/runpod-deepseek-v41-flash).

## How it fits together

| Piece | File |
|---|---|
| Every pin (recipe, engine, weights, drafter) | [pins.env](pins.env) |
| Mia's `docker/Dockerfile`, unchanged, plus our thin stage | [docker-bake.hcl](docker-bake.hcl), [docker/Dockerfile](docker/Dockerfile) |
| In-container start: checks, download, overlay, two ranks | [entrypoint.sh](entrypoint.sh) |
| Build and push to GHCR | [.github/workflows/build-image.yml](.github/workflows/build-image.yml) |
| Licences of everything in the image | [THIRD_PARTY.md](THIRD_PARTY.md) |

## Image

Built by GitHub Actions (no GPU needed, about 40 GiB of disk) and pushed to
`ghcr.io/awolf81/runpod-glm-v53-flash:<recipe-commit>-<patches-hash>-g<our-commit>`. Release tags
(`v0.1.0`) get an extra tag; there is never a `:latest`. The workflow runs on pushes to `main`
that touch the image, on `v*` tags, and by hand (Actions → Build and push image → Run workflow,
where `TOOLS=0` builds the smaller image).

Build args differ from Mia's `config.sh` in one place: `ZIG_CPU=x86_64_v3` instead of `native`,
so the binaries do not use CPU instructions of the build runner that RunPod's hosts may lack.

After the first push, set the package to public once (GitHub → Packages → runpod-glm-v53-flash →
Package settings → Change visibility), so RunPod can pull it without credentials.

Local build, if needed:

```bash
set -a; . ./pins.env; set +a
git clone "https://github.com/$RECIPE_REPO" recipe && git -C recipe checkout "$RECIPE_COMMIT"
export TF_REPO ZIG_VERSION ZIG_SHA256 SM && . recipe/scripts/config.sh
export PATCHES_HASH="$(bash recipe/scripts/prepare.sh --label)"
mkdir -p third_party/recipe && cp -r recipe/{LICENSE,NOTICE.md,CREDITS.md,templates} third_party/recipe/
docker buildx bake --load runpod
```

## RunPod template (draft)

| Setting | Value |
|---|---|
| Image | `ghcr.io/awolf81/runpod-glm-v53-flash:<tag>` |
| GPUs | 2× RTX PRO 6000 (96 GB); minimum vRAM 96 GB |
| Allowed CUDA versions | 13.x only |
| Volume disk | 250 GB at `/workspace` (not a network volume) |
| Container disk | 60 GB |
| HTTP port | `8000` |
| Start command | none (the image's entrypoint) |

| Variable | Default | |
|---|---|---|
| `TENSORFOLD_API_KEY` | none, **required** | `{{ RUNPOD_SECRET_TENSORFOLD_API_KEY }}` |
| `DRAFTER` | `mtp` | `mtp` (the checkpoint's own MTP head), `dflash2` (faster, **non-commercial** CC BY-NC-ND 4.0) or `none` |
| `PARALLEL` | `4` | |
| `CONTEXT` | `auto` | up to 1M |
| `THINKING` | `0` | `1` turns thinking on |
| `REASONING_EFFORT` | `high` | |
| `GPU_PRICE_PER_HR` | `5.44` | only for the cost lines in the log |
| `HF_TOKEN` | not set | only for gated weights or rate limits |
| `FORCE_DOWNLOAD` | `0` | `1` downloads the weights again |
| `SERVED_NAME` | `GLM-5.3-Flash` | model name in the API |
| `VISION` | `1` | images through rank 0's vision tower (no video) |
| `KV`, `KV_PAGES`, `DENSE`, `HEAD`, `MEMORY_RESERVE_GIB`, `MAX_TOKENS`, `PROMPT_CACHE_GIB`, `SERVE_EXTRA_ARGS` | Mia's defaults | same meaning as in her `scripts/config.sh` |

Any other `TF_*`, `TENSORFOLD_*` or `NCCL_*` variable reaches the ranks unchanged.

How a boot works ([entrypoint.sh](entrypoint.sh), the in-container part of Mia's `start.sh`):

1. Checks the API key, two GPUs with 88 GB free each, a CUDA 13 driver, `/dev/shm` and host memory.
2. Downloads the checkpoint (and DFlash2 with `DRAFTER=dflash2`) to `/workspace` at the pinned
   revisions, once. The log shows the speed and the GPU cost of the download.
3. Adds `quantization_config.bits: 4` to a copy of `config.json` (the engine's check wants it for
   the mixed-width EXL3 quant) and serves the checkpoint through a directory of symlinks with that
   copy, `/workspace/.state/model-view`. Mia's start.sh bind-mounts the copy instead, which a RunPod
   container cannot. Writes her chat template with the effort line only for thinking requests.
4. Starts rank 1 (GPU 1), then rank 0 (GPU 0, HTTP), and waits for `/health`. With `CONTEXT=auto`
   it tries 1M tokens first; if the engine refuses with its memory figures it starts again with the
   window they allow, and keeps that window for the next boot (`/workspace/.state/context-fit.tsv`).
   The first boot also hashes the checkpoint once per rank (cached in `/workspace/zig-home`).
5. Runs a smoke request, then watches the ranks: if one exits, it stops the other and exits, and
   RunPod restarts the container.

Logs go to the pod log and to `/workspace/logs/`: `entrypoint-*.log`, `current/rank0.log` and
`rank1.log` (one `run-*` folder per start), `gpu-topo.txt`, and `capabilities.json` (the engine's
view of GPU peer-to-peer).

## Test plan

First pod: `DRAFTER=mtp` (the slower, licence-safe drafter), tests T1-T6 and T8-T9 from the PRD.
Second step: the same tests with `DRAFTER=dflash2` (T7). Budget: one 2-GPU pod for about 2 hours,
about $11.

## License

[MIT](LICENSE) for the files in this repo. Mia's recipe and TensorFold are Apache-2.0; the weights
and the drafter have their own licences, see [THIRD_PARTY.md](THIRD_PARTY.md).
