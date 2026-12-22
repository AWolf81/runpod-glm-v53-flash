# PRD: GLM-5.3-Flash on a RunPod Pod (TensorFold, Mia's 2× RTX PRO 6000 recipe)

Status: M1 in progress, 2026-12-14. Skeleton written; nothing built or deployed yet.

## 1. Why

Our DeepSeek-V4.1-Flash template ([runpod-deepseek-v41-flash](https://github.com/AWolf81/runpod-deepseek-v41-flash))
reaches 66-86 tok/s on 2× RTX PRO 6000 with llama.cpp. Mia's AI Lab publishes a recipe for **GLM-5.3-Flash** on the
**same two GPUs** that claims **245.5 tok/s** single-stream decode and **5,503 tok/s** prefill at 256K
([MiaAI-Lab/GLM-5.3-Flash-2x-RTX-PRO-6000-TensorFold](https://github.com/MiaAI-Lab/GLM-5.3-Flash-2x-RTX-PRO-6000-TensorFold)).
We want to know whether those numbers hold on rented RunPod hardware, and what the cost per result is, measured
the same way as the DeepSeek repo.

This is a separate repo on purpose: the DeepSeek repo stays DeepSeek-only.

## 2. Goals

1. A Docker image that contains Mia's recipe (TensorFold engine + patches) and runs on a RunPod Pod with 2× RTX PRO 6000.
2. A RunPod template that uses this image, downloads the weights to the volume on first boot and serves an
   OpenAI-compatible API protected by an API key.
3. Results with the same tests as the DeepSeek repo (Axel Labs suite: pelican SVG, 18 short prompts, needle in a long
   log; plus 256K context), and a cost-per-result table, compared with Mia's numbers and with our DeepSeek template.

## 3. Non-goals

- No changes to the DeepSeek repo, and no GLM in it.
- No vLLM, SGLang or Hermes.
- No DGX Spark or multi-node (TP over the network) setups. One pod, two GPUs, `TP=2` on one host.
- No engine development. We use Mia's pinned engine and patches as they are; changes only where RunPod needs them
  (entrypoint, paths, ports).
- No video input (`WITH_VIDEO=0`).

## 4. Source recipe (what we adopt)

Pinned at recipe commit `61ef814d790a22f942bd030e36f8c38e72fa90b0` (2026-11-21), Apache-2.0.

| Item | Value (from `scripts/config.sh` / `docker/Dockerfile`) |
|---|---|
| Engine | [TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0), native Zig/CUDA server `tensorfold-native` |
| Engine commit | `TF_REF=81de26f649677aa72ae0034d4af6e010cd947038` (the README says `f350cd3e`; config.sh wins, check at build time) |
| Patches | `patches/engine/*.patch`, applied in name order at build |
| Toolchain | CUDA 13.3.1 devel, Ubuntu 24.04, Zig 0.17.0 (`ZIG_SHA256` pinned), xgrammar v0.2.8 |
| GPU arch | `SM=120` (RTX PRO 6000 Blackwell) |
| Runtime base | `nvidia/cuda:13.3.1-runtime-ubuntu24.04` (cuBLAS 13, NCCL 2.30.7) |
| Checkpoint | `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold@76c0b5173166d2795dd48860f45d8224817f894c`, ~164 GiB |
| Drafter | `incoai/GLM-5.3-Flash-DFlash2@bf582e4eacc1810f76656d1811693ff6c6737d2a`, **CC BY-NC-ND 4.0 (non-commercial)** |
| Alternatives | `DRAFTER=mtp` (the checkpoint's own MTP head) or `DRAFTER=none` |
| Ranks | one container, two processes: rank 0 serves HTTP, rank 1 follows; NCCL over loopback (`NCCL_COMM_ID=127.0.0.1:29583`) |
| Defaults | `PARALLEL=4`, `KV=fp8`, `KV_PAGES=on`, `DENSE=q8`, `HEAD=bf16`, `CONTEXT=auto` (max 1M), `MEMORY_RESERVE_GIB=4`, `--no-thinking`, `--reasoning-effort high`, `--vision` |
| Model licence | GLM-5.3-Flash: MIT (Hugging Face model card) |

Mia's published numbers (both cards capped at 400 W):

| | Value |
|---|---|
| Decode, 1 stream (prose, thinking on) | 245.5 tok/s |
| Decode, 4 streams total | 436.6 tok/s |
| Prefill 4K / 64K / 256K | 5,943 / 5,962 / 5,503 tok/s |
| TTFT at 256K | 47.7 s |

## 5. Design

### 5.1 Image

RunPod Pods cannot run `docker build` or Docker-in-Docker, so the image is built once outside RunPod and pushed to a
registry.

- **Dockerfile:** Mia's `docker/Dockerfile` unchanged, plus a thin final stage that adds our `entrypoint.sh` and
  sets `CMD`. Vendor the recipe as a git submodule or a pinned copy with its `LICENSE`, `NOTICE.md` and `CREDITS.md`.
- **Build args:** as in Mia's `config.sh`, with two changes:
  - `ZIG_CPU=x86_64_v3` instead of `native`. Mia's docker README says `native` targets the build machine's CPU, so an
    image built here could crash with an illegal instruction on RunPod's hosts.
  - `TOOLS=1` kept for the first image (`tf-cuda-test nccl|glm-exl3` helps debugging on the pod); `TOOLS=0` later
    for a smaller image.
- **Registry:** `ghcr.io/awolf81/runpod-glm-v53-flash:<recipe-commit>-<patches-hash>`, public, so RunPod can pull
  it without credentials. Never `:latest` in the template.
- **No weights in the image.** They go to the volume at first boot, as in the DeepSeek template.
- **Build host:** the build needs about 40 GiB of disk and no GPU (nvcc compiles without one). Options in 9.

### 5.2 Entrypoint (replaces Mia's host-side `start.sh`)

Mia's `start.sh` runs on the host and calls `docker run`. On RunPod we are already inside the container, so
`entrypoint.sh` does the in-container part:

1. Check: two GPUs visible, each with enough free memory; driver supports CUDA 13; `LLAMA_API_KEY`-style key set
   (`TENSORFOLD_API_KEY`); free space on `/workspace`.
2. Download what is missing with `hf download` at the pinned revisions to `/workspace/model` and
   `/workspace/dflash2` (resumable; `HF_XET_HIGH_PERFORMANCE=1` as in the DeepSeek template).
3. Apply the config overlay (`bits: 4` for mixed-width EXL3) as Mia's step 3 does, into `/workspace/.state`.
4. Start rank 1, then rank 0, with the same flags Mia's `runner.sh` uses (copy the command lines from
   `DRY_RUN=1 ./start.sh` output, see 9). `HOME=/workspace/zig-home` so the per-shard checkpoint hash is cached on
   the volume and computed only once.
5. If either rank exits, stop the other and exit non-zero (RunPod restarts the container).
6. Log to stdout and to `/workspace/logs/`.

### 5.3 RunPod template

| Setting | Value |
|---|---|
| Image | `ghcr.io/awolf81/runpod-glm-v53-flash:<tag>` |
| GPUs | 2× RTX PRO 6000 (96 GB). Minimum vRAM 96, checked per GPU |
| Allowed CUDA versions | 13.x only (image is CUDA 13.3) |
| Volume disk | 250 GB at `/workspace` (164 GiB checkpoint + drafter + caches + logs), not a network volume |
| Container disk | 60 GB (image is large with `TOOLS=1`) |
| HTTP port | `8000` (set `PORT=8000`; Mia's default is 8020) |
| Start command | none, the image's entrypoint |

Environment:

| Variable | Default | Notes |
|---|---|---|
| `TENSORFOLD_API_KEY` | `{{ RUNPOD_SECRET_TENSORFOLD_API_KEY }}` | required |
| `DRAFTER` | `mtp` | `dflash2` is faster but non-commercial; see decision D2 |
| `PARALLEL` | `4` | |
| `CONTEXT` | `auto` | |
| `THINKING` | `0` | `--no-thinking` by default |
| `REASONING_EFFORT` | `high` | |
| `GPU_PRICE_PER_HR` | `5.44` | for cost reporting, as in the DeepSeek repo |
| `HF_TOKEN` | not set | only for gated weights |

## 6. Test plan

Reuse the DeepSeek repo's tooling (copy, do not link): `scripts/axel_suite.py`, `scripts/bench.sh`,
`prompts/pelican.txt`, `prompts/short.json`. Adjust only the model name and port.

| # | Test | Compare with |
|---|---|---|
| T1 | Image starts on a 2-GPU pod, both ranks load, `/v1/models` works, request without key returns 401 | |
| T2 | First boot: download time and size, load time, second boot load time (hash cache) | DeepSeek: 343 GB in ~4 min |
| T3 | Pelican SVG (Axel prompt), thinking off, `--repeat 4` | DeepSeek 2 GPUs + DSpark: 85-88 tok/s, 69-97 s |
| T4 | 18 short prompts × 256 tokens, pooled decode | DeepSeek: 65.6 tok/s |
| T5 | Needle in a 60K, 128K and 256K log | DeepSeek 256K: 3/3, 565 tok/s prefill, TTFT 456 s |
| T6 | Decode at 1 and 4 streams, prefill at 4K-256K (Mia's table) | Mia: 245.5 tok/s, 5,503 tok/s at 256K |
| T7 | Drafter comparison: `dflash2` vs `mtp` vs `none` on T3/T4 | |
| T8 | Tool call (OpenAI `tools`) smoke test, for the OpenCode follow-up | |
| T9 | `nvidia-smi` VRAM per GPU, power draw (RunPod cards are not capped at 400 W) | Mia: 400 W cap |

Results go to `results/<label>/` as JSON, same layout as the DeepSeek repo, plus a README results table and a
cost-per-result table ($/pelican, $/M output tokens).

## 7. Acceptance criteria

- A fresh pod from the template serves the API without manual steps, on first and second boot.
- T1-T6 run and are recorded with the pod ID, date, image tag and settings.
- The README states clearly where our numbers differ from Mia's and why (power cap, P2P, RunPod host).
- Licences and credits for TensorFold, Mia's recipe, xgrammar, codecs and the drafter are in the repo and image.

## 8. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Image built with `-Dcpu=native` | illegal instruction on RunPod | `ZIG_CPU=x86_64_v3` |
| RunPod host driver older than CUDA 13.3 | container fails to start | allowed CUDA versions 13.x in the template |
| No GPU peer-to-peer on the RunPod host | NCCL falls back to slower paths, lower decode | record `tensorfold-native capabilities --json`; note in results |
| Small `/dev/shm` in RunPod containers | NCCL errors between the two ranks | check at start; NCCL settings from Mia (`NCCL_P2P_LEVEL=SYS`, `NCCL_SOCKET_IFNAME=lo`, `NCCL_IB_DISABLE=1`) |
| DFlash2 licence (CC BY-NC-ND) | not allowed for commercial users of a public template | default `DRAFTER=mtp`; `dflash2` opt-in, documented |
| Engine pin mismatch (README `f350cd3e` vs config `81de26f6`) | patches fail to apply | build from config.sh's pin; the build fails loudly if a patch does not apply |
| Large image, slow pull | longer first boot | `TOOLS=0` once stable; measure pull time |
| Mia's recipe moves on | our pin ages | pin by commit; update deliberately |
| Different model (GLM vs DeepSeek) | not a like-for-like comparison | say so in the README; compare cost per result, not only tok/s |

## 9. Open decisions

- **D1, build host: decided 2026-12-14, GitHub Actions** builds and pushes to GHCR
  (`.github/workflows/build-image.yml`, disk cleanup on the runner, Docker data on `/mnt`). Not the local machine
  (only ~66 GB free disk).
- **D2, default drafter: decided 2026-12-14, `mtp` first.** The first pod tests the slower, licence-safe `mtp`;
  `dflash2` follows in a second step (T7). Whether `dflash2` becomes the template default is decided after T7.
- **D3, repo: decided 2026-12-14.** Public repo [AWolf81/runpod-glm-v53-flash](https://github.com/AWolf81/runpod-glm-v53-flash),
  MIT for our files (Apache-2.0 parts stay Apache-2.0).
- **D4: done 2026-12-14.** `entrypoint.sh` follows Mia's `start.sh`, `scripts/prepare.sh` and the `runner.sh` it writes,
  at recipe commit `61ef814d`. Two differences: the `config.json` overlay is a directory of symlinks, because a RunPod
  container cannot bind-mount, and the paths are under `/workspace`. The build takes `ZIG_SHA256`, `ZIG_VERSION`,
  `TF_REPO`, `SM` and `PATCHES_HASH` from their `config.sh` and `prepare.sh --label`.
- **D5, budget: approved 2026-12-14.** One 2-GPU pod for about 2 hours ($11) for T1-T9.

## 10. Milestones

1. M1: repo skeleton, vendored recipe, Dockerfile final stage, `entrypoint.sh`, image builds and pushes.
2. M2: template created (private), first pod, T1-T2.
3. M3: T3-T9, results and cost tables in the README.
4. M4: template README, template public, v0.1.0 release (experimental), changelog.

## 11. Deferred until after the first pod test

From the 2x DGX Spark recipe ([MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104](https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104)
at `6c55c20`, checked 2026-12-15). It builds the same engine (`81de26f6`) with the same 16 patches as our pin; only
these launcher changes from 2026-11-21 evening apply to us. One commit, after M2.

1. **Context fit scoped to the boot** (their issue #56): `context-fit.tsv` keeps a shrunk window only for the boot that
   measured it (`/proc/sys/kernel/random/boot_id` as a 4th column). Matters more on RunPod, where the volume outlives
   the pod. Until then: delete `/workspace/.state/context-fit.tsv` if a pod had to shrink the window.
2. **`L2PF` passthrough** (their issue #54): pass `TF_GLM_L2PF=$L2PF`, default `0`. The engine turns it on by itself
   only on GB10 (sm_121); on RTX PRO 6000 it is off unless set to 1. Measured +2% at one stream on the Spark pair,
   never on RTX PRO 6000. A/B in M3.
3. **README troubleshooting** (their issues #50, #32): `/v1/models` reports `default_effort: "xhigh"` outside
   `supported_efforts` (requests still work); thinking off is best-effort on very long prompts.
4. **Check on the first pod:** `TF_GLM_ABSORB_MMA`, `TF_GLM_W8A8`, `TF_GLM_CE_EXCHANGE` and `TF_PROMPT_CACHE_FIRST`
   do not appear in engine 1.3.0 or the patches (text search). If the boot log confirms they are ignored, drop them.
