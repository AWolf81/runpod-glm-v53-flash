# GLM-5.3-Flash on a RunPod Pod (TensorFold, 2× RTX PRO 6000)

[![Status: experimental](https://img.shields.io/badge/status-experimental-orange)](CHANGELOG.md)
[![Release v0.1.1](https://img.shields.io/badge/release-v0.1.1-informational)](https://github.com/AWolf81/runpod-glm-v53-flash/releases/tag/v0.1.1)
[![RunPod template](https://img.shields.io/badge/RunPod-template-673ab7)](https://console.runpod.io/hub/template/3x2zuskhxz?ref=nqca85x5)

**Use the public template:** [GLM-5.3-Flash on RunPod](https://console.runpod.io/hub/template/3x2zuskhxz?ref=nqca85x5).
Deploy with **2× RTX PRO 6000** (GPU count 2) and create the RunPod secret `TENSORFOLD_API_KEY` first; see
[runpod-template.md](runpod-template.md). How it does in a chat: [manual test](results/manual-chat-2026-12-21/README.md).

> [!WARNING]
> **Experimental, v0.1.1** ([CHANGELOG](CHANGELOG.md)). Image `ghcr.io/awolf81/runpod-glm-v53-flash:v0.1.1`: Mia's
> 1210 engine stack plus our patches 0097 (prompt crash fix), 0098 (one-host P2P gather) and 0099 (expert K slices,
> `TF_EXL3_DOWN_SK=2`), `HEAD=q8`, MTP. Its engine and settings were measured on pods on 2026-12-20/21 (results
> below). Template README: [runpod-template.md](runpod-template.md). See [PRD.md](PRD.md) for the plan.

Runs [Mia's AI Lab recipe](https://github.com/MiaAI-Lab/GLM-5.3-Flash-2x-RTX-PRO-6000-TensorFold)
for GLM-5.3-Flash (TensorFold engine, EXL3 4bpw, TP=2) on a rented 2× RTX PRO 6000 pod and serves
an OpenAI-compatible API with an API key. This repo measures what RunPod hardware gets, and what it
costs per result, with the same tests as [runpod-deepseek-v41-flash](https://github.com/AWolf81/runpod-deepseek-v41-flash).

**Against Mia's published numbers** ([details](#against-mias-published-table)): prefill is 13-66 % faster,
decode in use is ahead (prose +11-13 %, code +56 %), and only the plain engine step is still slower (8.51 ms
against 7.05 ms, which they measured on an older engine).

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

**Engine (from 2026-12-20):** the image builds TensorFold with the 96-patch stack of Mia's
[1210 DGX Spark recipe](https://github.com/MiaAI-Lab/GLM-5.3-Flash-1210-DGX-Spark) (`ENGINE_PATCHES_REPO` in
[pins.env](pins.env); its 0001-0016 are the RTX recipe's 16, byte for byte) plus our fix
[0097](patches/engine-extra/README.md) and 0098, instead of the RTX recipe's 16 patches. Its tag ends in `-p1210`. Measured
against the 16-patch engine: prefill +24 % (4K) to +59 % (64K), plain step 9.81 ms instead of 10.94, NLL unchanged
(see [Step time (2026-12-20)](#step-time-2026-12-20)). Patch 0098 (from 2026-12-20) carries the two GPUs' decode exchanges
by CUDA IPC peer stores instead of NCCL: 8.68 ms a step, bits unchanged (`TF_GLM_P2P_GATHER=0` turns it off; see
[One-host P2P gather](#one-host-p2p-gather-2026-12-20)). Its FP8 prompt kernels are on by default; `TF_GLM_EXPERTS_FP8_TC=0`,
`TF_GLM_PFDENSE_FP8_TC=0`, `TF_GLM_MLA_FP8_TC=0` and `TF_GLM_PFD_FP8_256=0` on the pod turn them off.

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

## RunPod template

[Public template](https://console.runpod.io/hub/template/3x2zuskhxz?ref=nqca85x5) `3x2zuskhxz` ("glm-5.3-flash-tensorfold v0.1.1"). Created
with [runpodctl](https://docs.runpod.io/runpodctl/overview) from the repo root;
[runpod-template.md](runpod-template.md) is the README RunPod shows when someone picks the template:

```bash
runpodctl template create \
  --name "glm-5.3-flash-tensorfold v0.1.1" \
  --image ghcr.io/awolf81/runpod-glm-v53-flash:v0.1.1 \
  --container-disk-in-gb 60 --volume-in-gb 250 --volume-mount-path /workspace \
  --ports "8000/http,22/tcp" --port-labels "8000=api,22=ssh" \
  --env '{"TENSORFOLD_API_KEY":"{{ RUNPOD_SECRET_TENSORFOLD_API_KEY }}","DRAFTER":"mtp","CONTEXT":"524288","PARALLEL":"4","THINKING":"0","REASONING_EFFORT":"high","GPU_PRICE_PER_HR":"5.38"}' \
  --readme "$(cat runpod-template.md)"
```

Refresh the README of an existing template with `runpodctl template update <template-id> --readme "$(cat
runpod-template.md)"`. The allowed CUDA versions (13.x) and making the template public are set in the RunPod console
(Templates → Edit); `runpodctl` cannot set them.

| Setting | Value |
|---|---|
| Image | `ghcr.io/awolf81/runpod-glm-v53-flash:v0.1.1` (or its pin tag) |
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
| `CONTEXT` | `524288` | tokens a stream's window; `auto` tries 1M and steps down to what fits (RunPod's cards leave about 6 GiB for the KV pool: 1M does not fit, about 660K should). Images up to `g2bee9bf`: default `auto`, which restarts in a loop there, so set `524288` |
| `THINKING` | `0` | `1` turns thinking on |
| `REASONING_EFFORT` | `high` | |
| `GPU_PRICE_PER_HR` | `5.44` (secure cloud was `5.38` on 2026-12-15) | only for the cost lines in the log |
| `HF_TOKEN` | not set | only for gated weights or rate limits |
| `FORCE_DOWNLOAD` | `0` | `1` downloads the weights again |
| `SERVED_NAME` | `GLM-5.3-Flash` | model name in the API |
| `VISION` | `1` | images through rank 0's vision tower (no video) |
| `HEAD` | `q8` | LM head bits (`bf16`, `q8`). q8: 0.2 ms a step less, NLL unchanged (Mia's RTX recipe: `bf16`) |
| `NSYS` | `0` | `1`: profiling only. Installs Nsight Systems and starts each rank under `nsys launch` (sessions `tf-r0`, `tf-r1`); `scripts/exp_sweep.sh` records a window with `nsys start`/`stop` |
| `TF_EXL3_DOWN_SK` | `2` | The routed experts' down projection in 2 K slices (patch 0099; 0.26 ms a step faster on RunPod's cards, bits unchanged). `1`: the fused down tuned for GB10 |
| `GLM_MODEL` | empty | `v2-4bpw` serves Mia's `mul1` 4-bit checkpoint (pins.env) from its own folder instead; not tested yet |
| `KV`, `KV_PAGES`, `DENSE`, `MEMORY_RESERVE_GIB`, `MAX_TOKENS`, `PROMPT_CACHE_GIB`, `SERVE_EXTRA_ARGS` | Mia's defaults | same meaning as in their `scripts/config.sh` |
Any other `TF_*`, `TENSORFOLD_*` or `NCCL_*` variable reaches the ranks unchanged.

How a boot works ([entrypoint.sh](entrypoint.sh), the in-container part of Mia's `start.sh`):

1. Checks the API key, two GPUs with 88 GB free each, a CUDA 13 driver, `/dev/shm` and host memory.
2. Downloads the checkpoint (and DFlash2 with `DRAFTER=dflash2`) to `/workspace` at the pinned
   revisions, once. The log shows the speed and the GPU cost of the download.
3. Adds `quantization_config.bits: 4` to a copy of `config.json` (the engine's check wants it for
   the mixed-width EXL3 quant) and serves the checkpoint through a directory of symlinks with that
   copy, `/workspace/.state/model-view`. Mia's start.sh bind-mounts the copy instead, which a RunPod
   container cannot. Writes their chat template with the effort line only for thinking requests.
4. Starts rank 1 (GPU 1), then rank 0 (GPU 0, HTTP), and waits for `/health`. With `CONTEXT=auto`
   it tries 1M tokens first; if the engine refuses with its memory figures it starts again with the
   window they allow (the KV budget less the other streams' fixed parts), and keeps that window for
   the next boot with the same settings and GPUs (`/workspace/.state/context-fit.tsv`). If every
   attempt fails it keeps a smaller window there before exiting, so RunPod's restart starts lower.
   The first boot also hashes the checkpoint once per rank (cached in `/workspace/zig-home`).
5. Runs a smoke request, then watches the ranks: if one exits, it stops the other and exits, and
   RunPod restarts the container.

Logs go to the pod log and to `/workspace/logs/`: `entrypoint-*.log`, `current/rank0.log` and
`rank1.log` (one `run-*` folder per start), `gpu-topo.txt`, and `capabilities.json` (the engine's
view of GPU peer-to-peer).

## Results (2026-12-15)

One 2× RTX PRO 6000 Blackwell Server Edition pod, secure cloud US-PA-1, $5.38/hr, driver CUDA 13.3,
cards not power-capped (600 W). Image `61ef814d790a-013bb364d4cd-g2bee9bf`, `CONTEXT=524288`,
`PARALLEL=4`. Scripts: [scripts/axel_suite.py](scripts/axel_suite.py) (T3-T5, T8),
[scripts/bench.py](scripts/bench.py) (T6), [scripts/mia_dec.py](scripts/mia_dec.py) (Mia's own decode
benchmark, copied). Raw results in [results/](results/). Speeds are the engine's own per-request
figures (its `done` log line), so the RunPod proxy is not in them. Whole test, idle time included:
$10.58.

| # | Test | Result | Compare |
|---|---|---|---|
| T1 | Start, `/v1/models`, no key / wrong key | LIVE, 401 / 401 | |
| T2 | First boot: download 175.7 GB | 589 s at 298 MB/s, $0.88 of GPU time; checkpoint hash 24 s | DeepSeek: 343 GB in ~4 min |
| T2 | Boot with the weights on the volume | 3 min 24 s to LIVE | |
| T3 | Pelican, thinking off (MTP, 3 of 4 runs) | 8,485 tokens, 201 tok/s, 43 s, TTFT 0.6 s | Axel 78.8 tok/s; DeepSeek 2 GPUs 85-88 |
| T4 | 18 short prompts × 256 tokens (MTP) | 155 tok/s pooled | DeepSeek 65.6 |
| T5 | Needle at 60K / 128K / 256K (thinking on) | 3/3, 3/3, 3/3; TTFT 10.7 / 22.7 / 45.7 s | DeepSeek 256K: TTFT 456 s |
| T6 | Prefill 32K-256K | 6,140-6,200 tok/s (256K: TTFT 38.8 s) | Mia 5,500-6,030 |
| T6 | Decode 1 / 4 streams, story prompt, thinking on (MTP) | 132 / 207 tok/s total | Mia 245.5 / 436.6 (prompt not published) |
| T8 | OpenAI `tools` call | `get_weather({"city":"Vienna","unit":"celsius"})`, `finish=tool_calls` | |
| T9 | Power, VRAM, temperature | up to 503 W a card, 368 W mean busy; 93.2 GB; 60 °C | Mia capped at 400 W |

T7, drafters (same tests, one pod restart each):

| Drafter | Pelican | 18 short prompts | Decode 1 stream | Decode 4 streams | Acceptance |
|---|---|---|---|---|---|
| `mtp` (default) | 201 tok/s | 155 tok/s | 132 tok/s | 207 tok/s | 0.58-0.67 |
| `dflash2` (non-commercial) | **227 tok/s** | **183 tok/s** | 129 tok/s | **256 tok/s** | 0.67-0.72 |
| `none` | 86 tok/s | 91 tok/s | 92 tok/s | 86 tok/s | - |

Cost per result at $5.38/hr:

| Drafter | $ per pelican | $ per M output tokens, 1 stream | 4 streams |
|---|---|---|---|
| `mtp` | $0.064 | $11.36 | $7.23 |
| `dflash2` | $0.059 | $11.58 | $5.83 |
| `none` | $0.150 | $16.17 | $17.42 |

### Against Mia's published table

#### Where we stand (2026-12-22)

Current image: Mia's 1210 patch stack, P2P gather (0098), `TF_EXL3_DOWN_SK=2` (0099), `HEAD=q8`, MTP drafter.
Mia's numbers are from [their README](https://github.com/MiaAI-Lab/GLM-5.3-Flash-2x-RTX-PRO-6000-TensorFold#performance)
and their `docs/handoff.md` (both cards capped at 400 W).

| Metric | Mia | Ours | Result |
|---|---:|---:|---|
| Prefill 4K | 5,943 tok/s | 6,727 tok/s | **+13 %** |
| Prefill 16K | 6,006 tok/s | 9,245 tok/s | **+54 %** |
| Prefill 64K | 5,962 tok/s | 9,787 tok/s ¹ | **+64 %** |
| Prefill 128K | 5,788 tok/s | 9,594 tok/s ¹ | **+66 %** |
| Decode, prose (MT-Bench, 1 stream) | 185 tok/s | 205-210 tok/s | **+11-13 %** |
| Decode, code (HumanEval, 1 stream) | 302 tok/s | 472-475 tok/s | **+56 %** |
| Plain step, no drafter | 7.05 ms | 8.51 ms | **1.46 ms slower** |
| Decode, 4 streams, total | 436.6 tok/s | 283 tok/s (story prompt) | not comparable: their prompt is not published |

¹ 1210 image before the P2P gather; P2P adds a little (59.5K: 9,958 tok/s). 256K is not measured on the new image.

- **Ahead:** prefill at every size measured, and decode on the standard prompts, where our MTP drafter takes more
  tokens a round than their DFlash2.
- **Behind:** only the plain step. Their 7.05 ms is from TensorFold `f350cd3e` with 91 patches (2026-11-01), never
  measured on TensorFold 1.3.0, which we run ([details](#step-time-2026-12-20)). The plan to close it:
  [docs/step-plan.md](docs/step-plan.md).
- **Open:** several streams. Their single-stream 245.5 tok/s and 4-stream 436.6 tok/s use a prompt they do not name;
  our story prompt drafts poorly, so these two rows say little either way.

#### First measurement (2026-12-15, 16-patch image)

The tables below are from the first image (Mia's 16-patch recipe, no 1210 stack, no P2P gather) and are kept as the
starting point. Mia's numbers are copied from [their README](https://github.com/MiaAI-Lab/GLM-5.3-Flash-2x-RTX-PRO-6000-TensorFold#performance)
(both cards capped at 400 W, their default DFlash2 drafter). Ours are from [scripts/bench.py](scripts/bench.py)
on the same engine and patches, cards uncapped. Deltas are ours against theirs.

| Prefill, prompt tokens | 4K | 8K | 16K | 32K | 64K | 128K | 256K |
|---|---:|---:|---:|---:|---:|---:|---:|
| tok/s, Mia | 5,943.1 | 5,753.0 | 6,006.2 | 6,033.1 | 5,961.5 | 5,787.7 | 5,503.1 |
| tok/s, ours | 4,740.2 (-20.2 %) | 5,365.9 (-6.7 %) | 5,856.6 (-2.5 %) | 6,151.9 (+2.0 %) | 6,184.6 (+3.7 %) | 6,199.2 (+7.1 %) | 6,139.0 (+11.6 %) |
| TTFT, Mia | 753 ms | 1.49 s | 2.79 s | 5.49 s | 11.06 s | 22.71 s | 47.70 s |
| TTFT, ours | 789 ms | 1.39 s | 2.55 s | 4.84 s | 9.64 s | 19.22 s | 38.82 s |
| Prompt tokens counted, Mia / ours | 4,129 / 3,740 | 8,220 / 7,464 | 16,414 / 14,911 | 32,802 / 29,806 | 65,564 / 59,595 | 131,103 / 119,174 | 262,179 / 238,330 |

Prefill: random words (no prompt-cache help), the engine's own TTFT, so the RunPod proxy is not in
it. Our prompts came out about 9 % shorter than the target sizes; tok/s is comparable, TTFT less so.

| Decode (prose, temperature 0.7, thinking on) | 1 stream | 2 streams | 3 streams | 4 streams |
|---|---:|---:|---:|---:|
| Total tok/s, Mia (DFlash2) | 245.5 | 336.6 | 385.5 | 436.6 |
| Total tok/s, ours DFlash2 | 129.0 (-47.5 %) | 192.5 (-42.8 %)¹ | 230.6 (-40.2 %)¹ | 256.2 (-41.3 %) |
| Total tok/s, ours MTP | 131.6 (-46.4 %) | 166.5 (-50.5 %) | 190.5 (-50.6 %) | 206.8 (-52.6 %) |
| tok/s per stream, Mia | 245.5 | 169.1 | 132.0 | 110.3 |
| tok/s per stream, ours DFlash2 | 128.6 (-47.6 %) | 99.2 (-41.3 %)¹ | 78.8 (-40.3 %)¹ | 64.9 (-41.2 %) |
| tok/s per stream, ours MTP | 131.5 (-46.4 %) | 85.8 (-49.3 %) | 65.2 (-50.6 %) | 53.0 (-51.9 %) |
| TTFT, Mia | 54 ms | 74 ms | 99 ms | 122 ms |
| TTFT, ours DFlash2 | 55 ms | 53 ms¹ | 67 ms¹ | 88 ms |
| TTFT, ours MTP | 53 ms | 81 ms | 96 ms | 124 ms |

¹ 2026-12-16, same image, prompt and settings, another pod (1 / 4 streams that day: 134.7 / 259.6).

Decode: Mia does not publish their prompt. Ours is "write a long, detailed story about a lighthouse
keeper", 1,024 tokens a stream, which drafts poorly (about half of the drafted tokens accepted).
With DFlash2 at one stream, a code prompt ("Python Fibonacci function") gives 246-268 tok/s
(0 to +9 %) and an explanation ("GPU matrix multiplication") 184-201 tok/s (-25 to -18 %); see
[Why decode is below Mia's table](#why-decode-is-below-mias-table).

### Why decode is below Mia's table

- **Update 2026-12-16:** on fixed standard prompts DFlash2 matches Mia's prose and beats their code
  figure; the engine step itself is 3.9 ms slower. See [Speed test (2026-12-16)](#speed-test-2026-12-16).
- **The prompt.** Drafted decode speed follows how predictable the text is. One stream with DFlash2:
  a long story 127-135 tok/s, "explain GPU matrix multiplication" 184-201, "Python Fibonacci
  function" 246-268 (Mia's table: 245.5). Thinking and temperature change little.
- **Rounds are about 30 % slower than Mia's notes**: 14.4 ms a DFlash2 round at one stream
  ([mia_dec.py](scripts/mia_dec.py)), against roughly 11 ms in their notes from an older engine build.
  `TF_GLM_PROF=1` puts 4.3 ms of a 12.4 ms round in the routed experts and only 1.3 ms in the
  exchanges between the GPUs, so the GPU pair (on two CPU sockets here) is not the main cause.
  Tried without gain: `TF_GLM_L2PF=1` (+1.5 % round time) and pinning each rank to its GPU's CPU
  socket (no change). Details: [results/dec/](results/dec/).

### Speed test (2026-12-16)

Second pod, same machine type and image (`g2bee9bf`), ECC on, both cards in P0 under load at 200-280 W
of 600 W. [scripts/bench.py](scripts/bench.py) `--standard`, so every figure is the engine's own and
the prompts are fixed ([Comparable speed test](#comparable-speed-test)). Pod time 2 h 10 min, about
$11.50. Raw results: [results/std-dflash2/](results/std-dflash2/),
[results/dflash2-prefill-streams/](results/dflash2-prefill-streams/), [results/std-none/](results/std-none/),
[results/std-none-headq8/](results/std-none-headq8/), [results/std-none-sys/](results/std-none-sys/).

| Standard prompts, one stream, DFlash2 | ms a round | tokens a round | tok/s | Mia |
|---|---:|---:|---:|---:|
| MT-Bench (prose) | 15.35 | 2.83 | 184.6 | 185 (prose) |
| Translation | 15.91 | 3.49 | 219.3 | |
| Summarisation | 16.58 | 3.36 | 202.6 | |
| QA | 14.62 | 2.49 | 169.9 | |
| GSM8K maths | 17.35 | 4.63 | 266.9 | |
| RAG | 15.88 | 2.98 | 187.8 | |
| HumanEval (code) | 23.74 | 11.17 | 470.5 | 302 (code) |
| All 56 | 16.05 | 3.38 | 210.4 | |

| Plain step, `DRAFTER=none` (512 tokens, 3 runs) | ms a step | tok/s |
|---|---:|---:|
| Mia's notes (91 patches, older engine) | 7.05 | 142 |
| Mia's notes, no patches, 400 W | 9.37 | 107 |
| Ours, `HEAD=bf16` (default), GPUs on one CPU socket (NODE) | 10.96 | 91.3 |
| Ours, `HEAD=q8` | 10.63 (-0.33) | 94.1 |
| Ours, `HEAD=bf16`, GPUs on two sockets (SYS), after a restart moved the pod | 10.80 | 92.6 |

All 56 standard prompts give the same plain step within ±0.2 ms, so the text does not change it.

Prefill, fit up to 40K prompt tokens: 34 ms fixed and 5,545 tok/s a further token (Mia: 102 ms and
6,086). 1K: 4,984 tok/s, 4K: 5,125, 16K: 5,422, 64K: 5,568.

What it shows:

- **In use, DFlash2 matches Mia**: prose 184.6 against their 185 tok/s, code 470.5 against 302. Yesterday's
  "30 % behind" came from the prompts and timing through the proxy, not the engine. Our drafter takes
  more tokens a round, which makes up for the slower rounds.
- **The engine step is 3.9 ms slower than their notes** (10.96 against 7.05 ms). Not the GPU link (NODE
  and SYS within 0.2 ms), not power (under half the limit), not the memory P-state (P0). Ours is close
  to their unpatched 9.37 ms, so the difference is most likely their later engine work (91 patches against
  the 16 in their published recipe). Closing it means porting engine patches, not changing settings.
- **The 120 ms extra prefill cost a request is gone**: it was the proxy and client timing. What is left
  is about 9 % less prefill speed a token.
- **`HEAD=q8`** saves 0.33 ms a step (3 %), Mia's note says 2-4 %. Small and safe; not made the default.
- **Fewer routed experts does not work** (`scripts/set_topk.sh 6`): the engine no longer recognises the
  checkpoint's layout, tries to load all 163.6 GiB onto one card ("do not fit the 90.4 GiB the CUDA
  memory budget grants") and the pod restarts in a loop until `restore`. It needs engine changes.
- **Without a drafter, more streams add nothing**: 1, 2 and 4 streams all total about 90 tok/s.

Lessons for the next run:

- `runpodctl pod update --env` **merges** into the pod's variables: a key left out keeps its old value.
  Set every changed key explicitly (`HEAD=bf16` to go back).
- Each `update` restarts the whole pod: about 6 minutes, and the SSH port changes (read it again with
  `runpodctl pod get`). It may also move the pod to another GPU pair on the same machine.
- A first start on a new machine pulls the image for about 10 minutes before the model download.

Open for a next run:

- ~~The new image's `CONTEXT=auto` fix~~: tested 2026-12-19 (1M refused, retried at 662,528, LIVE).
- ~~`DENSE=q6` / `q4` step time with a quality check~~: done 2026-12-20, see [Step time](#step-time-2026-12-20).
- ~~The 9 % prefill rate~~: the 1210 engine is 24-59 % faster than the 16-patch one, see Prefill tuning.
- Where Mia's 7.05 ms comes from: their table is from 2026-11-01, an older TensorFold (`f350cd3e`) with 91-111
  patches; see [Step time](#step-time-2026-12-20).

### Prefill tuning (plan; results below)

[runpod-deepseek-v41-flash](https://github.com/AWolf81/runpod-deepseek-v41-flash#prompt-processing-prefill-since-v021)
made prompts 2.4× faster with pinned RAM and a larger `-ub`. Neither applies here: llama.cpp there copied the
experts it keeps in system RAM to the GPU for every ubatch, while TensorFold keeps the whole model on the two GPUs.
We are already at 6,100-6,200 tok/s from 32K up (above Mia's table). What TensorFold 1.3.0 (our pin `81de26f`)
offers instead, all as pod variables (every `TF_*` reaches both ranks; restart to apply):

| Setting | What it does | Expected | Cost |
|---|---|---|---|
| `TF_GLM_CHUNK_SOLO=4096` | A prompt pass takes 4,096 rows instead of 2,048 while no other stream decodes, so each routed expert is read half as often. The closest thing to llama.cpp's `-ub`. Replaces the paired steps (`TF_GLM_PROMPT_PAIR`, on by default) | TensorFold's table, TP=2, XSFP4 weights: first token 6-7 % sooner at 8K-128K. With NVFP4 on two GB10s it was 12-14 % *slower*, so our EXL3 weights need their own test | 1.92 GiB more a GPU for the whole run, taken from the KV pool and prompt cache (RunPod's cards leave about 6 GiB): `CONTEXT=524288` may no longer fit. A short request arriving during a long prompt waits about 1.2 s longer for its first token. Warm turns and decode unchanged |
| `TF_GLM_OVERLAP_PIECES=1` / `2` (default 3) | How many row pieces a chunk's exchanges between the GPUs are cut into | Mia's [OPUS-v2 §5.3 P1](https://github.com/MiaAI-Lab/GLM-5.3-Flash-2x-RTX-PRO-6000-TensorFold/blob/main/docs/OPUS-v2.md): +1.5-4 % (the default was chosen before pairing hid the exchanges) | none; same answers |
| `TF_GLM_INDEX_CUDA=scores` | Indexer scores on the GPU kernels only | Mia P5: part of +0.5-1.5 % | none |
| `TF_GLM_REQUEST_STARTS=1` | For chats and agents: cuts prompt passes at message starts, so the next turn resumes at the end of the previous history instead of the last 2,048-row point (Mia: about 16 % of each re-prefilled turn is that tail) | shorter warm-turn first token; does nothing for a cold prompt | not with `TF_KV_SHARE` or `LEARN_GIB`; needs a multi-turn test `bench.py` does not have yet |

Not worth a run here: power caps (Mia's largest lever, +4.7 %, is lifting GPU0's cap from 400 W; ours are uncapped at
600 W), `PREFILL_SHARE` (only splits time between a long prompt and other streams' decode, no faster alone),
`W8A8=1` (+4-6 %, but failed Mia's quality gate) and the remaining items in their §5.3, which are engine changes.

Run, one pod, about an hour (~$6): for each row, `runpodctl pod update <id> --env` with **every** key of the table
(it merges: `TF_GLM_CHUNK_SOLO=2048`, `TF_GLM_OVERLAP_PIECES=3` and `TF_GLM_INDEX_CUDA=1` are the defaults), wait for
LIVE, note rank 0's KV pool and prompt cache line, then

```bash
scripts/bench.py --label pf-<setting> --prefill 4096 16384 65536 131072 --streams
```

1. baseline; 2. `TF_GLM_CHUNK_SOLO=4096` (with `CONTEXT=auto` if 524288 no longer fits); 3. `TF_GLM_OVERLAP_PIECES=2`;
4. `=1`; 5. the best of these with `TF_GLM_INDEX_CUDA=scores`. Keep a setting only if it gains on two fresh starts.

#### What Mia did on the DGX Spark (checked 2026-12-19)

Two GB10s at TP=2, same TensorFold commit as ours (`81de26f6`):

| Recipe | Weights | Prefill 4K / 32K / 256K | How |
|---|---|---|---|
| [GLM-5.3-Flash-DGX-Sparks-1104](https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104) | EXL3 4bpw (`mcg`, ours) | 1,601 / 1,801 / 1,708 tok/s | `ABSORB_MMA=1` +8 % and 4,096-row chunks +7 %, both same answers; `W8A8` +10.5 % rejected (one of ten answers wrong). Both are built into TensorFold 1.3.0 now (chunk pairing is on by default; `TF_GLM_ABSORB_MMA` and `TF_GLM_W8A8` are no longer read, so our entrypoint's exports do nothing) |
| [GLM-5.3-Flash-1210-DGX-Spark](https://github.com/MiaAI-Lab/GLM-5.3-Flash-1210-DGX-Spark) | EXL3 **2.5bpw `mul1`** (new codebook) | **2,900 / 3,008 / 2,803 tok/s** (+64-81 %) | 96 engine patches instead of 16: prompt kernels on **FP8 tensor cores** (`QMMA.16832`) for the routed experts' gate/up and down, the dense linears (`pfdense`) and MLA attention, larger tiles, zero-copy BF16 partials, solo 4,096-row passes, a KDA prefill rework, GB10 cost tables |

The 1210 jump is an engine rebuild with a new checkpoint, not settings:
- It needs the `mul1` weights. For 4 bits that is [Mia-AiLab/GLM-5.3-Flash-EXL3-v2-4bpw](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-v2-4bpw)
  (MIT, ~150 GiB); most of the FP8 kernels are written for the 2.5-bit experts, and Mia publishes no TP=2 4bpw
  prefill figure. Part of the +64 % is the smaller weights.
- The FP8 kernels round the activations to E4M3. That is a numeric change of the kind `W8A8` was rejected for, so it
  needs a quality check (NLL, needles, tool calls) before use.
- The kernels compile for any card from `sm_89` up, so RTX PRO 6000 (`sm_120`) builds them, but their tiles and the
  DFlash2 cost tables are tuned for GB10 (48 SMs against our 188), and the TP=2 path was written for two boxes over
  RoCE. Its first releases broke tool calls and deadlocked on 127-row pieces (fixed in 0094-0096).
- Where it would help: Mia's [OPUS-v2 §5.2](https://github.com/MiaAI-Lab/GLM-5.3-Flash-2x-RTX-PRO-6000-TensorFold/blob/main/docs/OPUS-v2.md)
  puts about 75 % of a prompt chunk on RTX PRO 6000 in exactly these kernels (expert dequant 36 %, W8A16 linears 28 %,
  attention 11 %).

As an experiment: a second image built from the 1210 patch stack with `SM=120`, serving the v2-4bpw weights, tested
with `bench.py --prefill`, the needle and tool tests and an NLL comparison against today's image. Only after the
settings run above, and only if a quality check is part of it.

#### Results: settings A/B (2026-12-19)

[scripts/prefill_tune.sh](scripts/prefill_tune.sh), stock image, `mcg` checkpoint, two fresh starts a setting, the
mean of both (tok/s, engine figures; raw: `results/pf-*`):

| Setting | 4K | 16K | 64K | 128K |
|---|---:|---:|---:|---:|
| baseline (engine defaults) | 5,222 | 5,868 | 6,170 | 6,216 |
| `TF_GLM_OVERLAP_PIECES=1` | 5,136 (-1.6 %) | 6,038 (+2.9 %) | 6,371 (+3.3 %) | 6,405 (+3.0 %) |
| `TF_GLM_OVERLAP_PIECES=2` | 4,901 (-6.1 %) | 5,911 (+0.7 %) | 6,287 (+1.9 %) | 6,360 (+2.3 %) |
| `TF_GLM_INDEX_CUDA=scores` | 5,233 (+0.2 %) | 5,878 (+0.2 %) | 6,155 (-0.2 %) | 6,168 (-0.8 %) |
| `TF_GLM_CHUNK_SOLO=4096` | 5,136 (-1.6 %) | 5,361 (-8.6 %) | 5,502 (-10.8 %) | 5,542 (-10.8 %) |

Only `TF_GLM_OVERLAP_PIECES=1` gains, about 3 % from 16K up (not made the default yet). 4,096-row solo passes are
about 11 % slower on our EXL3 weights and shrink the window to 496K. Settings alone are worth a few per cent.

#### Results: Mia's 1210 engine on our checkpoint (2026-12-20)

Experimental image `61ef814d790a-c62c185a28ea-gace6ad5-p1210`, built from branch
[`exp/p1210-prefill`](https://github.com/AWolf81/runpod-glm-v53-flash/tree/exp/p1210-prefill): Mia's 96-patch 1210
Spark stack with `SM=120`, plus our patch 0097. Same `mcg` 4bpw checkpoint as the main image (the v2-4bpw `mul1`
weights are not tried yet). [scripts/exp_p1210.sh](scripts/exp_p1210.sh), MTP drafter; raw: `results/x-*`.

| Prefill, tok/s | 4K | 16K | 64K | 128K |
|---|---:|---:|---:|---:|
| Main image (baseline above) | 5,222 | 5,868 | 6,170 | 6,216 |
| 1210, FP8 prompt kernels off (1 start) | 5,899 (+13 %) | 8,359 (+42 %) | 7,995 (+30 %) | 8,574 (+38 %) |
| 1210, FP8 prompt kernels on (mean of 2 starts) | 6,479 (+24 %) | 8,874 (+51 %) | 9,787 (+59 %) | 9,594 (+54 %) |

| Decode, standard prompts | ms a round | tok/s |
|---|---:|---:|
| Plain step (`DRAFTER=none`), main image | 10.96 | 91.3 |
| Plain step, 1210 FP8 on | **9.81** (-1.15) | 101.9 |
| MTP, 1210 FP8 on, all 56 prompts | 15.25 | 213.2 (HumanEval 444.6) |

Checks on 1210 with FP8 on: needle at 60K and 128K 3/3 each, tool calls pass. Not done yet: an NLL comparison
against the main image and the second FP8-off start.

**A crash in Mia's 1210 stack, fixed here:** at TP=2 both ranks stop with `BadChunk` when a prompt ends with a
2,049-2,303-token tail after the paired 8,192-row steps and the prompt cache puts no mark at its end (long
prompts whose state is over the cache budget), e.g. a 59,521-token prompt. Reproduced, and fixed by our patch 0097
(rank 0 takes no solo step with 4,096 rows or fewer left while pairs are on); the 59.5K case now passes. Not yet
reported to Mia.

What it shows: the 1210 engine work is the big lever, not settings: +24 % at 4K to +59 % at 64K, and 1.15 ms off
the plain step even without the FP8 kernels' decode paths. Next: the NLL quality check, then the `mul1` v2-4bpw
checkpoint (deletes the volume's model, ~150 GiB download), then decide whether 1210 becomes the main image.

### Step time (2026-12-20)

One pod, [scripts/exp_step.sh](scripts/exp_step.sh): each configuration a restart, then the plain step (`DRAFTER=none`,
512 tokens, 3 runs, and all 56 standard prompts) and the new quality check [scripts/nll.py](scripts/nll.py): the 56
standard prompts scored with the engine's own `prompt_logprobs` (12,279 tokens), compared token by token. Raw:
`results/s-*`. About 1 h 25 min, ~$7.60.

| Configuration | Plain step | tok/s | NLL change | Same top choice |
|---|---:|---:|---:|---:|
| Main image (16 patches) | 10.94 ms | 91.4 | reference | |
| 1210 image, FP8 on (`HEAD=bf16`) | 9.81 ms | 101.9 | -0.02 % | 98.2 % |
| + `HEAD=q8` (new default) | 9.61 ms | 104.1 | 0.00 % ¹ | 99.9 % ¹ |
| + `DENSE=q6` | 9.48 ms | 105.4 | -0.59 % ¹ | 97.8 % ¹ |
| + `DENSE=q4` | 9.34 ms | 107.0 | +0.98 % ¹ | 95.5 % ¹ |

¹ against the 1210 image with `HEAD=bf16`. The FP8 kernels change the numbers about as much as `DENSE=q6` does,
and neither moves the NLL beyond noise; `DENSE=q4` does (+1 %), for 0.14 ms.

With DFlash2 the 1210 image gives 213.7 tok/s on the standard prompts (13.71 ms a round, HumanEval 517), the same as
MTP (213.2), and fits only 393,216 tokens at `PARALLEL=4` (the first start at 524,288 was refused). MTP stays the
default.

`TF_GLM_PROF=1` on the 1210 image, one row a step (`results/s-1210-prof/prof.txt`), in ms: routed experts 2.55,
KDA 2.28, router 1.48, MLA 1.0-1.9 (grows with the position), exchanges between the GPUs (`gather_a` + `gather_b`)
1.8, head 0.43, dense 0.21, shared 0.19. Wall time equals GPU time (10.17 against 10.12 ms), so the GPU never
waits for launches: CUDA graphs would not help; the time is in the kernels themselves.

**Mia's 7.05 ms is from another engine.** Their README's performance table and `docs/handoff.md` (7.05 ms, 185 / 302
tok/s) date from 2026-11-01: TensorFold `f350cd3e` with 91 patches (111 by 2026-11-12). On 2026-11-20 they moved the
recipe to TensorFold 1.3.0 (`81de26f6`) with 13-16 patches, saying most of the stack is upstream now, and did not
measure the table again (their changelog gives 124.3 tok/s thinking off, 249.7 thinking on, prompts not stated). We
build 1.3.0, so the 7.05 ms has never been measured on the engine we run. To compare like with like, the old stack
(their commit `9f1b334`, "main matches the deployment's stack", or `fc1ee3a`) can be built and timed on the same pod.

### One-host P2P gather (2026-12-20)

The profile above puts 1.8 ms a step in the exchanges between the GPUs. TensorFold 1.3.0 sends every one of them
(about 90 a step) through NCCL: its only faster path is RoCE verbs between two boxes, which a RunPod pod does not
have. Mia's old RTX engine had a one-shot gather by CUDA IPC peer stores (their patch 0034, 3.3 µs a gather). Patch
[0098](patches/engine-extra/README.md) ports it onto 1.3.0 and the 1210 stack. One pod, `HEAD=q8`, no drafter,
[scripts/exp_p2p.sh](scripts/exp_p2p.sh), raw: `results/p-*`. About 45 min, ~$4.

| Exchanges | Plain step (512 tokens) | All 56 standard prompts | NLL against NCCL |
|---|---:|---:|---|
| NCCL, defaults (`TF_GLM_P2P_GATHER=0`) | 9.44 ms | 9.31 ms | reference |
| NCCL with `NCCL_PROTO=LL NCCL_ALGO=Ring NCCL_MAX_NCHANNELS=2` | 8.97 ms | 8.83 ms | |
| **P2P gather (0098, default)** | **8.68 ms** | **8.55 ms** | identical (0.000, 100 % same top choice) |
| P2P gather and those NCCL settings | 8.69 ms | 8.55 ms | identical |

- `TF_GLM_PROF=1`: `gather_a` 0.72 -> 0.34 ms, `gather_b` 1.10 -> 0.67 ms a step (1.82 -> 1.01).
- With P2P on, the NCCL settings add nothing; they are not set by default (the LL protocol may slow the large prompt
  exchanges NCCL still carries). They help only where P2P cannot map the other GPU's memory.
- MTP on the standard prompts: **229.8 tok/s** overall (213.2 without 0098), MT-Bench prose 209.7, HumanEval 474.8
  (Mia's table: 185 prose, 302 code).
- Prefill with P2P on: 4K 6,727, 16K 9,245, 59.5K 9,958 tok/s; the 59.5K case that crashed the unfixed 1210 stack ran
  clean.

The plain step is now 8.55-8.68 ms against the 7.05 ms of Mia's old engine on their cards. In use (MTP, standard
prompts) it is ahead of their published table for both prose and code.

Next: [docs/step-plan.md](docs/step-plan.md), the plan from 8.68 ms to 7 ms or below.

### Phase 0: decode switches, kernel profile, answer correctness, OpenCode (2026-12-21)

One pod, image `g927e313` (`gb6dd779` for the profile and the MTP pass), about 2.4 h, ~$13.
[scripts/exp_sweep.sh](scripts/exp_sweep.sh), raw: `results/sw-*`.

**Decode switches** (tuned upstream on GB10; plain step, `DRAFTER=none`, `HEAD=q8`, P2P gather on). None is faster
than the defaults by the 0.1 ms that would make it a default:

| Pass | Plain step | 56 standard prompts | NLL against base |
|---|---:|---:|---|
| **base (defaults)** | **8.86 ms** | **8.72 ms** | reference |
| `TF_EXL3_GATEUP_SK=2` / `=4` | 8.83 / 8.83 | 8.73 / 8.67 | identical |
| `TF_GLM_HC_MMA=0` | 8.90 | 8.80 | -0.37 %, 98.4 % same top choice |
| `TF_GLM_KDA_PAD=1` / `TF_EXL3_GROUP_BM=0` | 8.98 / 9.01 | 8.72 / 8.81 | identical |
| `TF_GLM_HC_DEC_FUSE=0` / `TF_GLM_KDA_DECODE_WIDE=0` | 9.05 / 9.19 | 9.03 / 8.99 | identical |
| `TF_GLM_MLA64=0` | 9.32 | 9.01 | -0.34 %, 98.35 % |
| `TF_EXL3_GATEUP_SK=1` | 9.76 | 9.57 | identical |
| `TF_GLM_L2PF=1` | 10.34 | 10.43 | identical |

**Kernel profile** (Nsight Systems, one 128-token request, rank 0, `results/sw-nsys/`): 8.97 ms and 1,310 kernels a
token. The engine chains its kernels with dependent launches (PDL): each starts early and waits for the one before,
and that wait counts as its duration. So each kernel is charged the time from the previous kernel's end to its own
end (`r0_completion.json`; an even split of overlapping kernels, `r0_share.json`, overstates the waiting ones). The
floor is the weight bytes a token reads on one rank at the card's 1.79 TB/s (shapes from the checkpoint):

| Part of a token | ms | Kernels | Floor | Of peak |
|---|---:|---:|---:|---:|
| Dense q8 matmuls + reduces (`glm_mm8_16`, `glm_mm_reduce`) | 3.17 | 435 | 2.37 (3.9 GB + LM head) | ~75 % |
| Routed experts (EXL3 grouped gate/up, down, epilogues) | 2.63 | 297 | 1.18 (2.12 GB) | **45 %** |
| Hyper-connections | 0.99 | 182 | | |
| P2P gather | 0.69 | 94 | | |
| Router and top-k | 0.57 | 96 | | |
| MLA | 0.46 | 77 | | |
| KDA (the recurrence; its projections are dense matmuls) | 0.33 | 103 | | |

The big dense matmuls already read at 1.45-1.6 TB/s (81-89 %). The routed experts' down projection is the weakest:
23.6 µs a layer against a 9.4 µs floor, because it launches 256 blocks of 128 threads (tuned for GB10's 48 SMs) on
188 SMs. Patch [0099](patches/engine-extra/README.md) adds switches to split it.

**With MTP** (`results/sw-mtp/`): standard prompts 227.0 tok/s overall (MT-Bench 209.2, HumanEval 474.5), as on
2026-12-20. Story prompt at 1-4 streams: 160 / 221 / 260 / 283 tok/s. The 56 standard prompts through 2 / 3 / 4
workers at once (`bench.py --standard-streams`, client-side through the RunPod proxy): 232 / 181 / 220 tok/s; a first
2-worker pass gave 123 and was not repeatable, so these need a repeat before they are compared with anything.

**Answer correctness** ([scripts/correctness.py](scripts/correctness.py), MTP, greedy, thinking off,
`results/sw-correct/`): HumanEval pass@1 **94.5 %** (155/164), GSM8K **98.0 %** (196/200).

**OpenCode** ([scripts/opencode_test.sh](scripts/opencode_test.sh), `results/sw-oc-pod/`): one run counted. The agent
fixed the module with three edits in its first seconds; visible tests 5/5, hidden tests 5/5, tests untouched; it
reported done after ~80 s. It did not end by itself: the test's bash rules ended with `"*": "deny"`, and OpenCode
applies the last matching rule, so pytest was denied as well; the agent handed the test run to a subagent, which looped
on `grep` until stopped. Fixed in the script (deny first, then the allows; no subagents; no Claude Code files or
external skills). OpenCode also needs about 5 GB of RAM: `POD_LOCAL=1` runs it on the pod.

### Phase 1: the routed experts' K slices (2026-12-21)

Patch [0099](patches/engine-extra/README.md), image `g9e517ee`, one pod, `PREFIX=s1` passes of
[scripts/exp_sweep.sh](scripts/exp_sweep.sh), raw: `results/s1-*`. Plain step (`DRAFTER=none`, `HEAD=q8`, P2P on):

| Pass | Plain step | 56 standard prompts | NLL against base |
|---|---:|---:|---|
| base (defaults: gate/up 4 slices, down 1, fused) | 8.77 ms | 8.64 ms | reference |
| **`TF_EXL3_DOWN_SK=2`** | **8.51 ms** | **8.35 ms** | identical (0.000, 100 % same top choice) |
| `TF_EXL3_DOWN_SK=4` | 8.60 | 8.45 | identical |
| `TF_EXL3_DOWN_SK=8` | 8.81 | 8.70 | identical |
| `TF_EXL3_GATEUP_SK=8` | 8.97 | 8.81 | identical |
| `TF_EXL3_DOWN_SK=4` + `TF_EXL3_GATEUP_SK=8` | 8.80 | 8.66 | identical |

- Two down slices save 0.26 ms a token (3 %), bits unchanged. More slices cost more in the slice sum than they
  gain; gate/up is best at its default 4.
- OpenCode on the same pod (fixed config, `POD_LOCAL=1`, MTP, `results/s1-oc/`): **3/3 solved**, visible tests 5/5,
  hidden tests 5/5, tests untouched, each run ending by itself. Each run: read both files, one edit, `python -m
  pytest` (not on the pod), `python3 -m pytest` (5 passed), a summary; 6 requests, ~34K prompt tokens (22-27K from
  the prompt cache), ~420 output tokens at 250-259 tok/s, 3.5-4.0 s of server time. Runs 2 and 3 took 8.4 and 8.7 s
  end to end; run 1 took 137 s, most of it OpenCode's first start on a fresh pod.
- `TF_EXL3_DOWN_SK=2` is now the entrypoint default. Next: the down's tile and grid and the expert epilogues
  ([docs/step-plan.md](docs/step-plan.md)).

### Manual chat test (2026-12-21)

Five hand-picked prompts on a pod from the public template, through Open WebUI, thinking at `high`:
[results/manual-chat-2026-12-21](results/manual-chat-2026-12-21/README.md). Maths with a proof: correct (12.4K
tokens, 60 s). Poem without the letter "e": one "e" slipped in. A Snake game in one HTML file: correct, every
requirement met ([code](results/manual-chat-2026-12-21/snake.html), playable below). A cost estimate: right maths on an
unstated reading of the price. A pelican in a data centre: a good scene in 48 s, though the pelican floats above its
bike.

[![Edit flamboyant-frost](https://codesandbox.io/static/img/play-codesandbox.svg)](https://codesandbox.io/p/sandbox/brave-bird-w9lyck)

### Pelicans

Axel's prompt ([prompts/pelican.txt](prompts/pelican.txt)), thinking off. MTP run 3 kept writing to
the 32K token limit and its SVG does not render.

| `mtp` 1 | `mtp` 2 | `mtp` 4 |
|---|---|---|
| <img src="results/mtp-ctx512k/pelican-1.svg" width="260"> | <img src="results/mtp-ctx512k/pelican-2.svg" width="260"> | <img src="results/mtp-ctx512k/pelican-4.svg" width="260"> |
| **`dflash2` 1** | **`dflash2` 2** | |
| <img src="results/dflash2-ctx512k/pelican-1.svg" width="260"> | <img src="results/dflash2-ctx512k/pelican-2.svg" width="260"> | |
| **`none` 1** | **`none` 2** | |
| <img src="results/none-ctx512k/pelican-1.svg" width="260"> | <img src="results/none-ctx512k/pelican-2.svg" width="260"> | |

**Highest effort** (2026-12-21, `results/s1-pelican-xhigh/`): thinking on at `xhigh` (the checkpoint's "Reasoning
Effort: Max"), MTP, replies up to 131,072 tokens, two runs; beside DeepSeek-V4.1-Flash-1214 with DSpark at effort
100 on the same 2× RTX PRO 6000 ([runpod-deepseek-v41-flash](https://github.com/AWolf81/runpod-deepseek-v41-flash),
llama.cpp, UD-Q2_K_XL):

| | GLM-5.3-Flash run 1 | GLM-5.3-Flash run 2 | DeepSeek-V4.1-Flash + DSpark |
|---|---:|---:|---:|
| Output tokens (of them thinking) | 73,432 (62,596) | 63,501 (54,436) | 68,205 |
| Time | 360 s (6.0 min) | 316 s (5.3 min) | 1,232 s (20.5 min) |
| Decode | 204.0 tok/s | 201.2 tok/s | 55.4 tok/s |
| Drafts accepted | 58 % | 58 % | 42 % |
| Cost at $5.38/hr | $0.54 | $0.47 | $1.86 |
| SVG complete | yes | yes | yes |

| GLM-5.3-Flash `xhigh` run 1 | GLM-5.3-Flash `xhigh` run 2 | DeepSeek-V4.1-Flash + DSpark, effort 100 |
|---|---|---|
| <img src="docs/pelican-glm53-xhigh-1.svg" width="260"> | <img src="docs/pelican-glm53-xhigh-2.svg" width="260"> | <img src="docs/pelican-deepseek-v41-flash-1214-effort100.svg" width="260"> |

At the same amount of thinking, GLM-5.3-Flash draws its pelican about 3.6 times as fast and for about a quarter of
the cost, and both of its pelicans are very good: a white pelican on a red diamond-frame bike with spoked wheels and
a chain, legs on the pedals, an RTX 4090 strapped to its back. Run 1 has the more detail (a night scene with moon,
glowing card with spinning fans, rim light, speed lines); its SVG has a `viewBox` but no `width`/`height`, and some
speed lines and road marks lie outside the viewBox, so opened on its own in a browser it fills the window and shows
them past the picture's edges. Run 2 is a clean daylight scene that stays inside its box.

## Test plan

Done on 2026-12-15, see Results: `DRAFTER=mtp` (the licence-safe drafter) for T1-T6 and T8-T9,
then `none` and `dflash2` for T7. To repeat a run:

```bash
export BASE_URL=https://<pod-id>-8000.proxy.runpod.net TENSORFOLD_API_KEY=... POD_SSH="root@<ip> -p <port>"
scripts/axel_suite.py --label <label> --repeat 4 pelican short tools
scripts/axel_suite.py --label <label> needle --needle-tokens 60000 128000 256000
scripts/bench.py --label <label>
U=$BASE_URL scripts/mia_dec.py <label>
```

### Comparable speed test

Drafted decode speed depends on the text, so a tok/s figure on one prompt compares poorly with
another setup. `scripts/bench.py --standard` reports the two parts separately, from the engine's own
`done` lines:

- **ms a round**: the engine and the hardware. With `DRAFTER=none` a round is one token, so this is the
  plain decode step (Mia's notes: 7.05 ms).
- **tokens a round**: the drafter and the text. tok/s = tokens a round / ms a round.

It runs, at one stream, temperature 0 and thinking off:

1. **hardware**: ECC, clocks (also sampled under load), power limit, P-state, PCIe link, topology, CPU and
   the engine's settings line, so two runs can be told apart;
2. **step**: one fixed prompt, 512 tokens with `ignore_eos`, three times;
3. **standard prompts**: [prompts/standard.jsonl](prompts/standard.jsonl), 56 fixed prompts:
   8 from each of [Spec-Bench](https://github.com/hemingkx/Spec-Bench)'s six groups (MT-Bench,
   translation, summarisation, QA, GSM8K maths, RAG), the shared prompt set of speculative-decoding papers,
   plus 8 [HumanEval](https://github.com/openai/human-eval) functions for code; up to 512 tokens each;
4. **prefill** (with `--prefill`): random words, plus a straight-line fit up to 40K prompt tokens into a
   fixed cost a request and a rate a further token (ours on 2026-12-16: 34 ms and 5,545 tok/s;
   Mia's table: 102 ms and 6,086 tok/s).

```bash
scripts/bench.py --label std-dflash2 --standard                       # everything: hardware, step, standard, prefill, streams 1-4
scripts/bench.py --label std-none --standard --prefill --streams      # a bare --prefill / --streams SKIPS that part
scripts/bench.py --label pf --prefill 1024 4096 16384 --streams 2 3   # chosen sizes / stream counts only
```

TensorFold's own `tensorfold-native benchmark` (community-v2 code and chat fixtures, five repeats,
[docs](https://github.com/ashhart/TensorFold/blob/main/docs/community-benchmarks.md)) is the other
common yardstick; on the pod it can attach to the running server with `--server http://127.0.0.1:8000
--model-id GLM-5.3-Flash --backend cuda`.

Speed experiments that need no rebuild, each applied with a restart (about 6 minutes, see the lessons above):

- `HEAD=q8` (LM head at 8 bits) and `DENSE=q6`/`q4` (dense linears; Mia measured q4 at 1.06 ms less a
  step, with a quality risk): pod environment, `runpodctl pod update --env` (merges: give every changed key).
  `HEAD=q8` measured: -0.33 ms a step. `DENSE` not measured yet.
- Fewer routed experts a token (the model's own is 8). **Does not work with this engine** (2026-12-16:
  6 experts fails to load, see the speed test); kept for a later engine:
  `POD_SSH=... scripts/set_topk.sh 6`, restart, measure, then `scripts/set_topk.sh restore` and restart.
  It edits `num_experts_per_tok` in the checkpoint's `config.json` on the volume, keeping the original as
  `config.json.orig`; the entrypoint warns at start while it is not 8. Answers change: never leave it set.

The quality-changing ones need a quality check before any further use.

## License

[MIT](LICENSE) for the files in this repo. Mia's recipe and TensorFold are Apache-2.0; the weights
and the drafter have their own licences, see [THIRD_PARTY.md](THIRD_PARTY.md).
