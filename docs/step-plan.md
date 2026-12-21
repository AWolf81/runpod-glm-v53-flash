# Plan: the plain decode step from 8.68 ms to 7 ms or below

Written 2026-12-20. The plain step (`DRAFTER=none`, one row, `HEAD=q8`) is 8.68 ms on RunPod's 2x RTX PRO 6000 Server
Edition with the 1210 engine stack plus our patches 0097 and 0098. Mia's 7.05 ms comes from her older 91-patch engine
(TensorFold `f350cd3e`, 2026-11-01) on workstation cards capped at 400 W; it was never measured on TensorFold 1.3.0.

## Where the gap is

`TF_GLM_PROF=1`, one row a step, P2P gather on (`results/p-prof/prof.txt`), against Mia's per-category breakdown of
her old engine (`docs/glm-v2.md` in her RTX recipe, the 66-patch nsys scaled to 7.05 ms). The two group kernels
differently, so the gaps are rough; the profiler itself adds about 0.6 ms.

| Part of a step | Ours | Mia (old engine) | Gap |
|---|---:|---:|---:|
| Routed experts (EXL3 grouped) | 2.54 ms | ~1.85 | ~0.7 |
| Attention: KDA (2.26) + MLA (1.3-1.7, grows with the position) | ~3.6 | ~2.85 (projections + core) | ~0.7 |
| Exchanges between the GPUs (`gather_a` + `gather_b`) | 1.01 | ~0.5 (incl. waits) | ~0.5 |
| Router bucket (post-attention norms + router + select) | 1.48 | ~1.35 | ~0.1 |
| LM head | 0.23 (q8) | ~0.37 (bf16) | ahead |

A likely common cause: the 1210 stack's decode tiles and cost tables were tuned on GB10 (48 SMs); our cards have 188.

## Phases

Every change ships only bit-identical (or NLL unchanged by `scripts/nll.py`), measured on a pod, with an off switch.
Kernels are compiled and checked locally first (RTX 5060 Ti, the same sm_120; CUDA 13.0 from pip, see below).

| Phase | What | Expected | Effort | Pod |
|---|---|---:|---|---:|
| 0. Measure | Per-kernel timeline of a decode step (Nsight Systems, `NSYS=1`) and a sweep of the decode switches tuned on GB10: `scripts/exp_sweep.sh` | 0-0.5 ms from switches; the kernel list for 1-3 | ½ day | ~$8 |
| 1. Routed experts | Grouped EXL3 decode tiles and grids for 188 SMs; Mia's old 0081 (each trellis word read once) and 0082 (the chain as dependent launches) where 1210 has no equivalent | 0.3-0.6 ms | 1-3 days | ~$5 |
| 2. Exchanges | The P2P gather as a dependent (PDL) launch; then each rank's partials stored to the peer from the producing kernel's epilogue (about 90 launches a step fewer) | 0.2-0.5 ms | 1-2 days | ~$5 |
| 3. KDA / MLA decode | The one-row KDA step on more SMs; fused KDA prep/step/out; MLA decode chain. Chosen by phase 0's kernel list | 0.3-0.7 ms | 2-4 days | ~$5 |
| 4. Small glue | Norm and router fusions, if phase 0 shows them | 0.1-0.3 ms | 1 day | |

Odds: 7.5 ms or below likely (phases 0-2); 7.05 or below about even (needs phase 3). Part of the gap may be the
Server Edition's clocks (2.3 GHz under load), which software cannot change.

## Phase 0 run (prepared 2026-12-20, run 2026-12-21: results below)

Image: `ghcr.io/awolf81/runpod-glm-v53-flash:61ef814d790a-6fad826147c8-g927e313-p1210` (the template's since 2026-12-20; it carries the entrypoint's `NSYS=1`). One pod, about
1.5-2 hours (~$8-10):

```bash
set -a; . ./.env; set +a
# create the pod from the template with --image <that tag> and DRAFTER=none, then:
POD_ID=<id> IMG=<that image> SKIP_FIRST_UPDATE=1 scripts/exp_sweep.sh
```

Passes, one restart each, plain step and NLL against `sw-base`: `base`, `nsys` (one 128-token request recorded on
both ranks: `results/sw-nsys/r0_cuda_gpu_kern_sum.csv`, `r1_...`, `r0_cuda_gpu_trace.csv`), `gsk1`/`gsk2`/`gsk4`
(`TF_EXL3_GATEUP_SK`), `gbm0` (`TF_EXL3_GROUP_BM=0`), `kwide0` (`TF_GLM_KDA_DECODE_WIDE=0`), `hcfuse0`
(`TF_GLM_HC_DEC_FUSE=0`), `hcmma0` (`TF_GLM_HC_MMA=0`), `mla64_0` (`TF_GLM_MLA64=0`), `l2pf1` (`TF_GLM_L2PF=1`),
`kpad1` (`TF_GLM_KDA_PAD=1`). A switch that gains 0.1 ms or more on both the step and the standard prompts, with the
NLL unchanged, becomes an entrypoint default. The nsys kernel list is then sorted against Mia's categories to fix the
order of phases 1-3.

Risks: `nsys launch` flags not as expected (the pass fails, the others still run: it is second in the list, so put
it last with `PASSES=...` if it hangs the restart); Nsight Systems missing from the CUDA apt repository (the entrypoint
stops with a clear error under `NSYS=1` only).

## Phase 0 results (2026-12-21)

Raw: `results/sw-*`; summary in the README ("Phase 0").

- Base 8.86 ms (8.68 on 2026-12-20's pod: the same within pod-to-pod spread). **No decode switch gains** the 0.1 ms
  needed (best `TF_EXL3_GATEUP_SK=2/4`, 0.03 ms, noise); `TF_GLM_L2PF=1` +1.5 ms, `GATEUP_SK=1` +0.9 ms. The 0-0.5 ms
  hoped for from switches is 0: the rest must come from kernel work.
- Nsight Systems (`results/sw-nsys/r0_share.json`, time split among overlapping kernels): routed experts 3.06 ms,
  dense q8 matmuls 2.87 (`glm_mm8_16` ~270 launches a token, avg ~35 µs, + `glm_mm_reduce`), KDA 0.76, P2P gather
  0.57, MLA 0.41, hyper-connections 0.36, router 0.35; idle 0.53.
- The dense matmuls were hidden inside the `TF_GLM_PROF` buckets (kda, mla, router) before. They are the second
  target, as large as the experts.

Order of the next phases, by size: (1) routed experts, (1b) the dense `glm_mm8_16` split-K path: tile and split
counts for 188 SMs, the reduce folded into the next kernel, fewer launches, (2) exchanges, idle gaps (0.53 ms) and
launch overhead, (3) KDA. Note: `DENSE=q6` is 0.13 ms faster but costs 0.59 % NLL (2026-12-20), so not a free win.

## Local kernel work (for phases 1-3)

- Engine tree: TensorFold `81de26f6` with the 96 patches and ours applied as commits (scratch clone; recreate with
  `git apply` of `ENGINE_PATCHES_REPO` at `ENGINE_PATCHES_COMMIT` and `patches/engine-extra/*.patch`).
- CUDA 13.0 for sm_120 from pip, all parts pinned to 13.0 (`nvidia-cuda-nvcc`, `-crt`, `nvidia-nvvm`, `-runtime`,
  `-cccl` `==13.0.*`); the driver here is 580 (CUDA 13.0). Zig 0.17.0 from ziglang.org (sha256 from its index).
- The full engine build needs more than the ~5 GB of free RAM here (the Zig compile is killed); compile kernels and
  standalone harnesses locally, and let CI build the image.

## Same pod, after the sweep: a real-life coding test

`scripts/opencode_test.sh` (RUNS=3, `DRAFTER=mtp`, the defaults): OpenCode solves `prompts/opencode/inventory/task.md`
(fix a bug, add a method, make the tests pass) against the pod. Per run: wall time, the agent's tests, 5 hidden tests
it never saw, whether it left the tests untouched, and the server's own figures (requests, prompt and cached tokens,
decode tok/s). OpenCode runs with its own config only (no user config or plugins) and may only edit files and run
pytest, ls and cat in its throwaway folder.

Also on the `DRAFTER=mtp` pass: `scripts/correctness.py --label sw-correct` (about 5-10 min). All 164 HumanEval
problems run against their own tests (in a Docker container without network, on the machine that runs the script)
and the first 200 GSM8K questions, greedy, thinking off: pass@1 and accuracy. A broken engine or setting shows as a
drop; the scoring was checked offline (reference solutions 164/164, wrong code 0/164).

