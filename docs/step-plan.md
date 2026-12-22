# Plan: the plain decode step from 8.68 ms to 7 ms or below

Written 2026-12-20. The plain step (`DRAFTER=none`, one row, `HEAD=q8`) is 8.68 ms on RunPod's 2x RTX PRO 6000 Server
Edition with the 1210 engine stack plus our patches 0097 and 0098. Mia's 7.05 ms comes from their older 91-patch engine
(TensorFold `f350cd3e`, 2026-11-01) on workstation cards capped at 400 W; it was never measured on TensorFold 1.3.0.

## Where the gap is

`TF_GLM_PROF=1`, one row a step, P2P gather on (`results/p-prof/prof.txt`), against Mia's per-category breakdown of
their old engine (`docs/glm-v2.md` in their RTX recipe, the 66-patch nsys scaled to 7.05 ms). The two group kernels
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
- Nsight Systems, 1,310 kernels a token. The kernels are chained by PDL (each starts early and waits), so a kernel's
  duration includes its wait; time is charged from the previous kernel's end to its own (`r0_completion.json`):
  dense q8 matmuls + reduces 3.17 ms (435 kernels), routed experts 2.63 (297), hyper-connections 0.99 (182), P2P
  gather 0.69, router 0.57, MLA 0.46, KDA recurrence 0.33. (A first, even split, `r0_share.json`, overstated the
  waiting kernels.)
- Against the bandwidth floor (weight bytes a token per rank from the checkpoint's shapes, at 1.79 TB/s): dense
  3.9 GB + LM head = 2.37 ms floor, the big matmuls already at 81-89 % of peak; routed experts 2.12 GB = **1.18 ms
  floor against 2.63 ms (45 %)**. Per layer: gate/up 27.2 µs (floor 18.8), down 23.6 µs (floor 9.4).
- The down's grid: 256 blocks of 128 threads (32 column tiles x 8 experts, K unsplit, fused epilogue), sized for
  GB10's 48 SMs; on 188 SMs that is 1-2 blocks a SM, too few loads in flight. The dense side's `split_target = 192`
  is GB10's too, but its big shapes already reach 81-89 %.

Revised order: (1) routed experts: K slices for 188 SMs (patch 0099, switches, next pod), then the down's tile and
grid, the epilogues (about 10 µs a layer in 5 small kernels); (2) dense: the 164 separate `glm_mm_reduce` launches a
token (0.25 ms) folded into their consumers; (3) hyper-connections (0.99 ms in 182 kernels), exchanges; (4) KDA/MLA.
Note: `DENSE=q6` is 0.13 ms faster but costs 0.59 % NLL (2026-12-20), so not a free win.

## Phase 1 run (2026-12-21: `TF_EXL3_DOWN_SK=2` 8.77 -> 8.51 ms, now the default; results in the README)

Needs the image with patch 0099 (built by CI on push). One pod, about 1.5 h (~$8):

```bash
set -a; . ./.env; set +a
# pod from the template with --image <the 0099 image> and DRAFTER=none, the sweep's base env, then:
POD_ID=<id> IMG=<image> PREFIX=s1 SKIP_FIRST_UPDATE=1 PASSES="base dsk2 dsk4 dsk8 gsk8 dsk4gsk8 pelican" scripts/exp_sweep.sh
```

A switch that gains 0.1 ms or more with NLL unchanged (within the 0.0x % that fp32 order gives) becomes an
entrypoint default; then `nsys` once more with it. The `pelican` pass (last) sets `DRAFTER=mtp MAX_TOKENS=131072`
and draws Axel's pelican twice at the highest effort (thinking on, `xhigh`, the checkpoint's "Reasoning Effort: Max")
to set beside DeepSeek-V4.1-Flash + DSpark at effort 100 (`runpod-deepseek-v41-flash`: 68,205 tokens, 20.5 min, 55.4
tok/s, $1.86). Then the OpenCode test with the fixed config (`POD_LOCAL=1` on the pod, see above).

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

