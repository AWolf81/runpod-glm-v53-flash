# Changelog

## Unreleased

- Template README: chat in the browser with Open WebUI on your own computer.
- Manual chat test on a template pod (`results/manual-chat-2026-12-21/`): maths correct with a proof, poem one "e" off,
  Snake game correct, cost estimate right on an unstated premise, data-centre pelican good in 48 s.
- The RunPod template is public: https://console.runpod.io/hub/template/3x2zuskhxz?ref=nqca85x5 (README badge and link).

## v0.1.1 (2026-12-21), experimental

- The entrypoint stops at once with the reason when `TENSORFOLD_API_KEY` is RunPod's unresolved secret placeholder
  (`{{ RUNPOD_SECRET_TENSORFOLD_API_KEY }}`, passed through when the account has no secret of that name) or contains
  whitespace. Before, the engine refused the key only after loading the weights (~10 min) and the pod restarted in
  a loop. Found on the first pod deployed from the v0.1.0 template.
- Template README: create the `TENSORFOLD_API_KEY` secret before deploying; deploy with GPU count 2 (first line).
- Verified on a pod deployed from the template (`results/v010-verify/`): download 175.7 GB in 140 s, LIVE, smoke
  test, `TF_EXL3_DOWN_SK=2` reaches both ranks, tool call passes, needle 60K 3/3 (prompt 9,403 tok/s), thinking
  request answers, MTP on the standard prompts 229.3 tok/s (MT-Bench 205.0, HumanEval 472.4).

## v0.1.0 (2026-12-21), experimental

First release: GLM-5.3-Flash on a RunPod pod with 2× RTX PRO 6000, from Mia's RTX recipe (`61ef814d`) with the
96-patch engine stack of their 1210 DGX Spark recipe and our patches 0097-0099. RunPod template with
[runpod-template.md](runpod-template.md) as its README.

- Engine: TensorFold 1.3.0 (`81de26f6`) with Mia's 1210 stack (FP8 prompt kernels), 0097 (a TP=2 prompt crash with
  a 2,049-2,303-token pair tail), 0098 (decode exchanges by CUDA IPC peer stores instead of NCCL), 0099 (the routed
  experts' down in 2 K slices on 188 SMs, `TF_EXL3_DOWN_SK=2`). Defaults: `DRAFTER=mtp`, `HEAD=q8`,
  `CONTEXT=524288`, `PARALLEL=4`.
- Measured on RunPod (2026-12-20/21): plain decode step 10.94 ms (first image) -> 8.51 ms; MTP on the 56 standard
  prompts 227 tok/s (prose ~210, code ~475); prompt reading 6,700 tok/s at 4K to ~10,000 at 60K; needles 3/3 to
  256K (first image) and at 60K/128K on the 1210 stack; tool calls pass; HumanEval 94.5 %, GSM8K 98.0 %; OpenCode solves its test task 3/3 (hidden tests 5/5).
- Against Mia's published table (old engine, 400 W cards): ahead on prompt reading and with a drafter, behind on
  the plain step (8.51 against 7.05 ms); the plan to close it: [docs/step-plan.md](docs/step-plan.md).
- Test and benchmark tools: `scripts/bench.py` (comparable speed test), `scripts/nll.py`, `scripts/correctness.py`,
  `scripts/opencode_test.sh`, `scripts/exp_sweep.sh` (switch sweeps, Nsight Systems profile, pelican pass).

### Changes up to v0.1.0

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
- `CONTEXT=auto` restart loop fixed: the window is sized as (KV budget - the other streams' fixed
  parts) / GiB a token, later refusals use earlier attempts' figures, and a start that still fails
  keeps a smaller window for RunPod's restart. The kept window is keyed to the GPUs too. Default
  `CONTEXT` is now `524288` (tested); `auto` sizes to about 660K on RunPod's cards (not yet tested).
- Comparable speed test: `scripts/bench.py --standard` (hardware facts, ms a round and tokens a round
  from the engine's own lines, 56 fixed Spec-Bench and HumanEval prompts in `prompts/standard.jsonl`,
  prefill fit into fixed cost and rate). `scripts/set_topk.sh` for a speed experiment with fewer
  routed experts, no new image (edits the volume's `config.json`, keeps the original; answers change).
- Speed test on a second pod (2026-12-16), results in the README: on the standard prompts DFlash2
  matches Mia (prose 184.6 tok/s, code 470.5); plain step 10.96 ms against their 7.05 (engine, not
  hardware); `HEAD=q8` -0.33 ms; prefill 34 ms fixed + 5,545 tok/s; DFlash2 2- and 3-stream decode
  filled in. `scripts/set_topk.sh 6` makes the engine fail to load (restart loop); marked as not
  working. Noted: `runpodctl pod update --env` merges variables and restarts the pod (~6 min, new
  SSH port).
- Prefill settings A/B (`scripts/prefill_tune.sh`, 2026-12-19): only `TF_GLM_OVERLAP_PIECES=1` gains
  (+3 % from 16K up); `TF_GLM_CHUNK_SOLO=4096` -11 %. `CONTEXT=auto` fix verified on a pod.
- Experiment (branch `exp/p1210-prefill`, `scripts/exp_p1210.sh`, 2026-12-20): Mia's 1210 engine stack on our
  checkpoint, prefill +24 % (4K) to +59 % (64K) with FP8 prompt kernels, plain step 9.81 ms (from 10.96);
  needles and tool calls pass. Patch 0097 fixes a `BadChunk` crash in that stack on TP=2 prompts with a
  2,049-2,303-token tail.
- The image builds the engine with Mia's 1210 patch stack plus our 0097 (merged from `exp/p1210-prefill`); tags
  end in `-p1210`. `HEAD` defaults to `q8`. Step-time run (2026-12-20, `scripts/exp_step.sh`, `scripts/nll.py`):
  plain step 10.94 -> 9.81 ms (9.61 with `HEAD=q8`), NLL unchanged; `DENSE=q4` +1 % NLL; DFlash2 = MTP on this
  engine. `GLM_MODEL=v2-4bpw` (Mia's mul1 checkpoint) is wired up but not tested.
- Patch 0098 (merged from `exp/p2p-gather`): the TP=2 decode exchanges go by CUDA IPC peer stores instead of NCCL
  (a port of Mia's old RTX patch 0034). Plain step 9.44 -> 8.68 ms, bits identical; MTP 229.8 tok/s on the
  standard prompts. `TF_GLM_P2P_GATHER=0` restores NCCL. NCCL small-message settings measured (8.97 ms without
  P2P, no gain with it), not made defaults.
- `docs/step-plan.md`: the plan from 8.68 ms a step to 7 ms or below. Phase 0 prepared: `NSYS=1` in the entrypoint
  (ranks under Nsight Systems, off by default) and `scripts/exp_sweep.sh` (per-kernel profile and a sweep of the
  decode switches tuned on GB10).
- `scripts/opencode_test.sh` and `prompts/opencode/inventory/`: a real-life check with OpenCode on a small coding task
  (visible and hidden tests, server figures per run).
- `scripts/correctness.py`: answer correctness, HumanEval pass@1 (164 problems, run without network in Docker) and
  GSM8K accuracy (200 questions).

- Phase 0 run (2026-12-21): decode-switch sweep (no switch beats the defaults; none changed), Nsight Systems kernel
  profile (routed experts 3.06 ms, dense q8 matmuls 2.87 ms of 8.97 ms a token), MTP 227 tok/s on the standard
  prompts, HumanEval 94.5 %, GSM8K 98.0 %, OpenCode solves the task (hidden tests 5/5). `NSYS=1`: `--sample` and
  `--cpuctxsw` moved from `nsys launch` to `nsys start` (refused by Nsight Systems 2026.5 on launch).
- `scripts/bench.py --standard-streams 2 3 4`: the standard prompts through several workers at once.
- `scripts/opencode_test.sh`: bash rules in the right order (OpenCode applies the last match), no subagents, no
  Claude Code files or external skills, stdin closed, `POD_LOCAL=1` to run on the pod.
- Kernel profile re-read with PDL in mind (`results/sw-nsys/r0_completion.json`) and set against the bandwidth floor
  from the checkpoint's shapes: routed experts at 45 % of peak (down projection 40 %), dense matmuls ~75-89 %.
- Patch 0099: `TF_EXL3_DOWN_SK=2|4|8` and `TF_EXL3_GATEUP_SK=8`, K slices for the routed experts on 188 SMs (off by
  default, to be measured). `scripts/exp_sweep.sh`: `PREFIX` for result labels, passes `dsk2/4/8`, `gsk8`,
  `dsk4gsk8` and `pelican` (thinking on at `xhigh`, MTP, 128K replies, two runs, for the comparison with
  DeepSeek-V4.1-Flash + DSpark); `DRAFTER` and `MAX_TOKENS` set per pass.
- Phase 1 run (2026-12-21, `results/s1-*`): `TF_EXL3_DOWN_SK=2` 8.77 -> 8.51 ms a step (standard prompts 8.64 ->
  8.35), bits unchanged; 4 and 8 slices and `GATEUP_SK=8` gain less or lose. Now the entrypoint default (`1` restores
  the fused down). Highest-effort pelican (`xhigh`, MTP): ~68K tokens in 5.3-6.0 min at 202 tok/s, $0.47-0.54, beside
  DeepSeek-V4.1-Flash + DSpark at effort 100 (20.5 min, $1.86); both GLM SVGs very good (run 1 more detailed, some
  parts outside its viewBox); SVGs in `docs/`. OpenCode 3/3 with the fixed config.
