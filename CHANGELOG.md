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
- `CONTEXT=auto` restart loop fixed: the window is sized as (KV budget - the other streams' fixed
  parts) / GiB a token, later refusals use earlier attempts' figures, and a start that still fails
  keeps a smaller window for RunPod's restart. The kept window is keyed to the GPUs too. Default
  `CONTEXT` is now `524288` (tested); `auto` sizes to about 660K on RunPod's cards (not yet tested).
- Comparable speed test: `scripts/bench.py --standard` (hardware facts, ms a round and tokens a round
  from the engine's own lines, 56 fixed Spec-Bench and HumanEval prompts in `prompts/standard.jsonl`,
  prefill fit into fixed cost and rate). `scripts/set_topk.sh` for a speed experiment with fewer
  routed experts, no new image (edits the volume's `config.json`, keeps the original; answers change).
- Speed test on a second pod (2026-12-16), results in the README: on the standard prompts DFlash2
  matches Mia (prose 184.6 tok/s, code 470.5); plain step 10.96 ms against her 7.05 (engine, not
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

