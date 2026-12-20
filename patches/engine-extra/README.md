# Engine fixes on top of the experiment's patch stack

The build copies these after Mia's patches (`ENGINE_PATCHES_REPO`), so they apply last, in name order.

- `0097-glm-tp2-no-solo-into-short-pair-tail.patch`: with TP=2 prompt pairs on, a prompt whose last step had
  2,049–2,303 tokens left (for example 59,596 = 7 × 8,192 + 2,252, or 2,200) stopped both ranks with `BadChunk`. Found on
  the 2026-12-20 pod test; reported upstream is still to do.
- `0098-glm-tp2-one-host-p2p-gather.patch` (measured 2026-12-20: plain step 9.44 -> 8.68 ms, bits identical): at TP=2 on one host without RoCE,
  the engine stream's small all-gathers (the ~90 decode exchanges a step) go by peer stores over CUDA IPC instead
  of NCCL. A port of the RTX recipe's old patch 0034 (MiaAI-Lab/GLM-5.3-Flash-2x-RTX-PRO-6000-TensorFold, on
  TensorFold `f350cd3e`, Apache-2.0), which measured 3.3 µs a gather against NCCL's 6-10 µs. `TF_GLM_P2P_GATHER=0`
  keeps NCCL.
