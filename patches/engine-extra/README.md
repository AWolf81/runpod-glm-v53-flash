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
- `0099-exl3-experts-k-slices-for-many-sms.patch` (not measured yet): `TF_EXL3_DOWN_SK=2|4|8` splits the routed
  experts' down projection over K (the unfused grouped kernel plus the existing slice sum) and `TF_EXL3_GATEUP_SK=8`
  gives gate/up 8 slices below 9 rows. The defaults (gate/up 4, down 1 fused) were tuned on GB10's 48 SMs; on 188
  SMs a one-row down launches 256 blocks of 128 threads and reads at about 40 % of the bandwidth. Unset, nothing
  changes; with slices the fp32 sums run in another order (check NLL).
