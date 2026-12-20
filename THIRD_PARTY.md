# Third-party components

Our own files (entrypoint, Dockerfile stage, build workflow, scripts, docs) are MIT, see
[LICENSE](LICENSE). The image also contains or downloads the following, each under its own licence.
The recipe's `LICENSE`, `NOTICE.md` and `CREDITS.md` are copied into the image at
`/opt/runpod/licenses/recipe/`; they list the engine's own dependencies (codecs, xgrammar and others).

| Component | Pin | Licence | Where |
|---|---|---|---|
| [Mia's recipe](https://github.com/MiaAI-Lab/GLM-5.3-Flash-2x-RTX-PRO-6000-TensorFold) (Dockerfile, engine patches) | `61ef814d` | Apache-2.0 | built into the image, unchanged |
| [TensorFold](https://github.com/ashhart/TensorFold) engine (`tensorfold-native`) | `81de26f6` | Apache-2.0 | built into the image |
| [Mia's 1210 DGX Spark recipe](https://github.com/MiaAI-Lab/GLM-5.3-Flash-1210-DGX-Spark) (engine patch stack) | `ccfc2be6` | Apache-2.0 | built into the image |
| Patch 0098 (`patches/engine-extra/`): a port of the RTX recipe's patch 0034 at `9f1b334` (one-host P2P gather) | | Apache-2.0 | built into the image |
| [xgrammar](https://github.com/mlc-ai/xgrammar) | v0.2.8 | Apache-2.0 | built into the image |
| NVIDIA CUDA runtime image | 13.3.1, Ubuntu 24.04 | [NVIDIA Deep Learning Container License](https://developer.nvidia.com/ngc/nvidia-deep-learning-container-license) | base image |
| [GLM-5.3-Flash EXL3 4bpw TensorFold checkpoint](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold) | `76c0b517` | MIT (GLM-5.3-Flash model card) | downloaded at first boot, not in the image |
| [GLM-5.3-Flash DFlash2 drafter](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) | `bf582e4e` | **CC BY-NC-ND 4.0, non-commercial** | downloaded only with `DRAFTER=dflash2` |

Test prompts in `prompts/standard.jsonl` (used by `scripts/bench.py --standard`, not in the image):
48 first-turn questions from [Spec-Bench](https://github.com/hemingkx/Spec-Bench) (Apache-2.0; drawn
from MT-Bench, WMT14, CNN/DailyMail, Natural Questions, GSM8K and DPR) and 8 function stubs from
[HumanEval](https://github.com/openai/human-eval) (MIT, © OpenAI), unchanged except for HumanEval's
one-line instruction in front.

Check the recipe's `CREDITS.md` at each pin update; this table summarises it, it does not replace it.

`prompts/humaneval.jsonl.gz` holds all 164 [HumanEval](https://github.com/openai/human-eval) problems with their tests
(MIT, (c) 2021 OpenAI; the reference solutions left out), and `prompts/gsm8k_test200.jsonl` the first 200 questions
and final answers of the [GSM8K](https://github.com/openai/grade-school-math) test set (MIT, (c) 2021 OpenAI), for
`scripts/correctness.py`.

