# GLM-5.3-Flash (TensorFold, 2× RTX PRO 6000), v0.1.1, experimental

> **Deploy with 2× RTX PRO 6000 (96 GB): select RTX PRO 6000 and set GPU count to 2.** One GPU does not start.

Serves GLM-5.3-Flash (EXL3 4bpw, TP=2 on two GPUs) with the TensorFold engine on port 8000: an OpenAI-compatible
API with tool calls and image input, protected by an API key. Built from
[Mia's AI Lab recipe](https://github.com/MiaAI-Lab/GLM-5.3-Flash-2x-RTX-PRO-6000-TensorFold) with their 1210 engine
patch stack and three patches of ours (a prompt crash fix, a faster exchange between the GPUs, expert tiling for these cards). **Experimental.** Full docs, benchmarks and costs:
https://github.com/AWolf81/runpod-glm-v53-flash

## Deploy

- **2× RTX PRO 6000 (96 GB)**, Secure Cloud, about $5.38-5.44/hr. One GPU is not enough.
- A CUDA 13 driver on the host (filter "CUDA 13.x" when deploying).
- **250 GB Volume disk** at `/workspace` (not a network volume), 60 GB container disk (template defaults).
- **Before deploying**, create a RunPod secret named **`TENSORFOLD_API_KEY`** (Settings → Secrets) holding your key
  (any text without spaces, e.g. `sk-` and 48 hex digits). It protects your endpoint; without it the pod stops at
  boot with "unresolved placeholder".

## First boot

Pulls the image (about 10 min on a new host), then downloads the checkpoint (176 GB) to `/workspace` once; the log
shows time, speed and GPU cost (589 s at 298 MB/s on our test, $0.88). The API is up when the log says LIVE. Later
boots of the same pod reuse the download. Terminating the pod deletes it.

## Use

    curl https://<pod-id>-8000.proxy.runpod.net/v1/chat/completions \
      -H "Authorization: Bearer $TENSORFOLD_API_KEY" -H "Content-Type: application/json" \
      -d '{"model":"GLM-5.3-Flash","stream":true,"messages":[{"role":"user","content":"Hi"}]}'

Use streaming: the RunPod proxy cuts requests that take longer than 100 s. Thinking is off by default; per request
`"reasoning_effort": "high"` turns it on (or `"xhigh"`, the model's "Reasoning Effort: Max"; also
`"chat_template_kwargs": {"enable_thinking": true}` as a JSON object). For OpenCode and other agents use the base URL `https://<pod-id>-8000.proxy.runpod.net/v1`.

### Chat in the browser

The engine serves the API only (its `/` answers `{"status": "ok"}`). For a chat page, run
[Open WebUI](https://github.com/open-webui/open-webui) on your own computer against the pod (Docker, ~1 GB RAM):

    docker run -d --name glm-chat -p 3000:8080 \
      -e OPENAI_API_BASE_URL=https://<pod-id>-8000.proxy.runpod.net/v1 \
      -e OPENAI_API_KEY=<your TENSORFOLD_API_KEY> \
      -e WEBUI_AUTH=False -e ENABLE_OLLAMA_API=False \
      -v open-webui:/app/backend/data \
      ghcr.io/open-webui/open-webui:main

Open http://localhost:3000 and pick GLM-5.3-Flash (port taken? use `-p 3001:8080` and http://localhost:3001). `WEBUI_AUTH=False` is for a chat on your own machine only; leave
it out if others can reach port 3000. Thinking: Chat controls → Advanced Params → Reasoning Effort = `high` (or
`xhigh`); for every chat, set it on the model (Admin Panel → Settings → Models). A custom `chat_template_kwargs`
parameter does not work there: Open WebUI sends it as text. Stop it with `docker rm -f glm-chat` (chats stay in the
`open-webui` volume).

## Measured (2026-12-20/21, template defaults)

| | |
|---|---|
| Decode, one stream, MTP, 56 standard prompts | 227 tok/s (prose ~210, code ~475) |
| Plain decode step (no drafter) | 8.5 ms |
| Prompt reading | 6,700 tok/s at 4K, 9,200 at 16K, ~10,000 at 60K |
| Context | 524,288 tokens a stream, 4 streams |
| Highest-effort pelican (thinking `xhigh`) | ~68K tokens in 5.3-6.0 min at 202 tok/s, about $0.50 |
| HumanEval / GSM8K (thinking off) | 94.5 % / 98.0 % |

## Settings

| Variable | Default | |
|---|---|---|
| `TENSORFOLD_API_KEY` | secret | required |
| `DRAFTER` | `mtp` | the checkpoint's own MTP head; `none` turns drafting off. `dflash2` is **non-commercial** (CC BY-NC-ND 4.0) and here no faster than MTP |
| `CONTEXT` | `524288` | tokens a stream; `auto` sizes to the largest that fits (about 660K) |
| `PARALLEL` | `4` | streams |
| `THINKING`, `REASONING_EFFORT` | `0`, `high` | request defaults; each request can override them |
| `GPU_PRICE_PER_HR` | `5.38` | only for the cost lines in the log |
| `HF_TOKEN` | not set | the weights are public |

Any `TF_*`, `TENSORFOLD_*` or `NCCL_*` variable reaches the engine unchanged. Logs: the pod log and `/workspace/logs/`.

Licences: this repo MIT; Mia's recipe and TensorFold Apache-2.0; the weights and the drafters have their own (see
THIRD_PARTY.md in the repo).
