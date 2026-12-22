#!/usr/bin/env bash
# entrypoint.sh: runs inside our image on a RunPod Pod with 2x RTX PRO 6000.
#
# The in-container part of Mia's host-side start.sh (recipe 61ef814d, Apache-2.0), PRD 5.2:
#   1. checks  2. downloads the weights to /workspace  3. config.json overlay and chat template
#   4. starts rank 1, then rank 0 (their runner.sh), waits for /health, retries with a smaller
#      context when CONTEXT=auto and the engine refuses the window (their fit_context)
#   5. if one rank exits, stops the other and exits non-zero (RunPod restarts the container)
# Differences from their start.sh: no Docker (we are the container), so the config.json overlay is
# a directory of symlinks instead of a bind mount, and the paths are under /workspace.
#
# Settings come from the RunPod template's environment. Names and defaults follow their
# scripts/config.sh unless noted. See README.md.
set -euo pipefail

# shellcheck source=pins.env
. /opt/runpod/pins.env
# shellcheck disable=SC1091
. /opt/runpod/build-info

TF_BIN="${TF_BIN:-/usr/local/bin/tensorfold-native}"
WORKSPACE="${WORKSPACE:-/workspace}"
MODEL_DIR="${WORKSPACE}/model"
# GLM_MODEL=v2-4bpw serves the mul1 checkpoint from pins.env, in its own folder (not tested on a pod yet).
if [[ "${GLM_MODEL:-}" == v2-4bpw ]]; then
    MODEL_REPO="${MODEL_V2_REPO}"; MODEL_REV="${MODEL_V2_REV}"; MODEL_DIR="${WORKSPACE}/model-v2-4bpw"
fi
DFLASH2_DIR="${WORKSPACE}/dflash2"
STATE_DIR="${WORKSPACE}/.state"
CACHE_DIR="${WORKSPACE}/zig-home"          # the ranks' HOME lives here: per-file checkpoint digest cache
LOG_DIR="${WORKSPACE}/logs"
MODEL_VIEW="${STATE_DIR}/model-view"

# --- serving (Mia's defaults, except PORT and DRAFTER) ---
DRAFTER="${DRAFTER:-mtp}"                   # mtp (MIT) | dflash2 (faster, CC BY-NC-ND 4.0) | none. Mia: dflash2
DRAFTER_BITS="${DRAFTER_BITS:-4}"
MTP_DRAFTS="${MTP_DRAFTS:-}"
MTP_CONFIDENCE="${MTP_CONFIDENCE:-}"
PARALLEL="${PARALLEL:-4}"
CONTEXT="${CONTEXT:-524288}"                # tested on RunPod's cards; auto: the largest window that fits. Mia: auto
CONTEXT_MAX="${CONTEXT_MAX:-1048576}"
CONTEXT_RETRY="${CONTEXT_RETRY:-1}"
CONTEXT_RETRIES="${CONTEXT_RETRIES:-3}"
CONTEXT_FIT_MARGIN="${CONTEXT_FIT_MARGIN:-0.93}"
KV="${KV:-fp8}"
KV_PAGES="${KV_PAGES:-on}"
DENSE="${DENSE:-q8}"
HEAD="${HEAD:-q8}"                          # q8: 0.2 ms a step less, NLL unchanged (2026-12-20). Mia: bf16
MEMORY_RESERVE_GIB="${MEMORY_RESERVE_GIB:-4}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-}"
PREFILL_SHARE="${PREFILL_SHARE:-0.68}"
PREFILL_BUDGET="${PREFILL_BUDGET:-}"
VISION="${VISION:-1}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-100}"
EFFORT_LINE="${EFFORT_LINE:-thinking}"
EXTRA_EOS="${EXTRA_EOS:-<|assistant|>}"
THINKING="${THINKING:-0}"
REASONING_EFFORT="${REASONING_EFFORT:-high}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
CLEAR_THINKING="${CLEAR_THINKING:-1}"
CE_EXCHANGE="${CE_EXCHANGE:-1}"
SERVE_EXTRA_ARGS="${SERVE_EXTRA_ARGS:-}"
# NSYS=1 (profiling only): installs Nsight Systems and starts each rank under `nsys launch --session-new=tf-r<rank>`,
# collecting nothing until `nsys start --session=tf-r<rank>` (scripts/exp_sweep.sh). Off by default.
NSYS="${NSYS:-0}"
SERVED_NAME="${SERVED_NAME:-GLM-5.3-Flash}"
PORT="${PORT:-8000}"                        # Mia: 8020
NCCL_PORT="${NCCL_PORT:-29583}"

# --- checks and timeouts ---
WAIT_TIMEOUT="${WAIT_TIMEOUT:-2400}"        # first start: each rank hashes the checkpoint once
MIN_GPU_FREE_MIB="${MIN_GPU_FREE_MIB:-88000}"
MIN_SHM_MIB="${MIN_SHM_MIB:-1024}"
MIN_HOST_FREE_GIB="${MIN_HOST_FREE_GIB:-16}"
GPU_PRICE_PER_HR="${GPU_PRICE_PER_HR:-5.44}"
FORCE_DOWNLOAD="${FORCE_DOWNLOAD:-0}"

mkdir -p "${LOG_DIR}" "${STATE_DIR}" "${CACHE_DIR}/home"
exec > >(tee -a "${LOG_DIR}/entrypoint-$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1

log() { echo "[entrypoint] $(date -u +%FT%TZ) $*"; }
warn() { log "WARNING: $*"; }
die() { log "ERROR: $*"; exit 1; }

log "image ${IMAGE_TAG}, recipe ${RECIPE_COMMIT:0:12}, TensorFold ${TF_REF:0:12}, patches ${PATCHES_HASH}"
log "$("${TF_BIN}" --version 2>&1 | head -n1)"
log "settings: DRAFTER=${DRAFTER} PARALLEL=${PARALLEL} CONTEXT=${CONTEXT} KV=${KV} KV_PAGES=${KV_PAGES} DENSE=${DENSE} HEAD=${HEAD} THINKING=${THINKING} REASONING_EFFORT=${REASONING_EFFORT} VISION=${VISION} PORT=${PORT}"

# ---------- 0) Optional SSH (RunPod sets PUBLIC_KEY from your account's SSH keys) ----------
if [[ -n "${PUBLIC_KEY:-}" ]]; then
    if mkdir -p /root/.ssh /run/sshd && chmod 700 /root/.ssh &&
       printf '%s\n' "${PUBLIC_KEY}" > /root/.ssh/authorized_keys &&
       chmod 600 /root/.ssh/authorized_keys && ssh-keygen -A >/dev/null &&
       /usr/sbin/sshd -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no \
                      -o PermitRootLogin=prohibit-password; then
        log "sshd started on port 22"
    else
        warn "sshd failed to start"   # SSH must not take the API down
    fi
fi

# ---------- 1) Checks, before paying for a 164 GiB download ----------
[[ -n "${TENSORFOLD_API_KEY:-}" ]] || die "set TENSORFOLD_API_KEY (the RunPod proxy URL is public)"
# RunPod passes "{{ RUNPOD_SECRET_<name> }}" through unchanged when the account has no secret of that name; the
# engine refuses such a key only after loading the weights (~10 min), so stop here with the reason
[[ "${TENSORFOLD_API_KEY}" != *"RUNPOD_SECRET_"* ]] || die "TENSORFOLD_API_KEY is the unresolved placeholder ${TENSORFOLD_API_KEY// /}: create a RunPod secret named TENSORFOLD_API_KEY (Settings -> Secrets), or set the variable to the key itself, and restart the pod"
[[ "${TENSORFOLD_API_KEY}" != *[[:space:]]* ]] || die "TENSORFOLD_API_KEY contains whitespace (the engine refuses it): remove spaces and line breaks from the key"
export TENSORFOLD_API_KEY   # the engine reads it from the environment; never on a command line

[[ "${DRAFTER}" =~ ^(dflash2|mtp|none)$ ]] || die "DRAFTER must be mtp, dflash2 or none"
[[ "${DRAFTER}" != dflash2 ]] || log "NOTE: the DFlash2 drafter is CC BY-NC-ND 4.0, non-commercial use only"
[[ "${KV}" =~ ^(fp8|bf16)$ ]] || die "KV must be fp8 or bf16"
[[ "${KV_PAGES}" =~ ^(on|off|auto)$ ]] || die "KV_PAGES must be on, off or auto"
for key in DENSE HEAD; do [[ "${!key}" =~ ^(bf16|q8|q6|q4)$ ]] || die "${key} must be bf16, q8, q6 or q4"; done
for key in THINKING VISION CLEAR_THINKING CE_EXCHANGE CONTEXT_RETRY FORCE_DOWNLOAD; do
    [[ "${!key}" =~ ^[01]$ ]] || die "${key} must be 0 or 1"
done
[[ "${PARALLEL}" == auto || "${PARALLEL}" =~ ^[1-9][0-9]*$ ]] || die "PARALLEL must be auto or a number"
[[ "${CONTEXT}" == auto || ( "${CONTEXT}" =~ ^[1-9][0-9]*$ && CONTEXT -le 1048576 ) ]] || die "CONTEXT must be auto or 1-1048576"
[[ -z "${REASONING_EFFORT}" || "${REASONING_EFFORT}" =~ ^(low|medium|high|xhigh)$ ]] || die "REASONING_EFFORT must be low, medium, high, xhigh or empty"
[[ "${EFFORT_LINE}" =~ ^(thinking|always)$ ]] || die "EFFORT_LINE must be thinking or always"
(( PORT != NCCL_PORT && PORT != NCCL_PORT + 1 )) || die "PORT must differ from NCCL_PORT and NCCL_PORT+1"

command -v nvidia-smi >/dev/null || die "nvidia-smi not found: no GPU in this container"
mapfile -t GPUS < <(nvidia-smi --query-gpu=index,name,memory.free,memory.used --format=csv,noheader,nounits)
(( ${#GPUS[@]} >= 2 )) || die "need 2 GPUs, found ${#GPUS[@]}"
(( ${#GPUS[@]} == 2 )) || warn "${#GPUS[@]} GPUs visible; this image runs 2 ranks on GPUs 0 and 1"
for g in "${GPUS[@]:0:2}"; do
    IFS=, read -r idx name free used <<< "${g}"
    free=${free//[[:space:]]/}
    log "GPU ${idx}:${name}, ${free} MiB free, ${used//[[:space:]]/} MiB in use"
    (( free >= MIN_GPU_FREE_MIB )) || die "GPU ${idx} has ${free} MiB free, need ${MIN_GPU_FREE_MIB}"
done

cuda_ver="$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9]*\)\.\([0-9]*\).*/\1.\2/p' | head -n1)"
log "driver supports CUDA ${cuda_ver:-unknown}"
[[ "${cuda_ver%%.*}" =~ ^[0-9]+$ ]] && (( ${cuda_ver%%.*} >= 13 )) \
    || die "the host driver must support CUDA 13 (image is CUDA 13.3); allow only CUDA 13.x in the template"

shm_mib=$(( $(df -k --output=size /dev/shm | tail -n1) / 1024 ))
log "/dev/shm ${shm_mib} MiB"
(( shm_mib >= MIN_SHM_MIB )) || warn "/dev/shm is small (${shm_mib} MiB); NCCL between the ranks may fail"

avail_gib=$(( $(awk '$1 == "MemAvailable:" {print $2}' /proc/meminfo) / 1048576 ))
log "host memory available: ${avail_gib} GiB"
(( avail_gib >= MIN_HOST_FREE_GIB )) || warn "under ${MIN_HOST_FREE_GIB} GiB host memory: the ranks stage every layer through it while loading"

# Mia's docker run sets --ulimit memlock=-1 --ulimit stack=67108864; here we can only raise the soft limits.
ulimit -l unlimited 2>/dev/null || warn "cannot raise the memlock limit (now $(ulimit -l)); pinned host memory may be smaller"
ulimit -s 65536 2>/dev/null || warn "cannot raise the stack limit to 64 MiB (now $(ulimit -s) KiB)"

nvidia-smi topo -m > "${LOG_DIR}/gpu-topo.txt" 2>&1 || true

# ---------- 2) Download what is missing (resumable) ----------
# Mia's convention: .downloading while a fetch runs, .revision when it is complete.
weights_ready() { [[ -f "$1/config.json" && -f "$1/.revision" && "$(cat "$1/.revision")" == "$2" ]]; }

download() {   # download <repo> <rev> <dir>
    local repo="$1" rev="$2" dir="$3" start secs bytes attempt rc=1
    mkdir -p "${dir}"
    if [[ -f "${dir}/.revision" && "$(cat "${dir}/.revision")" != "${rev}" ]]; then
        die "${dir} holds revision $(cat "${dir}/.revision"), not ${rev}. Delete it to download the pinned one."
    fi
    # Fail before downloading if the volume is too small (files already there count as done)
    /opt/hf/bin/python - "${repo}" "${rev}" "${dir}" <<'PY' || die "not enough disk space for ${repo}, or Hugging Face unreachable"
import os, shutil, sys
from huggingface_hub import HfApi
repo, rev, d = sys.argv[1:4]
info = HfApi().model_info(repo, revision=rev, files_metadata=True)
total = sum(f.size or 0 for f in info.siblings)
have = sum(os.stat(os.path.join(r, n)).st_blocks * 512 for r, _, ns in os.walk(d) for n in ns)
need, free = max(total - have, 0), shutil.disk_usage(d).free
print(f"[entrypoint] {repo}@{rev[:12]}: {total / 2**30:.1f} GiB, {need / 2**30:.1f} GiB to go, "
      f"{free / 2**30:.1f} GiB free", flush=True)
sys.exit(1 if need > free else 0)
PY
    printf '%s\n' "${rev}" > "${dir}/.downloading"
    start="$(date +%s)"; bytes="$(du -sb "${dir}" | cut -f1)"
    log "download start: ${repo}@${rev:0:12} -> ${dir}"
    for attempt in 1 2 3 4 5; do
        rc=0; hf download "${repo}" --revision "${rev}" --local-dir "${dir}" >/dev/null || rc=$?
        [[ "${rc}" == 0 ]] && break
        log "download attempt ${attempt} of 5 failed (exit ${rc})"
        [[ "${attempt}" == 5 ]] || sleep 15
    done
    [[ "${rc}" == 0 ]] || die "download of ${repo} failed"
    secs=$(( $(date +%s) - start )); (( secs > 0 )) || secs=1
    bytes=$(( $(du -sb "${dir}" | cut -f1) - bytes ))
    log "download end: $(awk -v b="${bytes}" -v s="${secs}" -v p="${GPU_PRICE_PER_HR}" \
        'BEGIN { printf "%.1f GB in %d s, avg %.0f MB/s, GPU cost ~$%.2f at $%.2f/hr", b/1e9, s, b/1e6/s, s/3600*p, p }')"
    printf '%s\n' "${rev}" > "${dir}/.revision"
    rm -f "${dir}/.downloading"
}

if [[ "${FORCE_DOWNLOAD}" == 1 ]] || ! weights_ready "${MODEL_DIR}" "${MODEL_REV}"; then
    download "${MODEL_REPO}" "${MODEL_REV}" "${MODEL_DIR}"
else
    log "checkpoint already on disk (${MODEL_REV:0:12})"
fi
if [[ "${DRAFTER}" == dflash2 ]]; then
    if [[ "${FORCE_DOWNLOAD}" == 1 ]] || ! weights_ready "${DFLASH2_DIR}" "${DFLASH2_REV}"; then
        download "${DFLASH2_REPO}" "${DFLASH2_REV}" "${DFLASH2_DIR}"
    else
        log "DFlash2 drafter already on disk (${DFLASH2_REV:0:12})"
    fi
fi
export HF_HUB_OFFLINE=1   # the ranks never fetch anything

# ---------- 3) config.json overlay and chat template ----------
# Mia's inspect_model + model_overlay: a mixed-width EXL3 quant names avg_bits, not bits, and the
# engine's GLM admission check wants quantization_config.bits == 4. Their start.sh mounts a patched
# copy over /model/config.json; we serve a directory of symlinks to the checkpoint with the patched
# config.json in it. The downloaded snapshot is never changed.
overlay="$(python3 - "${MODEL_DIR}" "${STATE_DIR}/model-config.json" <<'PY'
import glob, json, os, sys
d, out = sys.argv[1:3]
c = json.load(open(os.path.join(d, "config.json")))
if c.get("model_type") != "glm5_next":
    sys.exit(f"model_type {c.get('model_type')!r}: this image serves GLM-5.3-Flash (glm5_next)")
if not glob.glob(os.path.join(d, "*.safetensors")) or not os.path.exists(os.path.join(d, "tokenizer.json")):
    sys.exit("the checkpoint has no *.safetensors or no tokenizer.json")
q = c.get("quantization_config") or (c.get("text_config") or {}).get("quantization_config") or {}
if q.get("quant_method") != "exl3" or q.get("bits") is not None:
    print("none"); sys.exit()
q["bits"] = 4
text = json.dumps(c, indent=2) + "\n"
old = open(out).read() if os.path.exists(out) else None
if old != text:  # rewritten only when it changes: the engine's digest cache keeps the file's identity
    open(out + ".tmp", "w").write(text)
    os.replace(out + ".tmp", out)
print(f"bits 4 added (avg_bits {q.get('avg_bits')})")
PY
)" || die "cannot read ${MODEL_DIR}/config.json"
# The experts a token (num_experts_per_tok) come from the checkpoint's config.json as it is on the
# volume; scripts/set_topk.sh changes them there for a speed test, without a new image.
experts="$(python3 -c 'import json,sys;c=json.load(open(sys.argv[1]));t=c.get("text_config") or c;print((t if "num_experts_per_tok" in t else c).get("num_experts_per_tok",""))' "${MODEL_DIR}/config.json" 2>/dev/null || true)"
[[ -z "${experts}" || "${experts}" == 8 ]] || warn "num_experts_per_tok is ${experts}, not the model's 8 (scripts/set_topk.sh): a speed test, answers differ"
rm -rf "${MODEL_VIEW}"
mkdir -p "${MODEL_VIEW}"
for f in "${MODEL_DIR}"/*; do ln -s "${f}" "${MODEL_VIEW}/${f##*/}"; done
if [[ "${overlay}" != none ]]; then
    ln -sfn "${STATE_DIR}/model-config.json" "${MODEL_VIEW}/config.json"
    log "config.json overlay: ${overlay}"
fi

# Chat template (Mia's CHAT_TEMPLATE=auto with EFFORT_LINE=thinking): with VISION=1 their vision
# template, else the checkpoint's own, with the "Reasoning Effort" line written only when thinking
# is on, so a thinking-off prompt does not carry "Reasoning Effort: Max".
TEMPLATE_FILE=""
[[ "${VISION}" != 1 ]] || TEMPLATE_FILE=/opt/runpod/templates/glm-5.3-flash-vision.jinja
if [[ "${EFFORT_LINE}" == thinking ]]; then
    base="${TEMPLATE_FILE:-${MODEL_DIR}/chat_template.jinja}"
    python3 - "${base}" "${STATE_DIR}/chat_template.jinja" <<'PY' || die "${base} has no effort line this image knows; set EFFORT_LINE=always"
import sys
base = "{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high'] else 'max' -%}"
line = "{%- set effective_reasoning_effort = (reasoning_effort if reasoning_effort in ['low', 'high'] else 'max') if (reasoning_effort is defined and reasoning_effort is not none) else none -%}"
src = open(sys.argv[1], encoding="utf-8").read()
if src.count(base) != 1:
    sys.exit(1)
open(sys.argv[2], "w", encoding="utf-8").write(src.replace(base, line))
PY
    TEMPLATE_FILE="${STATE_DIR}/chat_template.jinja"
fi

# ---------- 4) Ranks ----------
export HOME="${CACHE_DIR}/home"
export CUDA_DEVICE_ORDER=PCI_BUS_ID TENSORFOLD_NO_UPDATE_CHECK=1 TENSORFOLD_NO_LIVE=1
export TENSORFOLD_MEMORY_RESERVE_GIB="${MEMORY_RESERVE_GIB}"
bits() { case "$1" in bf16) echo 16 ;; q8) echo 8 ;; q6) echo 6 ;; q4) echo 4 ;; esac; }
TF_GLM_DENSE_BITS="$(bits "${DENSE}")"; TF_GLM_HEAD_BITS="$(bits "${HEAD}")"
export TF_GLM_DENSE_BITS TF_GLM_HEAD_BITS
export TF_GLM_CLEAR_THINKING="${CLEAR_THINKING}" TF_KV_PAGES="${KV_PAGES}" TF_GLM_CE_EXCHANGE="${CE_EXCHANGE}"
export TF_GLM_ABSORB_MMA="${ABSORB_MMA:-0}" TF_GLM_W8A8="${W8A8:-0}"
# patch 0099: the routed experts' down in 2 K slices (8.77 -> 8.51 ms a step on RunPod's cards, bits unchanged,
# 2026-12-21); 1 keeps the GB10-tuned fused down
export TF_EXL3_DOWN_SK="${TF_EXL3_DOWN_SK:-2}"
export TENSORFOLD_PREFILL_SHARE="${PREFILL_SHARE}"
[[ -z "${PREFILL_BUDGET}" ]] || export TENSORFOLD_PREFILL_BUDGET="${PREFILL_BUDGET}"
[[ "${EXTRA_EOS}" == none ]] || export TF_EXTRA_EOS="${EXTRA_EOS}"
# Both ranks talk over loopback; NCCL may use PCIe peer-to-peer up to SYS (Mia's settings).
export NCCL_COMM_ID="127.0.0.1:${NCCL_PORT}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}" NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}" NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

# Mia's check_p2p: NVML's peer-to-peer view from the engine (no model load). Not OK is a warning:
# NCCL then falls back to shared memory, slower. RunPod hosts are not guaranteed to have P2P.
if "${TF_BIN}" capabilities --json > "${LOG_DIR}/capabilities.json" 2>/dev/null; then
    python3 - "${LOG_DIR}/capabilities.json" <<'PY' || true
import json, sys
try:
    p = json.load(open(sys.argv[1])).get("p2p")
except ValueError:
    p = None
if not p or not p.get("pairs"):
    print("[entrypoint] WARNING: no NVML peer-to-peer summary"); sys.exit()
for q in p["pairs"]:
    ok = q.get("read") == "OK" and q.get("write") == "OK"
    print(f"[entrypoint] {'' if ok else 'WARNING: '}P2P GPUs {q['gpus'][0]}-{q['gpus'][1]}: "
          f"read {q.get('read')} write {q.get('write')} ({q.get('path')})"
          + ("" if ok else "; NCCL falls back to slower paths"))
PY
else
    warn "tensorfold-native capabilities failed; the ranks report their links in their logs (p2p: lines)"
fi

build_serve_args() {   # build_serve_args <context>
    local -a extra=()
    SERVE_ARGS=(--name "${SERVED_NAME}" --host 0.0.0.0 --port "${PORT}" --context "$1" --parallel "${PARALLEL}"
        --max-tokens "${MAX_TOKENS}" --kv-cache "${KV}" --no-update-check)
    if [[ "${THINKING}" == 1 ]]; then SERVE_ARGS+=(--thinking); else SERVE_ARGS+=(--no-thinking); fi
    [[ -z "${REASONING_EFFORT}" ]] || SERVE_ARGS+=(--reasoning-effort "${REASONING_EFFORT}")
    [[ "${VISION}" != 1 ]] || SERVE_ARGS+=(--vision --vision-max-images "${VISION_MAX_IMAGES}")
    [[ -z "${TEMPLATE_FILE}" ]] || SERVE_ARGS+=(--chat-template "${TEMPLATE_FILE}")
    case "${DRAFTER}" in
        dflash2) SERVE_ARGS+=(--drafter "${DFLASH2_DIR}" --drafter-bits "${DRAFTER_BITS}") ;;
        none) SERVE_ARGS+=(--no-drafts) ;;
    esac
    if [[ "${DRAFTER}" != none ]]; then
        [[ -z "${MTP_DRAFTS}" ]] || SERVE_ARGS+=(--mtp-drafts "${MTP_DRAFTS}")
        [[ -z "${MTP_CONFIDENCE}" ]] || SERVE_ARGS+=(--mtp-confidence "${MTP_CONFIDENCE}")
    fi
    [[ -z "${PROMPT_CACHE_GIB}" ]] || SERVE_ARGS+=(--prompt-cache-gib "${PROMPT_CACHE_GIB}")
    read -r -a extra <<< "${SERVE_EXTRA_ARGS}"
    SERVE_ARGS+=("${extra[@]}")
}

# Mia's runner.sh: rank r opens GPU r as its CUDA device 0; the other GPU is listed after it for
# NCCL peer-to-peer and CUDA IPC. Rank 1 starts first and retries its link to rank 0 for 300 s.
declare -a PIDS=()
nsys_prefix() {   # nsys_prefix <rank>: the words that start a rank under nsys (NSYS=1), else nothing
    [[ "${NSYS}" == 1 ]] || return 0
    printf '%s\n' nsys launch "--session-new=tf-r$1" --trace=cuda,nvtx --cuda-graph-trace=node
}
start_ranks() {   # start_ranks <run log dir>
    local dir="$1"
    local -a pre0 pre1
    mapfile -t pre0 < <(nsys_prefix 0)
    mapfile -t pre1 < <(nsys_prefix 1)
    PIDS=()
    env CUDA_VISIBLE_DEVICES=1,0 TF_CUDA_DEVICE=0 TF_GLM_RANK=1 TF_GLM_WORLD=2 \
        "${pre1[@]}" "${TF_BIN}" serve "${MODEL_VIEW}" "${SERVE_ARGS[@]}" > "${dir}/rank1.log" 2>&1 &
    PIDS[1]=$!
    env CUDA_VISIBLE_DEVICES=0,1 TF_CUDA_DEVICE=0 TF_GLM_RANK=0 TF_GLM_WORLD=2 \
        "${pre0[@]}" "${TF_BIN}" serve "${MODEL_VIEW}" "${SERVE_ARGS[@]}" > >(tee -a "${dir}/rank0.log") 2>&1 &
    PIDS[0]=$!
}
alive() { local p; for p in "${PIDS[@]}"; do kill -0 "${p}" 2>/dev/null && return 0; done; return 1; }
stop_ranks() {   # rank 0 first: it drains its requests (TF_DRAIN_S, 20 s) and ends the followers' steps
    local i
    (( ${#PIDS[@]} )) || return 0
    kill -TERM "${PIDS[0]}" 2>/dev/null || true
    for (( i = 0; i < 300; i++ )); do kill -0 "${PIDS[0]}" 2>/dev/null || break; sleep 0.1; done
    kill -TERM "${PIDS[@]}" 2>/dev/null || true
    for (( i = 0; i < 100; i++ )); do alive || break; sleep 0.1; done
    kill -KILL "${PIDS[@]}" 2>/dev/null || true
    wait "${PIDS[@]}" 2>/dev/null || true
    PIDS=()
}
trap 'log "stop signal: stopping the ranks"; stop_ranks; exit 143' TERM INT

# 0 once /health answers (rank 0 listens only after both ranks loaded and agreed); 1 when a rank exited.
wait_ready() {
    local started=${SECONDS} heartbeat=${SECONDS} p
    until curl --fail --silent --max-time 5 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
        for p in "${PIDS[@]}"; do kill -0 "${p}" 2>/dev/null || return 1; done
        (( SECONDS - started < WAIT_TIMEOUT )) || { stop_ranks; die "the API did not come up within ${WAIT_TIMEOUT} s"; }
        if (( SECONDS - heartbeat >= 60 )); then
            log "waiting for the API: $((SECONDS - started)) s (first start: each rank hashes the checkpoint once, then load and graphs)"
            heartbeat=${SECONDS}
        fi
        sleep 5
    done
}

# --- NSYS=1: Nsight Systems for a profiling run (NVIDIA's CUDA apt repository, which the CUDA base image carries) ---
if [[ "${NSYS}" == 1 ]] && ! command -v nsys >/dev/null; then
    log "NSYS=1: installing Nsight Systems"
    apt-get update -qq >/dev/null 2>&1 || true
    pkg="$(apt-cache search --names-only '^nsight-systems-[0-9]' 2>/dev/null | awk '{print $1}' | sort -V | tail -1)"
    [[ -n "${pkg}" ]] && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "${pkg}" >/dev/null 2>&1 || true
    command -v nsys >/dev/null || for b in /opt/nvidia/nsight-systems/*/bin/nsys /usr/local/cuda/bin/nsys; do
        [[ -x "${b}" ]] && ln -sf "${b}" /usr/local/bin/nsys && break; done
    command -v nsys >/dev/null || die "NSYS=1 but Nsight Systems could not be installed (${pkg:-no package found})"
    log "NSYS=1: $(nsys --version 2>&1 | head -1); ranks start under nsys launch, sessions tf-r0 and tf-r1"
fi

# --- context window (Mia's CONTEXT=auto) ---
# The first start tries CONTEXT_MAX; when the engine refuses it with its memory figures, start
# again with the window they allow. The window that served is kept for the next boot.
FIT_FILE="${STATE_DIR}/context-fit.tsv"
FIT_KEY=$(printf '%s|' "${PATCHES_HASH}" "${MODEL_REV}" "${PARALLEL}" "${KV}" "${KV_PAGES}" "${DENSE}" "${HEAD}" \
    "${VISION}" "${VISION_MAX_IMAGES}" "${DRAFTER}" "${DRAFTER_BITS}" "${MEMORY_RESERVE_GIB}" "${PROMPT_CACHE_GIB}" \
    "${CONTEXT_MAX}" "${SERVE_EXTRA_ARGS}" \
    "$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | sort | tr '\n' ';')" \
    | sha256sum | cut -c1-16)   # the GPUs too: the volume can move to another machine
remembered_context() { [[ -f "${FIT_FILE}" ]] && awk -F'\t' -v k="${FIT_KEY}" '$1 == k { v = $2 } END { if (v != "") print v }' "${FIT_FILE}"; }
remember_context() {
    { [[ ! -f "${FIT_FILE}" ]] || awk -F'\t' -v k="${FIT_KEY}" '$1 != k' "${FIT_FILE}"
      printf '%s\t%s\t%s\n' "${FIT_KEY}" "$1" "$(date -u +%FT%TZ)"; } > "${FIT_FILE}.tmp"
    mv -- "${FIT_FILE}.tmp" "${FIT_FILE}"
}
# A smaller window the engine's memory refusals in the ranks' logs allow; nothing when they show
# none. Copied from Mia's start.sh fit_context (Apache-2.0).
#
# Ours, for shared KV pages (KV_PAGES=on, the default): the engine's own window takes its pages from
# the same budget as the other streams' fixed parts (cuda_kv_pool.zig), so the window that fits is
# (budget - others) / (GiB a token), not budget / (GiB a token): Mia's formula left the others out,
# its window was refused again ("--parallel N needs X GiB for its other streams' fixed parts ...")
# and that refusal names no window. The log holds every attempt of this start, oldest first, so a
# later attempt can use an earlier one's GiB a token.
fit_context() {   # fit_context <log file> <asked window>
    python3 - "$1" "$2" "${CONTEXT_FIT_MARGIN}" "${CONTEXT}" "${CONTEXT_FIT_FIXED_GIB:-0.4}" "${PARALLEL}" <<'PY'
import re, sys
text = open(sys.argv[1], errors="replace").read()
asked, margin, auto, fixed = int(sys.argv[2]), float(sys.argv[3]), sys.argv[4] == "auto", float(sys.argv[5])
streams = int(sys.argv[6]) if sys.argv[6].isdigit() else 1
num = r"([0-9]+(?:\.[0-9]+)?)"
w = None
nostream = list(re.finditer(r"one at a ([0-9]+)-token window takes " + num + r" GiB of KV pages, and the budget leaves " + num + " GiB", text))
toomany = list(re.finditer(r"--parallel ([0-9]+) needs " + num + r" GiB for its other streams' fixed parts, state runs and a page each, "
                           r"and the CUDA memory budget leaves " + num + " GiB", text))
nostream = [m for m in nostream if float(m.group(2)) > 0 and int(m.group(1)) > 0]
per_token = float(nostream[-1].group(2)) / int(nostream[-1].group(1)) if nostream else None  # GiB a token
if toomany and (not nostream or toomany[-1].start() > nostream[-1].start()):
    others, room = float(toomany[-1].group(2)), float(toomany[-1].group(3))
    w = (room - others) / per_token * margin if per_token else asked * 0.75
    if w >= asked:  # the figures say it fits, the engine said no: step down instead
        w = asked * 0.85
elif nostream:
    room = float(nostream[-1].group(3))
    w = (room - fixed * max(streams - 1, 0)) / per_token * margin
named = re.findall(r"largest fitting prompt-plus-reply window: ([0-9]+) tokens", text)
if named:
    w = min(int(x) for x in named)
if w is None:  # windows a stream (--kv-cache fp8): the engine's own stream is in the model's bytes, so N share room + one
    m = re.findall(r"--parallel ([0-9]+) needs " + num + r" GiB for its streams at a ([0-9]+)-token window, "
                   r"and the CUDA memory budget leaves " + num + " GiB", text)
    fits = []
    for g in m:
        n, x, w0, r = int(g[0]), float(g[1]), int(g[2]), float(g[3])
        s = x / max(n - 1, 1)                    # one stream at w0
        f = min(fixed, s / 2)                    # its fixed part
        if s > f > 0 or s > 0:
            per_token = (s - f) / w0             # GiB a token
            fits.append(((r + s) / n - f) / per_token * margin)
    if fits:
        w = min(fits)
if w is None:
    m = re.findall(r"one at a ([0-9]+)-token window takes " + num + r" GiB, and " + num + " GiB is left after", text)
    if m:
        w0, s, r = int(m[-1][0]), float(m[-1][1]), float(m[-1][2])
        if s > 0:
            w = w0 * r / s * margin
if w is None and auto and re.search(r"\(OutOfMemory\)|CUDA_ERROR_OUT_OF_MEMORY", text):
    w = asked / 2  # the engine's own window did not allocate: no figures to scale by
if w is not None:
    w = int(w) // 1024 * 1024
    if 8192 <= w < asked:
        print(w)
PY
}

if [[ "${CONTEXT}" == auto ]]; then
    CTX="$(remembered_context || true)"
    if [[ -n "${CTX}" ]]; then log "context: ${CTX} (kept from an earlier start with these settings and GPUs; delete ${FIT_FILE} to try ${CONTEXT_MAX} again)"
    else CTX="${CONTEXT_MAX}"; log "context: trying ${CTX}, then the largest window the engine's memory refusal allows"; fi
else
    CTX="${CONTEXT}"
fi

ATTEMPT=1
RUN_DIRS=()
while :; do
    RUN_DIR="${LOG_DIR}/run-$(date -u +%Y%m%dT%H%M%SZ)-${ATTEMPT}"
    RUN_DIRS+=("${RUN_DIR}")
    mkdir -p "${RUN_DIR}"
    ln -sfn -- "${RUN_DIR}" "${LOG_DIR}/current"
    build_serve_args "${CTX}"
    log "attempt ${ATTEMPT}: ${TF_BIN} serve ${MODEL_VIEW} ${SERVE_ARGS[*]}"
    log "rank 1 on GPU 1, rank 0 (HTTP on port ${PORT}, vision tower) on GPU 0; logs in ${RUN_DIR}"
    start_ranks "${RUN_DIR}"
    wait_ready && break

    new=""
    # every attempt of this start, oldest first: a later refusal is sized with an earlier one's figures
    [[ "${CONTEXT_RETRY}" != 1 ]] || new="$(fit_context <(for d in "${RUN_DIRS[@]}"; do cat "${d}"/rank*.log 2>/dev/null; done) "${CTX}" || true)"
    # On KV pages a refusal can name what fits ("fits: ... --context T"); under CONTEXT=auto that wins.
    if grep -qh "for its other streams' fixed parts" "${RUN_DIR}"/rank*.log 2>/dev/null; then
        fits="$(grep -ho 'fits: .*' "${RUN_DIR}"/rank*.log 2>/dev/null | tail -1 || true)"
        t="$(grep -o -- '--context [0-9]*' <<< "${fits}" | grep -o '[0-9]*$' || true)"
        if [[ "${CONTEXT}" == auto && -n "${t}" ]] && (( t >= 8192 && t < CTX )); then
            new=$(( t * 99 / 100 / 1024 * 1024 ))
        fi
        log "the KV page pool cannot hold ${PARALLEL} streams' fixed parts beside a ${CTX}-token window${fits:+. ${fits}}"
    fi
    stop_ranks
    for f in "${RUN_DIR}"/rank*.log; do log "--- ${f} (last 15 lines)"; tail -n 15 -- "${f}" || true; done
    if [[ -z "${new}" ]] || (( ATTEMPT > CONTEXT_RETRIES )); then
        # RunPod restarts a container that exits. Under CONTEXT=auto keep a smaller window for that
        # restart, so it does not begin at CONTEXT_MAX again and loop (seen on 2026-12-15).
        if [[ "${CONTEXT}" == auto ]]; then
            next="${new:-$(( CTX / 2 / 1024 * 1024 ))}"
            if (( next >= 8192 && next < CTX )); then
                remember_context "${next}"
                log "the next start tries --context ${next} (kept in ${FIT_FILE})"
            fi
        fi
        die "a rank exited during startup (attempt ${ATTEMPT}, --context ${CTX}). Lower CONTEXT or PARALLEL, or raise MEMORY_RESERVE_GIB."
    fi
    warn "memory holds less than a ${CTX}-token window at --parallel ${PARALLEL}; starting again with --context ${new}"
    ATTEMPT=$(( ATTEMPT + 1 ))
    CTX="${new}"
done

log "GLM-5.3-Flash is LIVE on port ${PORT} (context ${CTX}, ${DRAFTER} drafts)"
[[ "${CONTEXT}" != auto ]] || remember_context "${CTX}"
pool="$(grep -ho 'taking [0-9]* pages of 512 rows' "${RUN_DIR}/rank0.log" 2>/dev/null | tail -1 | grep -o '[0-9]*' | head -1 || true)"
[[ -z "${pool}" ]] || log "KV pool: ${pool} pages = $(( pool * 512 )) tokens shared by ${PARALLEL} streams"
[[ "${PARALLEL}" == auto ]] || grep -qE "(^|[^0-9])${PARALLEL} streams? at once" "${RUN_DIR}/rank0.log" 2>/dev/null \
    || warn "the engine serves fewer than PARALLEL=${PARALLEL} streams at once; see the startup line in ${RUN_DIR}/rank0.log"
nvidia-smi --query-gpu=index,memory.used,memory.total,power.draw,power.limit --format=csv,noheader | sed 's/^/[entrypoint] GPU /' || true

# Smoke test as in Mia's start.sh (a warning here: RunPod would restart the container in a loop)
if curl --fail --silent --show-error --max-time 180 "http://127.0.0.1:${PORT}/v1/chat/completions" \
     --header @<(printf 'Authorization: Bearer %s\n' "${TENSORFOLD_API_KEY%%,*}") \
     -H 'Content-Type: application/json' \
     -d "{\"model\":\"${SERVED_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly: ready\"}],\"temperature\":0,\"max_tokens\":32,\"chat_template_kwargs\":{\"enable_thinking\":false}}" \
     > "${RUN_DIR}/smoke.json"; then
    log "smoke test: $(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["choices"][0]["message"].get("content","").strip()[:80])' "${RUN_DIR}/smoke.json" 2>/dev/null || echo 'unreadable reply')"
else
    warn "smoke test failed, see ${RUN_DIR}/rank0.log"
fi

# ---------- 5) Supervise ----------
rc=0
wait -n "${PIDS[@]}" || rc=$?
log "a rank exited (exit ${rc}); stopping the other"
stop_ranks
exit $(( rc == 0 ? 1 : rc ))
