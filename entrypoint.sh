#!/usr/bin/env bash
# entrypoint.sh: runs inside our image on a RunPod Pod with 2x RTX PRO 6000.
# Replaces the in-container part of Mia's host-side start.sh (PRD 5.2):
#   1. checks  2. downloads weights to /workspace  3. config overlay  4. starts rank 1, then rank 0
#   5. if one rank exits, stops the other and exits non-zero (RunPod restarts the container)
#
# All settings come from the RunPod template's environment variables. See README.md.
set -euo pipefail

# shellcheck source=pins.env
. /opt/runpod/pins.env
# shellcheck disable=SC1091
. /opt/runpod/build-info

WORKSPACE="${WORKSPACE:-/workspace}"
MODEL_DIR="${WORKSPACE}/model"
DFLASH2_DIR="${WORKSPACE}/dflash2"
STATE_DIR="${WORKSPACE}/.state"
LOG_DIR="${WORKSPACE}/logs"

DRAFTER="${DRAFTER:-mtp}"                 # mtp (default, MIT) | dflash2 (faster, CC BY-NC-ND) | none
PARALLEL="${PARALLEL:-4}"
CONTEXT="${CONTEXT:-auto}"
THINKING="${THINKING:-0}"
REASONING_EFFORT="${REASONING_EFFORT:-high}"
PORT="${PORT:-8000}"
GPU_PRICE_PER_HR="${GPU_PRICE_PER_HR:-5.44}"
MIN_FREE_VRAM_MIB="${MIN_FREE_VRAM_MIB:-90000}"
MIN_SHM_MIB="${MIN_SHM_MIB:-1024}"
FORCE_DOWNLOAD="${FORCE_DOWNLOAD:-0}"

mkdir -p "${LOG_DIR}" "${STATE_DIR}"
exec > >(tee -a "${LOG_DIR}/entrypoint-$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1

log() { echo "[entrypoint] $(date -u +%FT%TZ) $*"; }
die() { log "ERROR: $*"; exit 1; }

log "image ${IMAGE_TAG}, recipe ${RECIPE_COMMIT:0:12}, TensorFold ${TF_REF:0:12}"
log "settings: DRAFTER=${DRAFTER} PARALLEL=${PARALLEL} CONTEXT=${CONTEXT} THINKING=${THINKING} REASONING_EFFORT=${REASONING_EFFORT} PORT=${PORT}"

# ---------- 0) Optional SSH (RunPod sets PUBLIC_KEY from your account's SSH keys) ----------
if [[ -n "${PUBLIC_KEY:-}" ]]; then
    if mkdir -p /root/.ssh /run/sshd && chmod 700 /root/.ssh &&
       printf '%s\n' "${PUBLIC_KEY}" > /root/.ssh/authorized_keys &&
       chmod 600 /root/.ssh/authorized_keys && ssh-keygen -A >/dev/null &&
       /usr/sbin/sshd -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no \
                      -o PermitRootLogin=prohibit-password; then
        log "sshd started on port 22"
    else
        log "WARNING: sshd failed to start"   # SSH must not take the API down
    fi
fi

# ---------- 1) Checks, before paying for a 164 GiB download ----------
[[ -n "${TENSORFOLD_API_KEY:-}" ]] || die "set TENSORFOLD_API_KEY (the RunPod proxy URL is public)"
case "${DRAFTER}" in
    mtp|none) ;;
    dflash2) log "NOTE: the DFlash2 drafter is CC BY-NC-ND 4.0, non-commercial use only" ;;
    *) die "DRAFTER must be mtp, dflash2 or none, not '${DRAFTER}'" ;;
esac
case "${THINKING}" in 0|1) ;; *) die "THINKING must be 0 or 1" ;; esac

command -v nvidia-smi >/dev/null || die "nvidia-smi not found: no GPU in this container"
mapfile -t GPUS < <(nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader,nounits)
(( ${#GPUS[@]} >= 2 )) || die "need 2 GPUs, found ${#GPUS[@]}"
(( ${#GPUS[@]} == 2 )) || log "WARNING: ${#GPUS[@]} GPUs visible, the recipe uses the first 2 (TP=2)"
for g in "${GPUS[@]:0:2}"; do
    IFS=', ' read -r idx _ <<< "${g}"
    free_mib="$(awk -F', *' '{print $3}' <<< "${g}")"
    log "GPU ${g}"
    (( free_mib >= MIN_FREE_VRAM_MIB )) || die "GPU ${idx} has only ${free_mib} MiB free (need ${MIN_FREE_VRAM_MIB})"
done

cuda_ver="$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9]*\)\.\([0-9]*\).*/\1.\2/p' | head -n1)"
log "driver supports CUDA ${cuda_ver:-unknown}"
[[ "${cuda_ver%%.*}" =~ ^[0-9]+$ ]] && (( ${cuda_ver%%.*} >= 13 )) \
    || die "the host driver must support CUDA 13 (image is CUDA 13.3); set allowed CUDA versions to 13.x"

shm_mib=$(( $(df -k --output=size /dev/shm | tail -n1) / 1024 ))
log "/dev/shm ${shm_mib} MiB"
(( shm_mib >= MIN_SHM_MIB )) || log "WARNING: /dev/shm is small (${shm_mib} MiB); NCCL between the ranks may fail"

nvidia-smi topo -m > "${LOG_DIR}/gpu-topo.txt" 2>&1 || true
log "GPU topology written to ${LOG_DIR}/gpu-topo.txt"

# ---------- 2) Download what is missing (resumable) ----------
# Files land in place; a .complete-<rev> marker says the snapshot is whole.
complete() { [[ -f "$1/.complete-$2" ]]; }

download() {   # download <repo> <rev> <dir>
    local repo="$1" rev="$2" dir="$3" start secs bytes
    mkdir -p "${dir}"
    # Fail before downloading if the volume is too small (files already there count as done)
    /opt/hf/bin/python - "${repo}" "${rev}" "${dir}" <<'PY' || die "disk check for ${repo} failed"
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
    start="$(date +%s)"; bytes="$(du -sb "${dir}" | cut -f1)"
    log "download start: ${repo}@${rev:0:12} -> ${dir}"
    local attempt rc=1
    for attempt in 1 2 3 4 5; do
        rc=0; hf download "${repo}" --revision "${rev}" --local-dir "${dir}" >/dev/null || rc=$?
        [[ "${rc}" == 0 ]] && break
        log "download attempt ${attempt} of 5 failed (exit ${rc})"
        sleep 15
    done
    [[ "${rc}" == 0 ]] || die "download of ${repo} failed"
    secs=$(( $(date +%s) - start )); (( secs > 0 )) || secs=1
    bytes=$(( $(du -sb "${dir}" | cut -f1) - bytes ))
    log "download end: $(awk -v b="${bytes}" -v s="${secs}" -v p="${GPU_PRICE_PER_HR}" \
        'BEGIN { printf "%.1f GB in %d s, avg %.0f MB/s, GPU cost ~$%.2f at $%.2f/hr", b/1e9, s, b/1e6/s, s/3600*p, p }')"
    rm -f "${dir}"/.complete-*
    touch "${dir}/.complete-${rev}"
}

if [[ "${FORCE_DOWNLOAD}" == 1 ]] || ! complete "${MODEL_DIR}" "${MODEL_REV}"; then
    download "${MODEL_REPO}" "${MODEL_REV}" "${MODEL_DIR}"
else
    log "checkpoint already on disk (${MODEL_REV:0:12})"
fi
if [[ "${DRAFTER}" == dflash2 ]]; then
    if [[ "${FORCE_DOWNLOAD}" == 1 ]] || ! complete "${DFLASH2_DIR}" "${DFLASH2_REV}"; then
        download "${DFLASH2_REPO}" "${DFLASH2_REV}" "${DFLASH2_DIR}"
    else
        log "DFlash2 drafter already on disk (${DFLASH2_REV:0:12})"
    fi
fi

# ---------- 3) Config overlay (bits: 4 for mixed-width EXL3), as Mia's start.sh step 3 ----------
# TODO(D4): copy the exact overlay from Mia's start.sh. It writes into ${STATE_DIR}, never
# into ${MODEL_DIR}, so the downloaded snapshot stays byte-identical to the pinned revision.
apply_overlay() {
    die "config overlay not wired yet (PRD D4: copy it from Mia's start.sh)"
}
apply_overlay

# ---------- 4) Start the two ranks ----------
# Per-shard checkpoint hashes are cached under $HOME, so keep it on the volume.
export HOME="${WORKSPACE}/zig-home"
mkdir -p "${HOME}"

# NCCL between the two ranks over loopback (Mia's settings)
export NCCL_COMM_ID="127.0.0.1:29583"
export NCCL_P2P_LEVEL=SYS
export NCCL_SOCKET_IFNAME=lo
export NCCL_IB_DISABLE=1

if command -v tensorfold-native >/dev/null; then
    tensorfold-native capabilities --json > "${LOG_DIR}/capabilities.json" 2>&1 \
        && log "capabilities written to ${LOG_DIR}/capabilities.json" \
        || log "WARNING: tensorfold-native capabilities failed, see ${LOG_DIR}/capabilities.json"
fi

# TODO(D4): the exact rank command lines and per-rank environment from Mia's
# `DRY_RUN=1 ./start.sh` output. Map our variables onto her flags:
#   PARALLEL -> --parallel, CONTEXT -> context, THINKING=0 -> --no-thinking,
#   REASONING_EFFORT -> --reasoning-effort, DRAFTER -> mtp | dflash2 (${DFLASH2_DIR}) | none,
#   PORT -> HTTP port (rank 0 only), TENSORFOLD_API_KEY -> API key (from env, not argv),
#   KV=fp8, KV_PAGES=on, DENSE=q8, HEAD=bf16, MEMORY_RESERVE_GIB=4, --vision, no video.
rank_cmd() {   # rank_cmd <rank>: prints the command, one argument per line
    die "rank command lines not wired yet (PRD D4: copy them from DRY_RUN=1 ./start.sh)"
}

start_rank() {
    local rank="$1" cmd
    mapfile -t cmd < <(rank_cmd "${rank}")
    (( ${#cmd[@]} )) || die "empty command for rank ${rank}"
    log "rank ${rank}: ${cmd[*]}"
    "${cmd[@]}" > >(sed -u "s/^/[rank${rank}] /" | tee -a "${LOG_DIR}/rank${rank}.log") 2>&1 &
    PIDS[rank]=$!
}

declare -a PIDS
stop_all() {
    trap - TERM INT
    log "stopping ranks"
    kill "${PIDS[@]}" 2>/dev/null || true
    wait || true
}
trap 'stop_all; exit 143' TERM INT

start_rank 1
sleep 2
start_rank 0
log "ranks started (pids ${PIDS[*]}), API on port ${PORT} once loaded"

rc=0
wait -n "${PIDS[@]}" || rc=$?
log "a rank exited (exit ${rc}); stopping the other"
stop_all
exit $(( rc == 0 ? 1 : rc ))
