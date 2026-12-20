#!/usr/bin/env bash
# Step-time run (2026-12-20 plan): where the plain decode step goes on the 1210 image, and what HEAD/DENSE save.
#   ref  main image, no drafter: step and the NLL reference for the image comparison.
#   d2   1210 image, FP8 on, DFlash2: standard prompts (the real-use figure) and the 1210 NLL reference.
#   prof 1210, no drafter, TF_GLM_PROF=1: the step's sections (rank logs' "glm prof" lines).
#   h8   1210, no drafter, HEAD=q8: step and NLL.
#   q6   1210, no drafter, HEAD=q8 DENSE=q6: step and NLL.
#   q4   1210, no drafter, HEAD=q8 DENSE=q4: step and NLL.
# Each pass sets every key (runpodctl pod update --env merges), restarts, waits for LIVE, then measures.
#   POD_ID=... TENSORFOLD_API_KEY=... MAIN_IMG=... P1210_IMG=... [SKIP_FIRST_UPDATE=1] [PASSES="ref d2 prof h8 q6 q4"] \
#     scripts/exp_step.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export POD_ID="${POD_ID:?set POD_ID}" TENSORFOLD_API_KEY="${TENSORFOLD_API_KEY:?set TENSORFOLD_API_KEY}"
export BASE_URL="https://${POD_ID}-8000.proxy.runpod.net"
MAIN_IMG="${MAIN_IMG:?set MAIN_IMG}" P1210_IMG="${P1210_IMG:?set P1210_IMG}"
PASSES="${PASSES:-ref d2 prof h8 q6 q4}"
COMMON='"PARALLEL":"4","CONTEXT":"524288","THINKING":"0","REASONING_EFFORT":"high","GPU_PRICE_PER_HR":"5.38"'
FP8='"TF_GLM_EXPERTS_FP8_TC":"1","TF_GLM_PFDENSE_FP8_TC":"1","TF_GLM_MLA_FP8_TC":"1","TF_GLM_PFD_FP8_256":"1"'
KEY="\"TENSORFOLD_API_KEY\":\"${TENSORFOLD_API_KEY}\""

ssh_of() { runpodctl pod get "$POD_ID" | python3 -c '
import json, sys
s = json.load(sys.stdin).get("ssh") or {}
if s.get("ip") and s.get("port"): print("root@%s -p %s" % (s["ip"], s["port"]))'; }

wait_live() {
    local t0=$SECONDS; sleep 90
    until curl -fsS -m 10 -H "Authorization: Bearer ${TENSORFOLD_API_KEY}" "${BASE_URL}/v1/models" >/dev/null 2>&1; do
        (( SECONDS - t0 < 3600 )) || { echo "not LIVE after 60 min"; return 1; }; sleep 20; done
    echo "LIVE after $(( SECONDS - t0 )) s"
    until POD_SSH="$(ssh_of)" && [[ -n "$POD_SSH" ]] && ssh -o BatchMode=yes -o ConnectTimeout=10 \
        -o StrictHostKeyChecking=accept-new $POD_SSH true 2>/dev/null; do sleep 10; done
    export POD_SSH
}

switch() {  # label, image, drafter, head, dense, prof
    local label=$1 img=$2
    local env="{$KEY,$COMMON,$FP8,\"DRAFTER\":\"$3\",\"HEAD\":\"$4\",\"DENSE\":\"$5\",\"TF_GLM_PROF\":\"$6\"}"
    echo "=== $label: image ${img##*:} DRAFTER=$3 HEAD=$4 DENSE=$5 TF_GLM_PROF=$6 ($(date -u +%H:%M) UTC)"
    if [[ "${SKIP_FIRST_UPDATE:-0}" == 1 ]]; then SKIP_FIRST_UPDATE=0
    else runpodctl pod update "$POD_ID" --env "$env" --image "$img" >/dev/null; fi
    wait_live
    mkdir -p "results/$label"
    ssh -o BatchMode=yes $POD_SSH 'cat /opt/runpod/build-info; grep -hiE "settings:|fp8|kv pool|context|LIVE|warn|error" \
        /workspace/logs/entrypoint-*.log /workspace/logs/current/rank0.log | tail -60' > "results/$label/startup.txt" 2>&1 || true
}

step() { STANDARD_TOKENS=64 python3 scripts/bench.py --label "$1" --standard --prefill --streams || echo "step failed"; }
nll() { python3 scripts/nll.py --label "$1" || echo "nll failed"; }

for p in $PASSES; do case $p in
ref)  switch s-main-none "$MAIN_IMG" none bf16 q8 0; step s-main-none; nll s-main-none ;;
d2)   switch s-1210-dflash2 "$P1210_IMG" dflash2 bf16 q8 0
      python3 scripts/bench.py --label s-1210-dflash2 --standard --prefill --streams || echo "standard failed"
      nll s-1210-dflash2 ;;
prof) switch s-1210-prof "$P1210_IMG" none bf16 q8 1; step s-1210-prof
      ssh -o BatchMode=yes $POD_SSH 'cd /workspace/logs/current; for r in rank0 rank1; do grep -h "glm prof" $r.log | sed "s/^/$r /"; done' \
          > results/s-1210-prof/prof.txt 2>&1 || true ;;
h8)   switch s-1210-headq8 "$P1210_IMG" none q8 q8 0; step s-1210-headq8; nll s-1210-headq8 ;;
q6)   switch s-1210-q8-q6 "$P1210_IMG" none q8 q6 0; step s-1210-q8-q6; nll s-1210-q8-q6 ;;
q4)   switch s-1210-q8-q4 "$P1210_IMG" none q8 q4 0; step s-1210-q8-q4; nll s-1210-q8-q4 ;;
# NLL only (a pass's quality run again, without the step): n-<pass>
n-q6)   switch s-1210-q8-q6 "$P1210_IMG" none q8 q6 0; nll s-1210-q8-q6 ;;
n-h8)   switch s-1210-headq8 "$P1210_IMG" none q8 q8 0; nll s-1210-headq8 ;;
n-d2)   switch s-1210-dflash2 "$P1210_IMG" none bf16 q8 0; nll s-1210-dflash2 ;;   # NLL does not depend on the drafter
n-ref)  switch s-main-none "$MAIN_IMG" none bf16 q8 0; nll s-main-none ;;
esac; done
cmp() { [[ -f results/$1/nll.json && -f results/$2/nll.json ]] && python3 scripts/nll.py --compare "$1" "$2" || true; }
cmp s-main-none s-1210-dflash2                       # the 1210 image against the main image
for x in s-1210-headq8 s-1210-q8-q6 s-1210-q8-q4; do cmp s-1210-dflash2 "$x"; done   # settings, same image
echo DONE
