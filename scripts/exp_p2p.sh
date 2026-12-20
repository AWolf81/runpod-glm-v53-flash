#!/usr/bin/env bash
# Patch 0098 (one-host peer-to-peer gather) on a pod, plus NCCL small-message settings, one restart a pass:
#   on    P2P on, no drafter: plain step, NLL, prefill (4K, 16K and the ~59.5K pair-tail case)
#   prof  P2P on, TF_GLM_PROF=1: the step's sections (gather_a / gather_b against 1.8 ms on NCCL)
#   off   TF_GLM_P2P_GATHER=0: plain step and NLL (the bits must match "on")
#   mtp   P2P on, MTP drafter: the standard prompts (the real-use figure)
#   nccl  P2P off, NCCL_PROTO=LL NCCL_ALGO=Ring NCCL_MAX_NCHANNELS=2: plain step (last: --env cannot unset a key)
#   both  P2P on with those NCCL settings: plain step and NLL
#   POD_ID=... TENSORFOLD_API_KEY=... IMG=... [SKIP_FIRST_UPDATE=1] [PASSES="on prof off mtp nccl"] scripts/exp_p2p.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export POD_ID="${POD_ID:?set POD_ID}" TENSORFOLD_API_KEY="${TENSORFOLD_API_KEY:?set TENSORFOLD_API_KEY}"
export BASE_URL="https://${POD_ID}-8000.proxy.runpod.net"
IMG="${IMG:?set IMG}"
PASSES="${PASSES:-on prof off mtp nccl}"
COMMON='"PARALLEL":"4","CONTEXT":"524288","THINKING":"0","REASONING_EFFORT":"high","GPU_PRICE_PER_HR":"5.38","HEAD":"q8","DENSE":"q8"'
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

switch() {  # label, extra env JSON (no braces)
    local label=$1 env="{$KEY,$COMMON,$2}"
    echo "=== $label: $2 ($(date -u +%H:%M) UTC)"
    if [[ "${SKIP_FIRST_UPDATE:-0}" == 1 ]]; then SKIP_FIRST_UPDATE=0
    else runpodctl pod update "$POD_ID" --env "$env" --image "$IMG" >/dev/null; fi
    wait_live
    mkdir -p "results/$label"
    ssh -o BatchMode=yes $POD_SSH 'cat /opt/runpod/build-info; grep -hiE "settings:|p2p|nccl|roce|kv pool|context|LIVE|warn|error" \
        /workspace/logs/entrypoint-*.log /workspace/logs/current/rank0.log | tail -80' > "results/$label/startup.txt" 2>&1 || true
    grep -h "p2p gather" "results/$label/startup.txt" | tail -2 || true
}

step() { STANDARD_TOKENS=64 python3 scripts/bench.py --label "$1" --standard --prefill --streams || echo "step failed"; }
nll() { python3 scripts/nll.py --label "$1" || echo "nll failed"; }
alive() { ssh -o BatchMode=yes $POD_SSH 'grep -h "rank exited\|BadChunk\|P2pGatherFailed\|waited past" /workspace/logs/entrypoint-*.log /workspace/logs/current/rank*.log | tail -3' || true; }

for p in $PASSES; do case $p in
on)   switch p-on '"DRAFTER":"none","TF_GLM_P2P_GATHER":"1","TF_GLM_PROF":"0"'
      step p-on; nll p-on
      python3 scripts/bench.py --label p-on-prefill --prefill 4096 16384 65455 --streams || echo "prefill failed"
      alive ;;
prof) switch p-prof '"DRAFTER":"none","TF_GLM_P2P_GATHER":"1","TF_GLM_PROF":"1"'; step p-prof
      ssh -o BatchMode=yes $POD_SSH 'cd /workspace/logs/current; for r in rank0 rank1; do grep -h "glm prof" $r.log | sed "s/^/$r /"; done' \
          > results/p-prof/prof.txt 2>&1 || true ;;
off)  switch p-off '"DRAFTER":"none","TF_GLM_P2P_GATHER":"0","TF_GLM_PROF":"0"'; step p-off; nll p-off ;;
mtp)  switch p-on-mtp '"DRAFTER":"mtp","TF_GLM_P2P_GATHER":"1","TF_GLM_PROF":"0"'
      python3 scripts/bench.py --label p-on-mtp --standard --prefill --streams || echo "standard failed"; alive ;;
nccl) switch p-nccl-ll '"DRAFTER":"none","TF_GLM_P2P_GATHER":"0","TF_GLM_PROF":"0","NCCL_PROTO":"LL","NCCL_ALGO":"Ring","NCCL_MAX_NCHANNELS":"2"'
      step p-nccl-ll ;;
both) switch p-on-nccl-ll '"DRAFTER":"none","TF_GLM_P2P_GATHER":"1","TF_GLM_PROF":"0","NCCL_PROTO":"LL","NCCL_ALGO":"Ring","NCCL_MAX_NCHANNELS":"2"'
      step p-on-nccl-ll; nll p-on-nccl-ll ;;
esac; done
[[ -f results/p-off/nll.json && -f results/p-on/nll.json ]] && python3 scripts/nll.py --compare p-off p-on || true
echo DONE
