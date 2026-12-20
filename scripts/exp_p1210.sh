#!/usr/bin/env bash
# Experimental image (Mia's 1210 Spark patch stack + our 0097 fix) on the current (mcg) checkpoint.
#   1. FP8 prompt kernels on, MTP drafter: prefill x2 (4K-128K, plus ~59.5K: the 0097 crash case), needle 60K/128K,
#      tool calls, standard prompts (greedy texts, to compare with the FP8-off pass).
#   2. FP8 on, no drafter: the plain engine step (--standard's "step"), for the step-time gap to Mia's 7.05 ms.
#   3. FP8 off, MTP drafter: prefill x2 and standard prompts, the same engine without the FP8 kernels.
# Each pass switches the pod's env (a restart, weights cached on the volume), waits for LIVE, then measures.
#   POD_ID=... TENSORFOLD_API_KEY=... IMG=ghcr.io/...-p1210 [SKIP_FIRST_UPDATE=1] [PASSES="1 2 3"] scripts/exp_p1210.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export POD_ID="${POD_ID:?set POD_ID}" TENSORFOLD_API_KEY="${TENSORFOLD_API_KEY:?set TENSORFOLD_API_KEY}"
export BASE_URL="https://${POD_ID}-8000.proxy.runpod.net"
IMG="${IMG:?set IMG to the p1210 image tag}"
PASSES="${PASSES:-1 2 3}"
BASE='"TF_GLM_CHUNK_SOLO":"2048","TF_GLM_OVERLAP_PIECES":"3","TF_GLM_INDEX_CUDA":"1"'
ON='"TF_GLM_EXPERTS_FP8_TC":"1","TF_GLM_PFDENSE_FP8_TC":"1","TF_GLM_MLA_FP8_TC":"1","TF_GLM_PFD_FP8_256":"1"'
OFF='"TF_GLM_EXPERTS_FP8_TC":"0","TF_GLM_PFDENSE_FP8_TC":"0","TF_GLM_MLA_FP8_TC":"0","TF_GLM_PFD_FP8_256":"0"'
SIZES=(4096 16384 65536 131072 65455)   # 65455 words-target: ~59,520 tokens = 7 x 8192 + ~2180, the 0097 case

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

switch() {  # label, env-json, extra runpodctl args...
    local label=$1 env=$2; shift 2
    echo "=== $label: $env $*"
    if [[ "${SKIP_FIRST_UPDATE:-0}" == 1 ]]; then SKIP_FIRST_UPDATE=0   # pod already set and started
    else runpodctl pod update "$POD_ID" --env "$env" "$@" >/dev/null; fi
    wait_live
    mkdir -p "results/$label"
    ssh -o BatchMode=yes $POD_SSH 'cat /opt/runpod/build-info; grep -hiE "fp8|mul1|mcg|pair|kv pool|context|LIVE|warn|error" \
        /workspace/logs/entrypoint-*.log /workspace/logs/current/rank0.log | tail -60' > "results/$label/startup.txt" 2>&1 || true
}

alive() {  # the engine still up after a pass (a BadChunk-style stop restarts it)
    ssh -o BatchMode=yes $POD_SSH 'grep -h "rank exited\|BadChunk" /workspace/logs/entrypoint-*.log | tail -3' || true
}

for p in $PASSES; do case $p in
1)  switch x-mcg-fp8on "{$BASE,$ON,\"DRAFTER\":\"mtp\"}" --image "$IMG"
    python3 scripts/bench.py --label x-mcg-fp8on --prefill "${SIZES[@]}" --streams
    python3 scripts/bench.py --label x-mcg-fp8on-2 --prefill "${SIZES[@]}" --streams
    alive
    python3 scripts/axel_suite.py --label x-mcg-fp8on needle --needle-tokens 60000 128000 || echo "needle failed"
    python3 scripts/axel_suite.py --label x-mcg-fp8on tools || echo "tools failed"
    python3 scripts/bench.py --label x-mcg-fp8on-std --standard --prefill --streams 1 2 3 4 || echo "standard failed" ;;
2)  switch x-mcg-fp8on-none "{$BASE,$ON,\"DRAFTER\":\"none\"}" --image "$IMG"
    python3 scripts/bench.py --label x-mcg-fp8on-none --standard --prefill --streams || echo "standard failed" ;;
3)  switch x-mcg-fp8off "{$BASE,$OFF,\"DRAFTER\":\"mtp\"}" --image "$IMG"
    python3 scripts/bench.py --label x-mcg-fp8off --prefill "${SIZES[@]}" --streams
    python3 scripts/bench.py --label x-mcg-fp8off-2 --prefill "${SIZES[@]}" --streams
    python3 scripts/bench.py --label x-mcg-fp8off-std --standard --prefill --streams 1 2 3 4 || echo "standard failed"
    alive ;;
esac; done
echo DONE
