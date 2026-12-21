#!/usr/bin/env bash
# Phase 0 of docs/step-plan.md: where the plain decode step goes, kernel by kernel, and what the engine's own decode
# switches are worth on RunPod's cards (their defaults were tuned on two GB10s). One restart a pass; every pass sets
# every key (runpodctl pod update --env merges), plain step (DRAFTER=none, HEAD=q8, P2P gather on) and NLL.
#   base     the defaults (the reference)
#   gsk1/2/4 TF_EXL3_GATEUP_SK=1/2/4: the routed experts' gate/up split-K (default: chosen by cost)
#   gbm0     TF_EXL3_GROUP_BM=0: the grouped EXL3 decode without its row-blocked grouping
#   kwide0   TF_GLM_KDA_DECODE_WIDE=0: the KDA decode step without the wide variant
#   hcfuse0  TF_GLM_HC_DEC_FUSE=0: hc_post + hc_pre unfused at decode
#   hcmma0   TF_GLM_HC_MMA=0: the hc projections without tensor cores
#   mla64_0  TF_GLM_MLA64=0
#   l2pf1    TF_GLM_L2PF=1: next weights into L2 on a side stream (upstream turns it on for GB10 only)
#   kpad1    TF_GLM_KDA_PAD=1
#   dsk2/4/8 TF_EXL3_DOWN_SK (patch 0099): the routed experts' down in 2, 4 or 8 K slices (default: 1, fused)
#   gsk8     TF_EXL3_GATEUP_SK=8 (patch 0099); dsk4gsk8 both
#   pelican  the pelican, thinking on at xhigh (Reasoning Effort: Max), MTP, MAX_TOKENS=131072, two runs
#   PREFIX   result labels results/<PREFIX>-<pass> (default sw)
#   nsys     NSYS=1: the ranks under Nsight Systems; one 128-token request recorded on both ranks; per-kernel
#            summaries (cuda_gpu_kern_sum) and rank 0's kernel trace into results/sw-nsys/
#   POD_ID=... TENSORFOLD_API_KEY=... IMG=... [SKIP_FIRST_UPDATE=1] [PASSES="base gsk1 ..."] scripts/exp_sweep.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export POD_ID="${POD_ID:?set POD_ID}" TENSORFOLD_API_KEY="${TENSORFOLD_API_KEY:?set TENSORFOLD_API_KEY}"
export BASE_URL="https://${POD_ID}-8000.proxy.runpod.net"
IMG="${IMG:?set IMG}"
P="${PREFIX:-sw}"   # result labels: results/<P>-<pass>
PASSES="${PASSES:-base nsys gsk1 gsk2 gsk4 gbm0 kwide0 hcfuse0 hcmma0 mla64_0 l2pf1 kpad1}"
COMMON='"PARALLEL":"4","CONTEXT":"524288","THINKING":"0","REASONING_EFFORT":"high","GPU_PRICE_PER_HR":"5.38","HEAD":"q8","DENSE":"q8","TF_GLM_P2P_GATHER":"1","TF_GLM_PROF":"0"'
KEY="\"TENSORFOLD_API_KEY\":\"${TENSORFOLD_API_KEY}\""
# the switches' defaults (GATEUP_SK 0 = not set: chosen by cost; L2PF 0 = off, as unset on sm_120)
declare -A DEF=([TF_EXL3_GATEUP_SK]=0 [TF_EXL3_GROUP_BM]=1 [TF_GLM_KDA_DECODE_WIDE]=1 [TF_GLM_HC_DEC_FUSE]=1
                [TF_GLM_HC_MMA]=1 [TF_GLM_MLA64]=1 [TF_GLM_L2PF]=0 [TF_GLM_KDA_PAD]=0 [NSYS]=0
                [TF_EXL3_DOWN_SK]=2 [DRAFTER]=none [MAX_TOKENS]=32768)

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

switch() {  # label, then KEY=VALUE overrides of DEF
    local label=$1; shift
    local -A v=(); local k kv env="{$KEY,$COMMON"
    for k in "${!DEF[@]}"; do v[$k]=${DEF[$k]}; done
    for kv in "$@"; do v[${kv%%=*}]=${kv#*=}; done
    for k in "${!v[@]}"; do env+=",\"$k\":\"${v[$k]}\""; done
    env+="}"
    echo "=== $label: ${*:-defaults} ($(date -u +%H:%M) UTC)"
    if [[ "${SKIP_FIRST_UPDATE:-0}" == 1 ]]; then SKIP_FIRST_UPDATE=0
    else runpodctl pod update "$POD_ID" --env "$env" --image "$IMG" >/dev/null; fi
    wait_live
    mkdir -p "results/$label"
    ssh -o BatchMode=yes $POD_SSH 'cat /opt/runpod/build-info; grep -hiE "settings:|p2p|nsys|kv pool|context|LIVE|warn|error" \
        /workspace/logs/entrypoint-*.log /workspace/logs/current/rank0.log | tail -60' > "results/$label/startup.txt" 2>&1 || true
}

step() { STANDARD_TOKENS=32 python3 scripts/bench.py --label "$1" --standard --prefill --streams || echo "step failed"; }
nll() { python3 scripts/nll.py --label "$1" || echo "nll failed"; }
alive() { ssh -o BatchMode=yes $POD_SSH 'grep -h "rank exited\|BadChunk\|P2pGatherFailed\|panic" /workspace/logs/entrypoint-*.log /workspace/logs/current/rank*.log | tail -3' || true; }
one() { python3 scripts/nll.py --compare ${P}-base "$1" 2>/dev/null || true; }

request() {  # one 128-token greedy request through the proxy
    curl -fsS -m 120 -H "Authorization: Bearer ${TENSORFOLD_API_KEY}" -H "Content-Type: application/json" \
        -d '{"model":"GLM-5.3-Flash","messages":[{"role":"user","content":"Explain, step by step, how a four-stroke petrol engine works."}],"max_tokens":128,"temperature":0,"ignore_eos":true,"chat_template_kwargs":{"enable_thinking":false}}' \
        "${BASE_URL}/v1/chat/completions" >/dev/null
}

nsys_pass() {
    switch ${P}-nsys NSYS=1
    request; request   # warm: first-request paths and the cost tables out of the record
    ssh -o BatchMode=yes $POD_SSH 'mkdir -p /workspace/prof; for r in 0 1; do nsys start --session=tf-r$r --sample=none --cpuctxsw=none --output=/workspace/prof/r$r --force-overwrite=true || echo "nsys start r$r failed"; done'
    request
    ssh -o BatchMode=yes $POD_SSH 'for r in 0 1; do nsys stop --session=tf-r$r || echo "nsys stop r$r failed"; done; sleep 5; cd /workspace/prof; ls -la;
        for r in 0 1; do nsys stats --report cuda_gpu_kern_sum --format csv --output r$r r$r.nsys-rep >/dev/null 2>&1 || echo "stats r$r failed"; done
        nsys stats --report cuda_gpu_trace --format csv --output r0 r0.nsys-rep >/dev/null 2>&1 || echo "trace r0 failed"; ls -la'
    scp -q -P "${POD_SSH##* }" "${POD_SSH%% *}:/workspace/prof/*.csv" results/${P}-nsys/ 2>/dev/null || echo "copy failed"
    ls results/${P}-nsys/
}

for p in $PASSES; do case $p in
base)    switch ${P}-base; step ${P}-base; nll ${P}-base ;;
nsys)    nsys_pass ;;
gsk1)    switch ${P}-gsk1 TF_EXL3_GATEUP_SK=1; step ${P}-gsk1; nll ${P}-gsk1; one ${P}-gsk1 ;;
gsk2)    switch ${P}-gsk2 TF_EXL3_GATEUP_SK=2; step ${P}-gsk2; nll ${P}-gsk2; one ${P}-gsk2 ;;
gsk4)    switch ${P}-gsk4 TF_EXL3_GATEUP_SK=4; step ${P}-gsk4; nll ${P}-gsk4; one ${P}-gsk4 ;;
gbm0)    switch ${P}-gbm0 TF_EXL3_GROUP_BM=0; step ${P}-gbm0; nll ${P}-gbm0; one ${P}-gbm0 ;;
kwide0)  switch ${P}-kwide0 TF_GLM_KDA_DECODE_WIDE=0; step ${P}-kwide0; nll ${P}-kwide0; one ${P}-kwide0 ;;
hcfuse0) switch ${P}-hcfuse0 TF_GLM_HC_DEC_FUSE=0; step ${P}-hcfuse0; nll ${P}-hcfuse0; one ${P}-hcfuse0 ;;
hcmma0)  switch ${P}-hcmma0 TF_GLM_HC_MMA=0; step ${P}-hcmma0; nll ${P}-hcmma0; one ${P}-hcmma0 ;;
mla64_0) switch ${P}-mla64-0 TF_GLM_MLA64=0; step ${P}-mla64-0; nll ${P}-mla64-0; one ${P}-mla64-0 ;;
l2pf1)   switch ${P}-l2pf1 TF_GLM_L2PF=1; step ${P}-l2pf1; nll ${P}-l2pf1; one ${P}-l2pf1 ;;
kpad1)   switch ${P}-kpad1 TF_GLM_KDA_PAD=1; step ${P}-kpad1; nll ${P}-kpad1; one ${P}-kpad1 ;;
# patch 0099 (needs an image with it): the routed experts' K slices for 188 SMs
dsk2)    switch ${P}-dsk2 TF_EXL3_DOWN_SK=2; step ${P}-dsk2; nll ${P}-dsk2; one ${P}-dsk2 ;;
dsk4)    switch ${P}-dsk4 TF_EXL3_DOWN_SK=4; step ${P}-dsk4; nll ${P}-dsk4; one ${P}-dsk4 ;;
dsk8)    switch ${P}-dsk8 TF_EXL3_DOWN_SK=8; step ${P}-dsk8; nll ${P}-dsk8; one ${P}-dsk8 ;;
gsk8)    switch ${P}-gsk8 TF_EXL3_GATEUP_SK=8; step ${P}-gsk8; nll ${P}-gsk8; one ${P}-gsk8 ;;
dsk4gsk8) switch ${P}-dsk4gsk8 TF_EXL3_DOWN_SK=4 TF_EXL3_GATEUP_SK=8; step ${P}-dsk4gsk8; nll ${P}-dsk4gsk8; one ${P}-dsk4gsk8 ;;
# the pelican at the highest effort (thinking on, xhigh = the checkpoint's "Reasoning Effort: Max"), MTP, replies up
# to 128K tokens; two runs, to set beside DeepSeek-V4.1-Flash + DSpark at effort 100 (runpod-deepseek-v41-flash)
pelican) switch ${P}-pelican-xhigh DRAFTER=mtp MAX_TOKENS=131072
         python3 scripts/axel_suite.py --label ${P}-pelican-xhigh --effort xhigh --repeat 2 pelican || echo "pelican failed" ;;
esac; alive; done
echo "== summary (plain step, ms)"
for d in results/${P}-*/bench.json; do python3 -c '
import json, sys
j = json.load(open(sys.argv[1])); s = j.get("step") or {}; a = ((j.get("standard") or {}).get("groups") or {}).get("all") or {}
print("%-22s %6s %6s" % (sys.argv[1].split("/")[1], s.get("ms_per_round"), a.get("ms_per_round")))' "$d"; done
echo DONE
