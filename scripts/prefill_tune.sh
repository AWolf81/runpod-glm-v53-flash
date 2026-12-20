#!/usr/bin/env bash
# Prefill settings A/B on one pod: for each setting, set the pod's variables (a restart), wait for LIVE,
# record rank 0's memory lines, then run scripts/bench.py's prefill twice (no decode).
#
#   POD_ID=<id> TENSORFOLD_API_KEY=... scripts/prefill_tune.sh base solo4096 pieces2 pieces1 [name=JSON ...]
#   FIRST_IS_CURRENT=1: the pod already runs the first setting, so it is measured without a restart.
#
# Built-in settings (every key is always sent, because `runpodctl pod update --env` merges):
#   base      TF_GLM_CHUNK_SOLO=2048 TF_GLM_OVERLAP_PIECES=3 TF_GLM_INDEX_CUDA=1 (the engine's defaults)
#   solo4096  TF_GLM_CHUNK_SOLO=4096
#   pieces2 / pieces1   TF_GLM_OVERLAP_PIECES=2 / 1
#   scores    TF_GLM_INDEX_CUDA=scores
# Or name=JSON for anything else, e.g. 'best={"TF_GLM_CHUNK_SOLO":"4096","TF_GLM_INDEX_CUDA":"scores"}';
# its keys go over base's. Results: results/pf-<name>-<n>/bench.json and results/pf-<name>-<n>/startup.txt.
set -euo pipefail
: "${POD_ID:?set POD_ID}" "${TENSORFOLD_API_KEY:?set TENSORFOLD_API_KEY}"
SIZES=(${PREFILL_SIZES:-4096 16384 65536 131072})
REPS="${REPS:-2}"
here="$(cd "$(dirname "$0")" && pwd)"
export BASE_URL="https://${POD_ID}-8000.proxy.runpod.net"

settings() {
    python3 - "$1" <<'PY'
import json, sys
base = {"TF_GLM_CHUNK_SOLO": "2048", "TF_GLM_OVERLAP_PIECES": "3", "TF_GLM_INDEX_CUDA": "1"}
named = {"base": {}, "solo4096": {"TF_GLM_CHUNK_SOLO": "4096"}, "pieces2": {"TF_GLM_OVERLAP_PIECES": "2"},
         "pieces1": {"TF_GLM_OVERLAP_PIECES": "1"}, "scores": {"TF_GLM_INDEX_CUDA": "scores"}}
arg = sys.argv[1]
name, _, js = arg.partition("=")
over = json.loads(js) if js else named[name]
print(name); print(json.dumps({**base, **over}))
PY
}

ssh_of() {  # "root@ip -p port" from the pod's public port 22
    runpodctl pod get "${POD_ID}" | python3 -c '
import json, sys
d = json.load(sys.stdin)
s = d.get("ssh") or {}
if s.get("ip") and s.get("port"):
    print("root@%s -p %s" % (s["ip"], s["port"]))'
}

wait_live() {  # until /v1/models answers with the key, then until SSH is reachable
    local t0=$SECONDS
    sleep 60
    until curl -fsS -m 10 -H "Authorization: Bearer ${TENSORFOLD_API_KEY}" "${BASE_URL}/v1/models" >/dev/null 2>&1; do
        (( SECONDS - t0 < 3600 )) || { echo "not LIVE after 60 min" >&2; return 1; }
        sleep 20
    done
    echo "LIVE after $(( SECONDS - t0 )) s"
    until POD_SSH="$(ssh_of)" && [[ -n "${POD_SSH}" ]] \
        && ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new ${POD_SSH} true 2>/dev/null; do
        sleep 10
    done
    export POD_SSH
}

for arg in "$@"; do
    { read -r name; read -r env; } < <(settings "${arg}")
    echo "=== ${name}: ${env}"
    if [[ "${FIRST_IS_CURRENT:-0}" == 1 ]]; then   # the pod already runs this setting: no restart
        FIRST_IS_CURRENT=0
    else
        runpodctl pod update "${POD_ID}" --env "${env}" >/dev/null
    fi
    wait_live
    out="${here}/../results/pf-${name}-1"
    mkdir -p "${out}"
    # shellcheck disable=SC2086
    ssh -o BatchMode=yes ${POD_SSH} 'grep -hiE "kv pool|pages|prompt cache|context|window|solo|pieces|settings" \
        /workspace/logs/current/rank0.log | tail -40; cat /workspace/.state/context-fit.tsv 2>/dev/null' \
        > "${out}/startup.txt" 2>&1 || true
    for n in $(seq 1 "${REPS}"); do
        python3 "${here}/bench.py" --label "pf-${name}-${n}" --prefill "${SIZES[@]}" --streams
    done
done
