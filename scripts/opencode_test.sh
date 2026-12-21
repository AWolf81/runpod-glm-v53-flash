#!/usr/bin/env bash
# Real-life check: OpenCode (`opencode run`, non-interactive) solves a small coding task against the pod's model.
# The task (prompts/opencode/inventory/task.md): fix a bug and add a method in a tiny Python module so its tests pass.
# Per run: wall time, whether the agent's tests pass, hidden tests it never saw (prompts/opencode/inventory/hidden),
# whether it left the tests untouched, and the server's own figures for the run's requests (from its `done` lines).
#
#   POD_ID=... TENSORFOLD_API_KEY=... POD_SSH="root@<ip> -p <port>" [RUNS=3] [LABEL=oc-mtp] scripts/opencode_test.sh
#   on the pod itself: POD_ID=... TENSORFOLD_API_KEY=... POD_LOCAL=1 scripts/opencode_test.sh (opencode, pytest on PATH)
#
# OpenCode runs in a throwaway folder with its own config (XDG dirs; no user config, plugins or rules), the model as
# an OpenAI-compatible provider, and permissions limited to editing files and running pytest, ls and cat there.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${POD_ID:?set POD_ID}" "${TENSORFOLD_API_KEY:?set TENSORFOLD_API_KEY}"
# POD_LOCAL=1: run on the pod itself (OpenCode takes ~5 GB of RAM); the engine's log is then read directly
if [[ "${POD_LOCAL:-0}" == 1 ]]; then pod() { bash -c "$1"; }
else : "${POD_SSH:?set POD_SSH}"; pod() { ssh -o BatchMode=yes $POD_SSH "$1"; }; fi
RUNS="${RUNS:-3}"
LABEL="${LABEL:-oc}"
FIX=prompts/opencode/inventory
OUT="results/${LABEL}"
mkdir -p "$OUT"
command -v opencode >/dev/null || { echo "opencode not found"; exit 1; }
LOG='$(ls -t /workspace/logs/entrypoint-*.log | head -1)'

for i in $(seq 1 "$RUNS"); do
    w="$(mktemp -d)"
    mkdir -p "$w/repo" "$w/xdg-config/opencode" "$w/xdg-data"
    cp "$FIX"/repo/*.py "$w/repo/"
    git -C "$w/repo" init -q && git -C "$w/repo" add -A && git -C "$w/repo" -c user.name=t -c user.email=t@localhost commit -qm start
    sha_before="$(sha256sum "$w/repo/test_inventory.py" | cut -d' ' -f1)"
    cat > "$w/xdg-config/opencode/opencode.json" <<EOF
{
  "\$schema": "https://opencode.ai/config.json",
  "provider": {
    "runpod": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "RunPod GLM-5.3-Flash",
      "options": { "baseURL": "https://${POD_ID}-8000.proxy.runpod.net/v1", "apiKey": "{env:TENSORFOLD_API_KEY}" },
      "models": { "GLM-5.3-Flash": { "name": "GLM-5.3-Flash", "tool_call": true, "limit": { "context": 524288, "output": 32768 } } }
    }
  },
  "model": "runpod/GLM-5.3-Flash",
  "autoupdate": false,
  "share": "disabled",
  "permission": {
    "edit": "allow",
    "task": "deny",
    "webfetch": "deny",
    "external_directory": "deny",
    "bash": { "*": "deny", "python -m pytest*": "allow", "python3 -m pytest*": "allow", "pytest*": "allow", "ls*": "allow", "cat*": "allow" }
  }
}
EOF
    before=$(pod "wc -l < $LOG")
    t0=$(date +%s.%N)
    XDG_CONFIG_HOME="$w/xdg-config" XDG_DATA_HOME="$w/xdg-data" OPENCODE_DISABLE_CLAUDE_CODE=1 \
        OPENCODE_DISABLE_EXTERNAL_SKILLS=1 OPENCODE_DISABLE_AUTOUPDATE=1 \
        timeout 1200 opencode run --pure --auto --print-logs --log-level INFO --format json -m runpod/GLM-5.3-Flash --dir "$w/repo" "$(cat "$FIX/task.md")" < /dev/null \
        > "$OUT/run$i.events.jsonl" 2> "$OUT/run$i.stderr.txt" || echo "run $i: opencode exited $?"
    t1=$(date +%s.%N)
    pod "tail -n +$((before + 1)) $LOG | grep '\[tensorfold\] done'" > "$OUT/run$i.done.txt" || true
    cp "$w/repo/inventory.py" "$OUT/run$i.inventory.py" 2>/dev/null || true
    git -C "$w/repo" diff --stat > "$OUT/run$i.diffstat.txt" || true
    sha_after="$(sha256sum "$w/repo/test_inventory.py" | cut -d' ' -f1)"
    visible=$(cd "$w/repo" && python3 -m pytest -q -p no:cacheprovider test_inventory.py 2>&1 | tail -1)
    cp "$FIX/hidden/test_hidden.py" "$w/repo/"
    hidden=$(cd "$w/repo" && python3 -m pytest -q -p no:cacheprovider test_hidden.py 2>&1 | tail -1)
    python3 - "$OUT/run$i.done.txt" "$OUT/run$i.events.jsonl" "$t0" "$t1" "$visible" "$hidden" \
        "$([[ $sha_before == "$sha_after" ]] && echo yes || echo no)" "$OUT/run$i.json" <<'PY'
import json, re, sys
done, events, t0, t1, visible, hidden, untouched, out = sys.argv[1:]
rows = []
for line in open(done):
    f = dict(re.findall(r"(\w+)=(\S+)", line))
    rows.append(f)
num = lambda r, k: float(r.get(k, 0) or 0)
tools = sum(1 for l in open(events) if '"tool' in l and ('"tool_use"' in l or '"type":"tool"' in l))
res = {
    "wall_s": round(float(t1) - float(t0), 1), "requests": len(rows),
    "prompt_tokens": int(sum(num(r, "prompt") for r in rows)), "cached_tokens": int(sum(num(r, "cached") for r in rows)),
    "output_tokens": int(sum(num(r, "tokens") for r in rows)),
    "server_s": round(sum(num(r, "elapsed") for r in rows), 1),
    "prefill_s": round(sum(num(r, "ttft") for r in rows), 1), "decode_s": round(sum(num(r, "decode") for r in rows), 1),
    "decode_tok_s": round(sum(num(r, "tokens") for r in rows) / max(sum(num(r, "decode") for r in rows), 1e-9), 1),
    "tool_events": tools, "visible_tests": visible, "hidden_tests": hidden, "tests_untouched": untouched,
}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res))
PY
    rm -rf "$w"
done
