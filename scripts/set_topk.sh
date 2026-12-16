#!/usr/bin/env bash
# Speed experiment without a new image: set the routed experts a token (num_experts_per_tok) in the
# checkpoint's config.json on the pod's volume, or put the original back. The engine reads it at
# start (config.zig), so restart the pod afterwards (runpodctl pod restart <id>, ~3.5 min).
# The model was trained with 8: fewer change the answers. Never leave it set for serving.
#
# DOES NOT WORK with TensorFold 1.3.0 (tested 2026-12-16): with 6 the engine no longer recognises the
# checkpoint's layout, tries to load all 163.6 GiB onto one card and the pod restarts in a loop.
# Run `restore` (SSH is up for a few seconds each restart) to recover. Kept for a later engine.
#
#   POD_SSH="root@<ip> -p <port>" scripts/set_topk.sh 6        # 6 experts a token
#   POD_SSH="root@<ip> -p <port>" scripts/set_topk.sh restore  # the checkpoint's own config.json
#   POD_SSH="root@<ip> -p <port>" scripts/set_topk.sh show
#
# The first change keeps the original as config.json.orig beside it; restore moves it back. The
# entrypoint's download check reads only .revision, so the edit does not trigger a new download.
set -euo pipefail
arg="${1:?usage: set_topk.sh <1-16|restore|show>}"
[[ -n "${POD_SSH:-}" ]] || { echo "set POD_SSH" >&2; exit 1; }
[[ "${arg}" =~ ^([1-9]|1[0-6]|restore|show)$ ]] || { echo "give 1-16, restore or show" >&2; exit 1; }
# shellcheck disable=SC2086
ssh -o BatchMode=yes -o ConnectTimeout=15 ${POD_SSH} bash -s -- "${arg}" <<'REMOTE'
set -euo pipefail
d=/workspace/model; c="$d/config.json"; o="$d/config.json.orig"
show() { python3 -c 'import json,sys;c=json.load(open(sys.argv[1]));t=c.get("text_config") or c;print("num_experts_per_tok =", (t if "num_experts_per_tok" in t else c)["num_experts_per_tok"])' "$c"; }
case "$1" in
  show) ;;
  restore) if [[ -f "$o" ]]; then mv -f -- "$o" "$c"; echo "restored the original"; else echo "nothing to restore"; fi ;;
  *)  [[ -f "$o" ]] || cp --dereference -- "$c" "$o"     # keep the original once
      python3 - "$o" "$c.tmp" "$1" <<'PY'
import json, sys
src, dst, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
c = json.load(open(src))
t = c.get("text_config") if "num_experts_per_tok" in (c.get("text_config") or {}) else c
t["num_experts_per_tok"] = k
open(dst, "w").write(json.dumps(c, indent=2) + "\n")
PY
      mv -f -- "$c.tmp" "$c"   # replaces a symlink too, so the downloaded blob is never written through
      echo "set; restart the pod to apply" ;;
esac
show
REMOTE
