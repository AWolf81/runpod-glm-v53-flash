#!/usr/bin/env python3
"""T6: prefill at 4K-256K and decode at 1-4 streams, laid out like Mia's README table.

Prefill: random words (no request shares a prefix, so the prompt cache cannot help), 1 output
token; TTFT and tok/s from the server's own `done` line when POD_SSH is set (else the client's).
Decode: N streams at once, prose prompt, temperature 0.7, thinking on, DECODE_TOKENS each
(ignore_eos); total tok/s = all streams' tokens over the wall time from the first token to the last.

  BASE_URL=... TENSORFOLD_API_KEY=... POD_SSH="root@<ip> -p <port>" \
    scripts/bench.py --label mtp-ctx512k [--prefill 4096 8192 ...] [--streams 1 2 3 4]
Writes results/<label>/bench.json. Standard library only.
"""
import argparse
import json
import os
import random
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from axel_suite import ROOT, chat  # noqa: E402

WORDS = ("river market engine garden copper signal winter planet library harbor method window silver forest "
         "theory bridge number system valley record camera island").split()


def words_prompt(tokens, seed):
    rng = random.Random(seed)
    # about 1.1 tokens a word with this vocabulary; the server's count is what is reported
    return " ".join(rng.choice(WORDS) for _ in range(int(tokens / 1.1))) + "\nSummarise the list above in one line."


def prefill(base, key, sizes):
    rows = []
    for n in sizes:
        r = chat(base, key, words_prompt(n, time.time_ns()), max_tokens=1)
        ttft = r["server_ttft_s"] or r["ttft_s"]
        rows.append({"target": n, "prompt_tokens": r["prompt_tokens"], "ttft_s": ttft,
                     "client_ttft_s": r["ttft_s"], "tok_s": round(r["prompt_tokens"] / ttft, 1)})
        print(f"  prefill {n:>7}: {r['prompt_tokens']} tok, TTFT {ttft:.2f} s, {rows[-1]['tok_s']} tok/s", flush=True)
    return rows


def decode(base, key, streams, tokens):
    prompt = "Write a long, detailed story about a lighthouse keeper on a remote island during a winter storm."
    results = [None] * streams

    def one(i):
        t0 = time.time()
        r = chat(base, key, prompt, max_tokens=tokens, thinking=True,
                 extra={"temperature": 0.7, "ignore_eos": True})
        r["t0"], r["t_first"] = t0, t0 + r["ttft_s"]
        r["t_end"] = t0 + r["end_to_end_s"]
        results[i] = r

    th = [threading.Thread(target=one, args=(i,)) for i in range(streams)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    total_tok = sum(r["output_tokens"] for r in results)
    span = max(r["t_end"] for r in results) - min(r["t_first"] for r in results)
    per = [r["server_decode_tok_s"] or r["client_decode_tok_s"] for r in results]
    acc = [r["draft_accepted"] / r["draft_n"] for r in results if r["draft_n"]]
    row = {"streams": streams, "output_tokens": total_tok, "total_tok_s": round(total_tok / span, 1),
           "per_stream_tok_s": round(sum(per) / len(per), 1),
           "ttft_ms": round(1000 * sum((r["server_ttft_s"] or r["ttft_s"]) for r in results) / streams),
           "draft_acceptance": round(sum(acc) / len(acc), 3) if acc else None}
    print(f"  decode {streams} stream(s): total {row['total_tok_s']} tok/s, per stream {row['per_stream_tok_s']}, "
          f"TTFT {row['ttft_ms']} ms, acceptance {row['draft_acceptance']}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--prefill", type=int, nargs="*", default=[4096, 8192, 16384, 32768, 65536, 131072, 262144])
    ap.add_argument("--streams", type=int, nargs="*", default=[1, 2, 3, 4])
    ap.add_argument("--decode-tokens", type=int, default=int(os.environ.get("DECODE_TOKENS", 1024)))
    a = ap.parse_args()
    key = os.environ.get("TENSORFOLD_API_KEY") or sys.exit("set TENSORFOLD_API_KEY")
    base = re.sub(r"/(v1)?/?$", "", os.environ.get("BASE_URL", "http://localhost:8000"))
    out = ROOT / "results" / a.label
    out.mkdir(parents=True, exist_ok=True)
    path = out / "bench.json"
    res = json.loads(path.read_text()) if path.exists() else {"label": a.label}
    chat(base, key, "Say hi.", max_tokens=8)  # warm-up
    if a.prefill:
        print("== prefill", flush=True)
        res["prefill"] = prefill(base, key, a.prefill)
        path.write_text(json.dumps(res, indent=1))
    if a.streams:
        print("== decode", flush=True)
        res["decode"] = [decode(base, key, n, a.decode_tokens) for n in a.streams]
    res["date"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    res["mia"] = {"prefill_tok_s": {"4K": 5943.1, "64K": 5961.5, "256K": 5503.1},
                  "decode_total_tok_s": {"1": 245.5, "2": 336.6, "3": 385.5, "4": 436.6},
                  "note": "Mia: 400 W cap, DFlash2 drafter (her default)"}
    path.write_text(json.dumps(res, indent=1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
