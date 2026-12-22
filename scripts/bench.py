#!/usr/bin/env python3
"""T6: prefill at 4K-256K and decode at 1-4 streams, laid out like Mia's README table.

Prefill: random words (no request shares a prefix, so the prompt cache cannot help), 1 output
token; TTFT and tok/s from the server's own `done` line when POD_SSH is set (else the client's).
Decode: N streams at once, prose prompt, temperature 0.7, thinking on, DECODE_TOKENS each
(ignore_eos); total tok/s = all streams' tokens over the wall time from the first token to the last.

  BASE_URL=... TENSORFOLD_API_KEY=... POD_SSH="root@<ip> -p <port>" \
    scripts/bench.py --label mtp-ctx512k [--prefill 4096 8192 ...] [--streams 1 2 3 4]
  A bare --prefill or --streams (no values) skips that part.
Writes results/<label>/bench.json. Standard library only.

--standard (needs POD_SSH: the figures are the engine's own, not the proxy's) adds the comparable set:
  hardware  ECC, clocks (also sampled under load), power limit, P-state, topology, CPU, engine settings.
  step      one fixed prompt, temperature 0, STEP_TOKENS (512) with ignore_eos, 3 times: ms a round and
            tokens a round. With DRAFTER=none a round is one token, so this is the plain step.
  standard  prompts/standard.jsonl (56 prompts: Spec-Bench's 6 groups, 8 each, plus 8 HumanEval),
            one stream, temperature 0, thinking off, up to STANDARD_TOKENS (512), natural end.
            Per group and overall: ms a round (engine + hardware) and tokens a round (drafter + text);
            tok/s = tokens a round / ms a round.
  prefill   as without --standard, plus a straight-line fit of TTFT on prompt tokens up to 40K:
            fixed ms a request and tok/s a further token.
  scripts/bench.py --label std-dflash2 --standard [--prefill ...] [--streams 1 2 3 4]
--standard-streams 2 3 4: the same 56 prompts through 2, 3 and 4 workers at once (total and per-request tok/s).
"""
import argparse
import json
import os
import random
import re
import shlex
import subprocess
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


def prefill_fit(rows, upto=40000):
    """TTFT = fixed + tokens / rate, least squares over the sizes up to `upto` prompt tokens."""
    pts = [(r["prompt_tokens"], r["ttft_s"]) for r in rows if r["prompt_tokens"] and r["prompt_tokens"] <= upto]
    if len(pts) < 2:
        return None
    n = len(pts)
    mx, my = sum(x for x, _ in pts) / n, sum(y for _, y in pts) / n
    slope = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    return {"fixed_ms": round(1000 * (my - slope * mx)), "marginal_tok_s": round(1 / slope), "points": n}


def ssh(cmd):
    target = os.environ.get("POD_SSH") or sys.exit("--standard needs POD_SSH")
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", *shlex.split(target), cmd],
                          capture_output=True, text=True, timeout=120).stdout.strip()


LOAD_QUERY = "nvidia-smi --query-gpu=index,pstate,clocks.mem,clocks.sm,power.draw --format=csv,noheader"


def hardware():
    q = ("index,name,pci.bus_id,driver_version,ecc.mode.current,pstate,clocks.max.memory,clocks.max.sm,"
         "power.limit,power.max_limit,pcie.link.gen.current,pcie.link.width.current,memory.total")
    return {
        "gpus": ssh(f"nvidia-smi --query-gpu={q} --format=csv").splitlines(),
        "topology": ssh("nvidia-smi topo -m").splitlines(),
        "cpu": ssh("lscpu | grep -E 'Model name|^Socket|NUMA node[0-9]* CPU'").splitlines(),
        "engine": ssh("grep -h -E 'image |settings:|attempt [0-9]+:' "
                      "$(ls -t /workspace/logs/entrypoint-*.log | head -1) | tail -4").splitlines(),
    }


def per_round(rs):
    """Sums over requests: ms a round, tokens a round, tok/s (the engine's decode seconds)."""
    rs = [r for r in rs if r["server_decode_s"] and r["server_tokens"]]
    if not rs:
        return None
    # the engine's decode seconds run from the first token, so the first token is not in them
    tok = sum(r["server_tokens"] - 1 for r in rs)
    rounds = sum(r["server_rounds"] or r["server_tokens"] - 1 for r in rs)  # no drafter: a round is a token
    sec = sum(r["server_decode_s"] for r in rs)
    acc = [(r["draft_accepted"], r["draft_n"]) for r in rs if r["draft_n"]]
    return {"requests": len(rs), "tokens": tok, "rounds": rounds, "ms_per_round": round(1000 * sec / rounds, 2),
            "tokens_per_round": round(tok / rounds, 3), "tok_s": round(tok / sec, 1),
            "draft_acceptance": round(sum(a for a, _ in acc) / sum(n for _, n in acc), 3) if acc else None}


def step(base, key, tokens):
    prompt = "Explain, step by step, how a four-stroke petrol engine works."
    sample = {}
    t = threading.Timer(4.0, lambda: sample.setdefault("under_load", ssh(LOAD_QUERY).splitlines()))
    t.start()
    rs = [chat(base, key, prompt, max_tokens=tokens, extra={"temperature": 0, "ignore_eos": True}) for _ in range(3)]
    t.cancel()
    row = per_round(rs) or {}
    row["gpus_under_load"] = sample.get("under_load")
    print(f"  step: {row.get('ms_per_round')} ms a round, {row.get('tokens_per_round')} tokens a round, "
          f"{row.get('tok_s')} tok/s; under load {row.get('gpus_under_load')}", flush=True)
    return row


def standard(base, key, tokens):
    prompts = [json.loads(line) for line in (ROOT / "prompts" / "standard.jsonl").read_text().splitlines()]
    done = []
    for i, p in enumerate(prompts, 1):
        r = chat(base, key, p["prompt"], max_tokens=tokens, extra={"temperature": 0})
        r.update(prompt_id=p["id"], group=p["group"])
        done.append({k: v for k, v in r.items() if k not in ("reasoning", "tool_calls")})
        print(f"  {i:>2}/{len(prompts)} {p['id']:<16} {p['group']:<15} {r['server_tokens']} tok, "
              f"{r['server_rounds']} rounds, {r['server_decode_tok_s']} tok/s", flush=True)
    groups = {g: per_round([r for r in done if r["group"] == g]) for g in dict.fromkeys(p["group"] for p in prompts)}
    groups["all"] = per_round(done)
    for g, v in groups.items():
        if v:
            print(f"  {g:<15} {v['ms_per_round']:>6} ms/round  {v['tokens_per_round']:>5} tok/round  "
                  f"{v['tok_s']:>6} tok/s", flush=True)
    return {"groups": groups, "requests": done}


def standard_streams(base, key, streams, tokens):
    """The 56 standard prompts through N workers at once (each takes the next prompt when it finishes):
    total tok/s = all output tokens over the wall time; per stream = the engine's mean decode tok/s."""
    prompts = [json.loads(line) for line in (ROOT / "prompts" / "standard.jsonl").read_text().splitlines()]
    todo, done, lock = list(prompts), [], threading.Lock()

    def worker():
        while True:
            with lock:
                if not todo:
                    return
                p = todo.pop(0)
            r = chat(base, key, p["prompt"], max_tokens=tokens, extra={"temperature": 0})
            with lock:
                done.append(r)

    t0 = time.time()
    th = [threading.Thread(target=worker) for _ in range(streams)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    wall = time.time() - t0
    toks = sum(r["output_tokens"] for r in done)
    per = [r["server_decode_tok_s"] or r["client_decode_tok_s"] for r in done]
    row = {"streams": streams, "requests": len(done), "output_tokens": toks, "wall_s": round(wall, 1),
           "total_tok_s": round(toks / wall, 1), "per_request_tok_s": round(sum(per) / len(per), 1)}
    print(f"  standard x{streams}: {toks} tokens in {row['wall_s']} s, total {row['total_tok_s']} tok/s, "
          f"per request {row['per_request_tok_s']} tok/s", flush=True)
    return row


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
    ap.add_argument("--standard", action="store_true", help="hardware, step and standard-prompt sets (see above)")
    ap.add_argument("--standard-streams", type=int, nargs="*", default=[],
                    help="the 56 standard prompts through N workers at once, for each N given (e.g. 2 3 4)")
    a = ap.parse_args()
    key = os.environ.get("TENSORFOLD_API_KEY") or sys.exit("set TENSORFOLD_API_KEY")
    base = re.sub(r"/(v1)?/?$", "", os.environ.get("BASE_URL", "http://localhost:8000"))
    out = ROOT / "results" / a.label
    out.mkdir(parents=True, exist_ok=True)
    path = out / "bench.json"
    res = json.loads(path.read_text()) if path.exists() else {"label": a.label}
    chat(base, key, "Say hi.", max_tokens=8)  # warm-up
    if a.standard:
        print("== hardware", flush=True)
        res["hardware"] = hw = hardware()
        print("\n".join(hw["gpus"] + hw["engine"]), flush=True)
        print("== step", flush=True)
        res["step"] = step(base, key, int(os.environ.get("STEP_TOKENS", 512)))
        path.write_text(json.dumps(res, indent=1))
        print("== standard prompts", flush=True)
        res["standard"] = standard(base, key, int(os.environ.get("STANDARD_TOKENS", 512)))
        path.write_text(json.dumps(res, indent=1))
    if a.prefill:
        print("== prefill", flush=True)
        res["prefill"] = prefill(base, key, a.prefill)
        res["prefill_fit"] = prefill_fit(res["prefill"])
        print(f"  fit up to 40K prompt tokens: {res['prefill_fit']}", flush=True)
        path.write_text(json.dumps(res, indent=1))
    if a.standard_streams:
        print("== standard prompts, several streams", flush=True)
        res["standard_streams"] = [standard_streams(base, key, n, int(os.environ.get("STANDARD_TOKENS", 512)))
                                   for n in a.standard_streams]
        path.write_text(json.dumps(res, indent=1))
    if a.streams:
        print("== decode", flush=True)
        res["decode"] = [decode(base, key, n, a.decode_tokens) for n in a.streams]
    res["date"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    res["mia"] = {"prefill_tok_s": {"4K": 5943.1, "64K": 5961.5, "256K": 5503.1},
                  "decode_total_tok_s": {"1": 245.5, "2": 336.6, "3": 385.5, "4": 436.6},
                  "prefill_fit_upto_40k": {"fixed_ms": 102, "marginal_tok_s": 6086},
                  "plain_step_ms": 7.05, "prose_tok_s": 185, "code_tok_s": 302,
                  "note": "Mia: 400 W cap, DFlash2 drafter (their default); step, prose and code tok/s from their "
                          "docs/handoff.md (91 patches, older engine)"}
    path.write_text(json.dumps(res, indent=1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
