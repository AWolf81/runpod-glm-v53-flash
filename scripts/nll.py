#!/usr/bin/env python3
"""Quality check for settings that change the numbers (HEAD, DENSE, FP8 kernels, another image).

Scores fixed texts with the server's own probabilities and compares two runs:

  BASE_URL=... TENSORFOLD_API_KEY=... scripts/nll.py --label <label>   # writes results/<label>/nll.json
  scripts/nll.py --compare <reference-label> <label>                    # prints the difference

Each text in prompts/standard.jsonl goes to /v1/completions with prompt_logprobs=1 and max_tokens=1
(vLLM's form: per prompt token a dict whose first entry is the token itself). Per run: mean negative
log-likelihood a token (NLL) and perplexity. Compared: NLL difference, the mean absolute per-token
difference, and how often both runs agree on whether the text's token is the model's first choice
(top-1 agreement).
Rough guide: a NLL change under 0.5 % and top-1 agreement over 98 % is in the range of other 8-bit
settings; more needs a closer look. Standard library only.
"""
import argparse
import json
import math
import os
import re
import sys
import urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def score(base, key, text):
    body = {"model": "GLM-5.3-Flash", "prompt": text, "max_tokens": 1, "temperature": 0,
            "prompt_logprobs": 1}
    req = urllib.request.Request(base + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key,
                                          "User-Agent": "curl/8.5.0"})  # the RunPod proxy refuses urllib's own
    with urllib.request.urlopen(req, timeout=600) as r:
        reply = json.load(r)
    rows = reply["choices"][0].get("prompt_logprobs")
    if rows is None:
        sys.exit("the server returned no prompt_logprobs: " + json.dumps(reply)[:300])
    out = []
    for row in rows[1:]:  # the first token has no probability
        if not row:
            out.append(None)
            continue
        tid, e = next(iter(row.items()))  # the prompt token comes first
        out.append({"id": tid, "lp": e["logprob"], "rank": e.get("rank")})
    return out


def run(label):
    key = os.environ.get("TENSORFOLD_API_KEY") or sys.exit("set TENSORFOLD_API_KEY")
    base = re.sub(r"/(v1)?/?$", "", os.environ.get("BASE_URL", "http://localhost:8000"))
    texts = [json.loads(l) for l in open(os.path.join(ROOT, "prompts", "standard.jsonl"))]
    res, lps = {}, []
    for i, t in enumerate(texts, 1):
        toks = score(base, key, t["prompt"])
        res[t["id"]] = toks
        lps += [x["lp"] for x in toks if x]
        print(f"  {i:2d}/{len(texts)} {t['id']:16s} {len(toks)} tokens", flush=True)
    nll = -sum(lps) / len(lps)
    summary = {"tokens": len(lps), "nll": round(nll, 5), "ppl": round(math.exp(nll), 4)}
    d = os.path.join(ROOT, "results", label)
    os.makedirs(d, exist_ok=True)
    json.dump({"summary": summary, "texts": res}, open(os.path.join(d, "nll.json"), "w"))
    print(f"  {label}: {summary}")


def compare(a, b):
    A, B = (json.load(open(os.path.join(ROOT, "results", x, "nll.json"))) for x in (a, b))
    diffs, both_top, n = [], 0, 0
    for tid, ta in A["texts"].items():
        tb = B["texts"].get(tid)
        if not tb or len(tb) != len(ta):
            print(f"  skipped {tid}: token counts differ")
            continue
        for x, y in zip(ta, tb):
            if not x or not y or x["id"] != y["id"]:
                continue
            n += 1
            diffs.append(y["lp"] - x["lp"])
            both_top += (x.get("rank") == 1) == (y.get("rank") == 1)
    sa, sb = A["summary"], B["summary"]
    out = {"reference": a, "run": b, "tokens": n,
           "nll": [sa["nll"], sb["nll"]], "nll_change_pct": round((sb["nll"] / sa["nll"] - 1) * 100, 3),
           "mean_abs_token_diff": round(sum(abs(x) for x in diffs) / max(n, 1), 5),
           "top1_agreement_pct": round(both_top / max(n, 1) * 100, 2)}
    print(json.dumps(out))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label")
    ap.add_argument("--compare", nargs=2, metavar=("REFERENCE", "RUN"))
    a = ap.parse_args()
    if a.compare:
        compare(*a.compare)
    elif a.label:
        run(a.label)
    else:
        ap.error("give --label or --compare")
