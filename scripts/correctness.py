#!/usr/bin/env python3
"""Answer correctness: does the served model still get answers right (an engine or setting change that broke the
numbers would show here as a drop)?

  BASE_URL=... TENSORFOLD_API_KEY=... scripts/correctness.py --label <label> [--sets humaneval gsm8k] [--workers 4]

- humaneval: all 164 HumanEval problems (prompts/humaneval.jsonl.gz, MIT, (c) OpenAI), greedy, thinking off. Each
  reply's code is run against the problem's own tests in a Docker container with no network (python:3.12-slim,
  10 s a problem, 2 GB, read-only). pass@1.
- gsm8k: the first 200 GSM8K test questions (prompts/gsm8k_test200.jsonl, MIT, (c) OpenAI), greedy, thinking off,
  "The answer is N" asked for; the last number in the reply against the reference. Accuracy.

Writes results/<label>/correctness.json (scores) and correctness-<set>.jsonl (each reply and its verdict).
Requests go 4 at a time (the server's PARALLEL=4). Standard library and the docker CLI only.
"""
import argparse
import concurrent.futures as cf
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
UA = "tf-eval/1.0"  # RunPod's proxy refuses urllib's own agent


def ask(base, key, prompt, max_tokens):
    body = {"model": "GLM-5.3-Flash", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key,
                                          "User-Agent": UA})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.load(r)["choices"][0]["message"].get("content") or ""
        except Exception as e:  # a proxy hiccup: retry, then record the failure as a wrong answer
            err = e
            time.sleep(2 + 3 * attempt)
    return "<request failed: %s>" % err


def code_of(reply):
    """The reply's Python: the first fenced block if there is one, else the whole reply."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", reply, re.S)
    return m.group(1) if m else reply


def program(p, reply):
    code = code_of(reply)
    if re.search(r"^\s*def\s+%s\s*\(" % re.escape(p["entry_point"]), code, re.M):
        body = p["prompt"].split("def " + p["entry_point"])[0] + "\n" + code  # the prompt's imports, then its def
    else:
        body = p["prompt"] + code  # a reply with the function body only
    return body + "\n\n" + p["test"] + "\n\ncheck(%s)\n" % p["entry_point"]


RUNNER = r"""
import json, os, subprocess, sys
out = {}
for f in sorted(os.listdir("/w")):
    if not f.endswith(".py"):
        continue
    try:
        r = subprocess.run([sys.executable, "-I", "/w/" + f], capture_output=True, timeout=10, cwd="/tmp")
        out[f[:-3]] = "pass" if r.returncode == 0 else "fail: " + r.stderr.decode(errors="replace").strip().splitlines()[-1][:200] if r.stderr else "fail"
    except subprocess.TimeoutExpired:
        out[f[:-3]] = "fail: timeout"
print(json.dumps(out))
"""


def run_humaneval(base, key, workers, outdir):
    probs = [json.loads(l) for l in gzip.open(os.path.join(ROOT, "prompts", "humaneval.jsonl.gz"), "rt")]
    q = lambda p: "Complete the following Python function. Reply with the code only.\n\n" + p["prompt"]
    with cf.ThreadPoolExecutor(workers) as ex:
        replies = list(ex.map(lambda p: ask(base, key, q(p), 1024), probs))
    tmp = os.environ.get("CORRECTNESS_TMP", os.path.expanduser("~/.cache/tf-correctness"))  # a path Docker shares
    os.makedirs(tmp, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp) as d:
        os.chmod(d, 0o755)
        for i, (p, r) in enumerate(zip(probs, replies)):
            path = os.path.join(d, "p%03d.py" % i)
            with open(path, "w") as f:
                f.write(program(p, r))
            os.chmod(path, 0o644)
        with open(os.path.join(d, "runner.txt"), "w") as f:
            f.write(RUNNER)
        res = subprocess.run(["docker", "run", "--rm", "--network", "none", "--memory", "2g", "--cpus", "4",
                              "--read-only", "--tmpfs", "/tmp", "-v", d + ":/w:ro", "python:3.12-slim",
                              "python", "/w/runner.txt"], capture_output=True, text=True, timeout=3600)
        if res.returncode != 0:
            sys.exit("docker runner failed: " + res.stderr[-500:])
        verdicts = json.loads(res.stdout.strip().splitlines()[-1])
    rows = [{"task_id": p["task_id"], "reply": r, "verdict": verdicts.get("p%03d" % i, "fail: not run")}
            for i, (p, r) in enumerate(zip(probs, replies))]
    with open(os.path.join(outdir, "correctness-humaneval.jsonl"), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    passed = sum(r["verdict"] == "pass" for r in rows)
    return {"problems": len(rows), "passed": passed, "pass_at_1": round(passed / len(rows) * 100, 1)}


def last_number(text):
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text.replace("$", ""))
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def same(a, b):
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def run_gsm8k(base, key, workers, outdir):
    qs = [json.loads(l) for l in open(os.path.join(ROOT, "prompts", "gsm8k_test200.jsonl"))]
    q = lambda x: x["question"] + "\n\nSolve it step by step, then end with a line \"The answer is N\" (N a number only)."
    with cf.ThreadPoolExecutor(workers) as ex:
        replies = list(ex.map(lambda x: ask(base, key, q(x), 1024), qs))
    rows = []
    for x, r in zip(qs, replies):
        m = re.search(r"answer is\s*:?\s*\$?\s*(-?[\d,]*\.?\d+)", r, re.I)
        got = m.group(1).replace(",", "") if m else last_number(r)
        rows.append({"id": x["id"], "reference": x["answer"], "got": got, "ok": same(got, x["answer"]), "reply": r})
    with open(os.path.join(outdir, "correctness-gsm8k.jsonl"), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    ok = sum(r["ok"] for r in rows)
    return {"questions": len(rows), "correct": ok, "accuracy": round(ok / len(rows) * 100, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--sets", nargs="+", default=["humaneval", "gsm8k"], choices=["humaneval", "gsm8k"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    key = os.environ.get("TENSORFOLD_API_KEY") or sys.exit("set TENSORFOLD_API_KEY")
    base = re.sub(r"/(v1)?/?$", "", os.environ.get("BASE_URL", "http://localhost:8000"))
    outdir = os.path.join(ROOT, "results", a.label)
    os.makedirs(outdir, exist_ok=True)
    res = {"label": a.label, "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for s in a.sets:
        t0 = time.time()
        res[s] = (run_humaneval if s == "humaneval" else run_gsm8k)(base, key, a.workers, outdir)
        res[s]["seconds"] = round(time.time() - t0)
        print(" ", s, res[s], flush=True)
    with open(os.path.join(outdir, "correctness.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
