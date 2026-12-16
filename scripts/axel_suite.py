#!/usr/bin/env python3
"""T3-T5, T7-T8 against a TensorFold GLM-5.3-Flash endpoint.

Copied from runpod-deepseek-v41-flash/scripts/axel_suite.py (llama-server) and adapted:
TensorFold streams no llama.cpp `timings`, so speeds are measured on the client
(TTFT, then output tokens over the decode seconds, token counts from `usage`). With
POD_SSH set, each request's own server line (`[tensorfold] done <id> ... ttft= decode=
tok/s= accepted=`) is read from the pod's rank-0 log too: those figures exclude the proxy.

  pelican  Axel's pelican prompt (prompts/pelican.txt), thinking off, no output cap.
  short    18 short prompts (prompts/short.json), 256 output tokens each (ignore_eos), pooled decode.
  needle   Engineering log with three values near the start, middle and end, thinking on.
  tools    One OpenAI `tools` request: the reply must be a well-formed get_weather call.

  BASE_URL=https://<pod>-8000.proxy.runpod.net TENSORFOLD_API_KEY=... \
  POD_SSH="root@<ip> -p <port>" scripts/axel_suite.py --label mtp-ctx512k [pelican short needle tools]
Results go to results/<label>/summary.json (plus SVGs and answers). Standard library only.
"""
import argparse
import json
import os
import random
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UA = "tf-eval/1.0"  # RunPod's Cloudflare proxy rejects the default Python-urllib agent
MODEL = os.environ.get("MODEL", "GLM-5.3-Flash")


def post(base, key, path, body):
    return urllib.request.Request(
        f"{base}{path}", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": UA})


def server_line(req_id):
    """The engine's `done` line for one request, parsed; {} without POD_SSH or when not found."""
    target = os.environ.get("POD_SSH")
    if not target or not req_id:
        return {}
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", *shlex.split(target),
           f"grep -h 'done {req_id} ' /workspace/logs/current/rank0.log | tail -1"]
    for _ in range(3):
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
        if out:
            return dict(kv.split("=", 1) for kv in out.split() if "=" in kv)
        time.sleep(1)
    return {}


def chat(base, key, messages, max_tokens=None, thinking=False, effort=None, extra=None):
    """Streamed chat; content, reasoning, usage, client timings and the server's own line."""
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    kwargs = {"enable_thinking": thinking}
    body = {"model": MODEL, "messages": messages, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": kwargs}
    if effort:
        body["reasoning_effort"] = effort
    if max_tokens:
        body["max_tokens"] = max_tokens
    body.update(extra or {})
    content, reasoning, tool_calls, usage, finish, req_id = [], [], {}, {}, None, None
    t0 = time.time()
    t_first = None
    with urllib.request.urlopen(post(base, key, "/v1/chat/completions", body), timeout=7200) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            req_id = ev.get("id", req_id)
            usage = ev.get("usage") or usage
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if (piece or d.get("tool_calls")) and t_first is None:
                    t_first = time.time()
                content.append(d.get("content") or "")
                reasoning.append(d.get("reasoning_content") or "")
                for tc in d.get("tool_calls") or []:
                    slot = tool_calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
                finish = ch.get("finish_reason") or finish
    t_end = time.time()
    n = usage.get("completion_tokens", 0)
    srv = server_line(req_id)
    acc = srv.get("accepted", "")
    a, _, d = acc.partition("/")
    return {
        "id": req_id, "content": "".join(content), "reasoning": "".join(reasoning),
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls)], "finish": finish,
        "prompt_tokens": usage.get("prompt_tokens"), "output_tokens": n,
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "ttft_s": round((t_first or t_end) - t0, 2), "end_to_end_s": round(t_end - t0, 2),
        "client_decode_tok_s": round((n - 1) / (t_end - t_first), 2) if t_first and n > 1 and t_end > t_first else 0,
        "end_to_end_tok_s": round(n / (t_end - t0), 2) if n else 0,
        "server_ttft_s": float(srv["ttft"]) if "ttft" in srv else None,
        "server_decode_s": float(srv["decode"]) if "decode" in srv else None,
        "server_decode_tok_s": float(srv["tok/s"]) if "tok/s" in srv else None,
        "server_prompt_tok_s": round(usage.get("prompt_tokens", 0) / float(srv["ttft"]), 1)
        if srv.get("ttft") and float(srv["ttft"]) > 0 else None,
        "draft_accepted": int(a) if a.isdigit() else None, "draft_n": int(d) if d.isdigit() else None,
        "server_tokens": int(srv["tokens"]) if srv.get("tokens", "").isdigit() else None,
        "server_rounds": int(srv["rounds"]) if srv.get("rounds", "").isdigit() else None,
    }


def pelican_once(base, key, out, effort=None, suffix=""):
    prompt = (ROOT / "prompts" / "pelican.txt").read_text()
    r = chat(base, key, prompt, thinking=effort is not None, effort=effort)
    text = r["content"]
    m = re.search(r"<svg.*</svg>", text, re.S)
    (out / f"pelican{suffix}.svg").write_text(m.group(0) if m else text)
    (out / f"pelican{suffix}_raw.txt").write_text(text)
    if r["reasoning"]:
        (out / f"pelican{suffix}_reasoning.txt").write_text(r["reasoning"])
    res = {k: v for k, v in r.items() if k not in ("content", "reasoning", "tool_calls")}
    res["svg_complete"] = bool(m)
    res["draft_acceptance"] = round(r["draft_accepted"] / r["draft_n"], 3) if r["draft_n"] else None
    return res


def pelican(base, key, out, effort=None, repeat=1):
    if repeat == 1:
        res = pelican_once(base, key, out, effort)
    else:
        runs = []
        for i in range(1, repeat + 1):
            print(f"   run {i}/{repeat}", flush=True)
            runs.append(pelican_once(base, key, out, effort, f"-{i}"))
            print(f"     {runs[-1]['output_tokens']} tok, server {runs[-1]['server_decode_tok_s']} tok/s, "
                  f"client {runs[-1]['client_decode_tok_s']} tok/s, {runs[-1]['end_to_end_s']} s", flush=True)
        keys = ("output_tokens", "ttft_s", "end_to_end_s", "client_decode_tok_s", "end_to_end_tok_s",
                "server_decode_tok_s", "draft_acceptance")
        res = {k: round(sum(r[k] for r in runs if r[k] is not None) / len(runs), 3) for k in keys}
        res["svg_complete"] = f"{sum(r['svg_complete'] for r in runs)}/{len(runs)}"
        res["runs"] = runs
    res["thinking_effort"] = effort
    res["axel"] = {"output_tokens": 6862, "ttft_s": 4.50, "decode_tok_s": 78.76, "end_to_end_tok_s": 74.91}
    return res


def short(base, key, out):
    prompts = json.loads((ROOT / "prompts" / "short.json").read_text())
    rows, tok, dec_s, dn, da = [], 0, 0.0, 0, 0
    for i, p in enumerate(prompts, 1):
        r = chat(base, key, p, max_tokens=256, extra={"ignore_eos": True})
        n = r["output_tokens"]
        tok += n
        dec_s += r["server_decode_s"] if r["server_decode_s"] else (n - 1) / max(r["client_decode_tok_s"], 1e-9)
        dn += r["draft_n"] or 0
        da += r["draft_accepted"] or 0
        print(f"  short {i:>2}/{len(prompts)}: {n} tok, server {r['server_decode_tok_s']} tok/s, "
              f"client {r['client_decode_tok_s']} tok/s", flush=True)
        rows.append({"prompt": p, "output_tokens": n, "finish": r["finish"],
                     "server_decode_tok_s": r["server_decode_tok_s"], "client_decode_tok_s": r["client_decode_tok_s"],
                     "ttft_s": r["ttft_s"], "draft": f"{r['draft_accepted']}/{r['draft_n']}"})
    (out / "short.json").write_text(json.dumps(rows, indent=1))
    return {"requests": len(prompts), "max_tokens": 256, "output_tokens": tok,
            "pooled_decode_tok_s": round(tok / dec_s, 2) if dec_s else 0,
            "draft_acceptance": round(da / dn, 3) if dn else None,
            "axel": {"pooled_decode_tok_s": 42.81}}


def needle(base, key, out, target_tokens, seed=7):
    rng = random.Random(seed)
    secrets = {"calibration_checksum": f"CAL-{rng.randrange(16**8):08X}",
               "thermal_interlock_token": f"TIL-{rng.randrange(10**6):06d}-{rng.choice('QRSTUVWXYZ')}",
               "verification_signoff_key": f"VSK-{rng.randrange(16**10):010x}"}
    systems = ["pump-3", "valve-12", "chiller-A", "fan-bank-2", "psu-7", "sensor-44", "rack-9"]
    events = ["temperature nominal", "pressure within limits", "vibration sample recorded",
              "heartbeat ok", "firmware poll complete", "flow rate stable", "voltage drift 0.2%"]

    def line(i):
        return (f"2026-11-{1 + i // 40000:02d}T{(i // 3600) % 24:02d}:{(i // 60) % 60:02d}:{i % 60:02d}Z "
                f"[{rng.choice(systems)}] seq={i} {rng.choice(events)} value={rng.uniform(0, 100):.3f}")

    sample = "\n".join(line(i) for i in range(200))
    with urllib.request.urlopen(post(base, key, "/tokenize", {"prompt": sample}), timeout=120) as r:
        per_line = json.loads(r.read())["count"] / 200
    n = int((target_tokens - 300) / per_line)
    lines = [line(i) for i in range(n)]
    lines.insert(int(n * 0.03), f"NOTE primary calibration checksum recorded: {secrets['calibration_checksum']}")
    lines.insert(int(n * 0.50), f"NOTE thermal interlock token issued: {secrets['thermal_interlock_token']}")
    lines.insert(int(n * 0.97), f"NOTE verification sign-off key: {secrets['verification_signoff_key']}")
    prompt = ("Below is an engineering log.\n\n" + "\n".join(lines) +
              "\n\nFrom the log above, return only a JSON object with the keys "
              "\"calibration_checksum\", \"thermal_interlock_token\" and \"verification_signoff_key\", "
              "each set to the exact value recorded in the log.")
    r = chat(base, key, prompt, thinking=True, effort="low", max_tokens=4096)
    (out / f"needle{target_tokens // 1000}k_answer.txt").write_text(r["content"])
    got = {}
    m = re.search(r"\{.*\}", r["content"], re.S)
    if m:
        try:
            got = json.loads(m.group(0))
        except ValueError:
            pass
    correct = sum(got.get(k) == v for k, v in secrets.items())
    return {"target_tokens": target_tokens, "prompt_tokens": r["prompt_tokens"], "ttft_s": r["ttft_s"],
            "server_ttft_s": r["server_ttft_s"], "server_prompt_tok_s": r["server_prompt_tok_s"],
            "output_tokens": r["output_tokens"], "server_decode_tok_s": r["server_decode_tok_s"],
            "end_to_end_s": r["end_to_end_s"], "correct": f"{correct}/3", "expected": secrets, "got": got,
            "axel": {"prompt_tokens": 127993, "ttft_s": 196.90, "correct": "3/3"}}


def tools(base, key, out):
    spec = [{"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city"]}}}]
    r = chat(base, key, "What's the weather in Vienna right now, in celsius?", max_tokens=512,
             extra={"tools": spec, "tool_choice": "auto"})
    calls = r["tool_calls"]
    ok, args = False, None
    if calls:
        try:
            args = json.loads(calls[0]["arguments"])
            ok = calls[0]["name"] == "get_weather" and "vienna" in str(args.get("city", "")).lower()
        except ValueError:
            pass
    (out / "tools.json").write_text(json.dumps({"tool_calls": calls, "content": r["content"]}, indent=1))
    return {"ok": ok, "finish": r["finish"], "name": calls[0]["name"] if calls else None, "arguments": args,
            "content": r["content"][:200], "ttft_s": r["ttft_s"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--needle-tokens", type=int, nargs="+", default=[60000])
    ap.add_argument("--effort", default=None, help="pelican: thinking on with this effort (low|medium|high|xhigh)")
    ap.add_argument("--repeat", type=int, default=1, help="pelican: number of runs")
    ap.add_argument("tests", nargs="*", default=["pelican", "short", "needle", "tools"])
    a = ap.parse_args()
    key = os.environ.get("TENSORFOLD_API_KEY") or sys.exit("set TENSORFOLD_API_KEY")
    base = re.sub(r"/(v1)?/?$", "", os.environ.get("BASE_URL", "http://localhost:8000"))
    out = ROOT / "results" / a.label
    out.mkdir(parents=True, exist_ok=True)
    path = out / "summary.json"
    summary = json.loads(path.read_text()) if path.exists() else {"label": a.label}
    for t in a.tests:
        print(f"== {t}", flush=True)
        t0 = time.time()
        if t == "pelican":
            res = pelican(base, key, out, a.effort, a.repeat)
        elif t == "short":
            res = short(base, key, out)
        elif t == "needle":
            for nt in a.needle_tokens:
                print(f"  needle {nt}", flush=True)
                res = needle(base, key, out, nt)
                res["date"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                summary[f"needle{nt // 1000}k"] = res
                path.write_text(json.dumps(summary, indent=1))
                print(json.dumps(res, indent=1), flush=True)
            continue
        elif t == "tools":
            res = tools(base, key, out)
        else:
            sys.exit(f"unknown test {t}")
        res["date"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        res["wall_s"] = round(time.time() - t0, 1)
        summary[t] = res
        path.write_text(json.dumps(summary, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1), flush=True)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
