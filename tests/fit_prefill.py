#!/usr/bin/env python3
"""Regression check: a model whose routed experts live in host RAM (fit's expert cache fills the VRAM left) must still
prefill long prompts. Before the fix, Qwen3.8-Flash-Next IQ3_XXS on one 32 GB card ran out of GPU memory on its first
3K-token prompt: the cache took all but 74 MB, and the prefill scratch (attention scores, fp16 weight slots) grows on
first use. One "PASS|FAIL NAME DETAIL" line a check; exit 1 on any FAIL.

  tests/fit_prefill.py --model GGUF [--build-dir DIR] [--ctx 16384] [--port 18433] [--mtp auto] [--keep-log FILE]

Checks: the server comes up; a ~3.5K-token prompt (tests/longprompt.txt) gets a reply; a prompt that fills the context
to within 512 tokens gets a reply; the server is still alive after both. Run it through gpuq on one GPU.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def ask(port, prompt, n):
    body = {"model": "ruby", "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    return d.get("usage", {}), d["choices"][0]["message"]


def up(port, proc, secs=1500):
    for _ in range(secs // 3):
        if proc.poll() is not None:
            return False
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3).read()
            return True
        except Exception:
            time.sleep(3)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--build-dir", default=ROOT + "/build")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--port", type=int, default=18433)
    ap.add_argument("--mtp", default="0")
    ap.add_argument("--keep-log", default="")
    a = ap.parse_args()
    log = a.keep_log or f"/tmp/fit_prefill_{os.getpid()}.log"
    name = f"fit-prefill-{os.getpid()}"
    env = dict(os.environ, G9_ENV=(os.environ.get("G9_ENV", "") + f" --name {name} -p 127.0.0.1:{a.port}:{a.port}").strip())
    cmd = [ROOT + "/scripts/run.sh", a.build_dir + "/bin/g9-server", a.model, "--host", "0.0.0.0", "--port", str(a.port),
           "--slots", "1", "--ctx", str(a.ctx), "--alias", "ruby", "--mtp", a.mtp]
    fails = 0

    def res(ok, what, detail=""):
        nonlocal fails
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} {what} {detail}".rstrip(), flush=True)

    with open(log, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    try:
        if not up(a.port, proc):
            res(False, "load", "the server did not come up (log: " + log + ")")
            return 1
        res(True, "load")
        base = open(HERE + "/longprompt.txt", encoding="utf-8").read()
        try:
            u, m = ask(a.port, base, 16)
            pt = u.get("prompt_tokens", 0)
            res(pt > 2000 and u.get("completion_tokens", 0) > 0, "prefill-3k", f"prompt {pt} tok, {u.get('completion_tokens')} generated")
        except Exception as e:
            res(False, "prefill-3k", repr(e)); pt = 0
        if pt:
            reps = max(1, (a.ctx - 512) // pt)
            try:
                u, m = ask(a.port, "\n\n".join([base] * reps), 16)
                res(u.get("completion_tokens", 0) > 0, "prefill-full-ctx", f"prompt {u.get('prompt_tokens')} tok of {a.ctx}")
            except Exception as e:
                res(False, "prefill-full-ctx", repr(e))
        res(proc.poll() is None, "alive", "" if proc.poll() is None else f"exit {proc.returncode}")
    finally:
        subprocess.run(["docker", "stop", name], capture_output=True)
        try:
            proc.wait(60)
        except Exception:
            proc.kill()
        if fails:
            tail = open(log, errors="replace").read().splitlines()[-12:]
            print("\n".join("  | " + t for t in tail))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
