#!/usr/bin/env python3
"""tool_prefix.py --tree DIR --model 4b|9b [--dry-run]: the turn after a tool call on Qwen3.5 (G9_TOOL_CHECKPOINT) reads only what is new.

Two servers, off (G9_TOOL_CHECKPOINT=0) and on, get the same chats: prompts of several lengths, so the saved point falls in different
places of a chunk, a tool call, its result and a question. Wanted:
  first turn    every token and every top-20 log probability the same bits off and on (the state is saved while the prompt is read as usual)
  second turn   off reads it all again; on reuses at least 95 % of the first prompt; the same first token, and the difference
                between the two replies reported (a reused state was read in other chunks, as in every cached chat)
One card, through gpuq. Exit 0 PASS, 1 FAIL, 3 INCOMPLETE."""
import argparse, json, math, sys
from pathlib import Path
import card

DIR = {"4b": Path("/mnt/models/dust9b/qwen35-4b"), "9b": Path("/mnt/models/dust9b/qwen35-9b")}
TOOLS = [{"type": "function", "function": {"name": "Bash", "description": "Run a shell command", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
LINES = (12, 60, 220, 333, 700, 1500)      # lines of system prompt: about 300 to 9,000 tokens


def chat(n):
    return [{"role": "system", "content": "tool replay %d\n" % n + "".join("Rule %d: keep answers short and exact.\n" % i for i in range(n))},
            {"role": "user", "content": "List the files in /srv/data%d, then tell me which is the largest." % n}]


def after(messages, n):
    return messages + [{"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {
        "name": "Bash", "arguments": json.dumps({"command": "ls -l /srv/data%d" % n})}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "-rw-r--r-- 1 a a 120 notes.txt\n-rw-r--r-- 1 a a 98304 harbour.png\n-rw-r--r-- 1 a a 4096 list.csv"},
        {"role": "user", "content": "Which one is the largest, and why? Answer in three sentences."}]


def probs(r):
    return r["choices"][0]["logprobs"]["content"]


def kld(a, b):
    """mean over the tokens both wrote alike: sum p (log p - log q) on the first one's top 20"""
    ks = []
    for u, v in zip(a, b):
        p, q = ({t["token"]: t["logprob"] for t in x["top_logprobs"]} for x in (u, v))
        ks.append(sum(math.exp(l) * (l - q[t]) for t, l in p.items() if t in q))
        if u["token"] != v["token"]:
            break
    return sum(ks) / len(ks), len(ks)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(DIR), required=True)
    ap.add_argument("--file", type=Path)
    card.add_args(ap)
    a = ap.parse_args()
    build = card.Build(a, ["g9-server"])
    if not build.holds("g9-server", "G9_TOOL_CHECKPOINT"):
        sys.exit("this build does not hold G9_TOOL_CHECKPOINT")
    model = a.file or next(iter(sorted(p for p in DIR[a.model].glob("*.gguf") if "mtp" not in p.name and "mmproj" not in p.name)), None)
    if not a.fake and (not model or not model.is_file()):
        sys.exit("no model file in %s" % DIR[a.model])
    print("Qwen3.5 %s: %s\n%s" % (a.model, model, build.identity()))
    if a.dry_run:
        return 0
    card.one_card(a)
    out = card.new_out("tool-prefix-" + a.model)
    bad, notes, runs = [], [], {}
    try:
        for name, on in (("off", 0), ("on", 1)):
            with card.Server(build, out, name, model, ["--ctx", 32768, "--slots", "1", "--mtp", "auto", "--alias", "card"],
                             {"G9_VRAM_LIMIT_GB": 16, "G9_TOOL_CHECKPOINT": on}, observe=False) as s:
                rows = []
                for n in LINES:
                    m = chat(n)
                    more = dict(tools=TOOLS, logprobs=True, top_logprobs=20)
                    rows.append([s.chat(m, 48, **more), s.chat(after(m, n), 96, **more)])
                runs[name] = rows
                if x := card.BAD_LOG.search(s.text()):
                    bad.append("%s: the server log says %r" % (name, x[0]))
        for i, n in enumerate(LINES):
            (f0, g0), (f1, g1) = runs["off"][i], runs["on"][i]
            total = f1["timings"]["cache_n"] + f1["timings"]["prompt_n"]
            if card.said(f0) != card.said(f1) or probs(f0) != probs(f1):
                bad.append("%d tokens: the first reply changed (KLD %.2e)" % (total, kld(probs(f0), probs(f1))[0]))
            kept = g1["timings"]["cache_n"]
            if not .95 * total <= kept <= total:
                bad.append("%d tokens: only %d reused after the tool call" % (total, kept))
            if probs(g0)[0]["token"] != probs(g1)[0]["token"]:
                bad.append("%d tokens: the second reply starts with another token" % total)
            k, c = kld(probs(g0), probs(g1))
            same = card.said(g0) == card.said(g1)
            notes.append("%5d tokens: reused %d (off: %d), read in %.0f ms (off: %.0f ms); second reply %s, KLD %.2e over %d tokens" % (
                total, kept, g0["timings"]["cache_n"], g1["timings"]["prompt_ms"], g0["timings"]["prompt_ms"], "the same" if same else "differs", k, c))
    except (card.Stall, RuntimeError) as e:
        bad.append(str(e))
    return card.finish(out, bad, [], notes, {"build": build.identity(), "model": str(model), "runs": runs})


if __name__ == "__main__":
    sys.exit(main())
