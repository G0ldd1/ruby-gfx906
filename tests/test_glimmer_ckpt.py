#!/usr/bin/env python3
"""Muse Glimmer 1.5 in g9-server: prefix reuse, checkpoints past the sliding window, chat resume, against fresh reads.

  test_glimmer_ckpt.py g9-server MODEL.gguf DFLASH.gguf --out DIR [--port P] [--mode state1 | state2 | fresh:NAME | compare] [--text FILE]

--mode state1, state2: one server with --sys-checkpoint --edit-checkpoint --chat-resume; half of the scenario below; every reply (its text and,
in a second request where the state allows it, the logprobs of its tokens as printed) goes to DIR/state1.json.
--mode fresh:NAME: a new server without checkpoints, that one request only, to DIR/fresh-NAME.json: the reference. A run each,
so that the cards of a bench machine cool in between.
--mode compare: DIR/state1.json and state2.json against every DIR/fresh-*.json; exit 1 if one differs.

state1: a (system prompt S + message, past the window) -> long (a, its reply, another message) -> again (= a: a rewind below
min_rewind(): the checkpoint at its end) -> edit (a with its last words changed: the checkpoint before the end)
state2: a -> newchat (S + another message: the checkpoint where S ends) -> mid (S changed past its middle: inside a read pass) ->
other (another system prompt: only the template's first tokens shared) -> other_again (= other) -> resume (= a: from the archive).

The prompts are short for the sake of the cards' temperature; run it with G9_PCHUNK=256 (a ring of 2303 rows), so that they still
reach past it. Every restore the scenario is there for is checked too (tokens reused).
"""
import argparse, json, os, subprocess, sys, time, urllib.request


PARTS = {"state1": ["a", "long", "again", "edit"], "state2": ["a", "newchat", "mid", "other", "other_again", "resume"]}


def scenario(text, reply=""):
    S = "You are a careful technical assistant. Reference notes follow.\n" + text[:2600]
    S2 = "Answer in one sentence. Notes:\n" + text[40000:40600]
    U = "Read this document:\n" + text[4000:9900] + "\n\nWhat is the document about? Name two details."
    r = {
        "a": [("system", S), ("user", U)],
        "edit": [("system", S), ("user", U[:-19] + " Name three details, briefly.")],
        "newchat": [("system", S), ("user", "List the topics of the reference notes. " + text[60000:60800])],
        "other": [("system", S2), ("user", "Summarise: " + text[70000:71500])],
    }
    r["long"] = r["a"] + [("assistant", reply), ("user", "And this one:\n" + text[20000:21500] + "\n\nCompare both.")]
    r["mid"] = [("system", S[:1700] + " And that is all of them."), ("user", "List the topics of the reference notes. " + text[60000:60800])]
    r["again"] = r["resume"] = r["a"]
    r["other_again"] = r["other"]
    return {k: [{"role": a, "content": c} for a, c in v] for k, v in r.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("server"); ap.add_argument("model"); ap.add_argument("dflash")
    ap.add_argument("--out", required=True); ap.add_argument("--port", type=int, default=18231)
    ap.add_argument("--mode", default="state1"); ap.add_argument("--text"); ap.add_argument("-n", type=int, default=12)
    a = ap.parse_args()
    if a.mode == "compare":
        st, bad = {}, 0
        for m in PARTS: st.update({k: v for k, v in json.load(open(f"{a.out}/{m}.json")).items() if k not in st})
        for name in ("a", "edit", "newchat", "mid", "other"):
            fr = json.load(open(f"{a.out}/fresh-{name}.json"))
            for k in [name] + {"a": ["again", "resume"], "other": ["other_again"]}.get(name, []):
                for kind in ("logprobs", "greedy", "seeded"):
                    if kind not in fr or kind not in st[k]: continue
                    x, y = st[k][kind], fr[kind]
                    same = x["reply"] == y["reply"]
                    bad += not same
                    print(f"  {'ok  ' if same else 'FAIL'} {k:8s} {kind:8s} = fresh read of {name}: {x['n']} tokens; reused {x['cache_n']} of {x['prompt']}, "
                          f"prompt {x['prompt_ms']:.0f} ms against {y['prompt_ms']:.0f} ms fresh")
        for k in ("again", "edit", "newchat", "mid", "other_again", "resume"):
            ok = st[k]["logprobs"]["cache_n"] > 0
            bad += not ok
            print(f"  {'ok  ' if ok else 'FAIL'} {k}: {st[k]['logprobs']['cache_n']} tokens not read again")
        print("FAILED" if bad else "PASSED", f"({bad} differ)")
        return 1 if bad else 0
    base = f"http://127.0.0.1:{a.port}"
    args = [a.server, a.model, "--dflash-file", a.dflash, "--port", str(a.port), "--ctx", "16384"]
    env = dict(os.environ)
    if a.mode in PARTS: args += ["--sys-checkpoint", "--edit-checkpoint", "--chat-resume", "6000"]
    else: args += ["--sys-checkpoint", "--edit-checkpoint"]   # the same cuts, so the same chunks: nothing to restore in a first request
    p = subprocess.Popen(args, env=env)
    try:
        for _ in range(240):
            if p.poll() is not None: print("the server ended"); return 1
            try: urllib.request.urlopen(base + "/health", timeout=2); break
            except OSError: time.sleep(0.5)

        def ask(msgs, kind):
            b = {"messages": msgs, "max_tokens": a.n, "temperature": 0}
            if kind == "logprobs": b.update(logprobs=True, top_logprobs=4)
            if kind == "seeded": b.update(temperature=0.8, seed=11, top_k=40)
            t0 = time.time()
            r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
            c, t = r["choices"][0], r["timings"]
            print(f"  {kind}: reused {t['cache_n']} of {r['usage']['prompt_tokens']}, prompt {t['prompt_ms']:.0f} ms, {time.time() - t0:.2f} s", flush=True)
            return {"reply": [c["message"], c.get("logprobs")], "n": r["usage"]["completion_tokens"], "cache_n": t["cache_n"],
                    "prompt": r["usage"]["prompt_tokens"], "prompt_ms": t["prompt_ms"]}

        text, res = open(a.text, encoding="utf-8", errors="replace").read(), {}
        os.makedirs(a.out, exist_ok=True)
        if a.mode in PARTS:
            sc = scenario(text)
            for name in PARTS[a.mode]:
                print(name, flush=True)
                res[name] = {"logprobs": ask(sc[name], "logprobs")}
                if name == "a": sc = scenario(text, res["a"]["logprobs"]["reply"][0].get("content") or "It is about a program.")
                if name == "again":   # the state is at the prompt's end again: drafts on, greedy and seeded
                    res[name]["greedy"] = ask(sc[name], "greedy")
                    res[name]["seeded"] = ask(sc[name], "seeded")
            json.dump(res, open(f"{a.out}/{a.mode}.json", "w"))
        else:
            name = a.mode.split(":")[1]
            res = {k: ask(scenario(text)[name], k) for k in (["logprobs"] if name != "a" else ["logprobs", "greedy", "seeded"])}
            json.dump(res, open(f"{a.out}/fresh-{name}.json", "w"))
    finally:
        p.terminate()
        try: p.wait(20)
        except subprocess.TimeoutExpired: p.kill()
    return 0


if __name__ == "__main__": sys.exit(main())
