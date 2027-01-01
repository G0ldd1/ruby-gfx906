"""sampler.py PORT NAME: request sampling fields against a g9-server (layer C). Exact checks at temperature 0.
Prints one line a check: PASS|FAIL C.NAME.sampler.check detail.
- penalties: presence_penalty changes a greedy reply that repeats words; omitted or zero penalties change nothing;
  out-of-range values are a 400; Ollama options take them.
- reasoning_effort (Qwen templates; Inkling has its own levels, checked in contract.py): every OpenAI value maps to a
  level the template takes (thinking on, or off for none), an unknown value or a conflicting enable_thinking is a 400."""
import json, sys, urllib.request, urllib.error
port, name = sys.argv[1], sys.argv[2]
B = "http://127.0.0.1:%s" % port

def say(ok, check, detail=""):
    print(("PASS" if ok else "FAIL"), f"C.{name}.sampler.{check}", str(detail).replace("\n", "\n")[:160], flush=True)

def post(path, body):
    r = urllib.request.Request(B + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=900) as f: return f.status, json.load(f)
    except urllib.error.HTTPError as e:
        try: return e.code, json.loads(e.read() or b"{}")
        except Exception: return e.code, {}
    except Exception as e: return 0, {"error": repr(e)}

REP = "List the word apple twenty times, separated by spaces, then the word done."
PRES = "Write a paragraph about the sea, its colours and its sounds."   # presence hits every word used once: free text
def chat(extra, msg=REP, n=80, think=False):
    b = {"messages": [{"role": "user", "content": msg}], "max_tokens": n, "temperature": 0}
    if think is not None: b["chat_template_kwargs"] = {"enable_thinking": think}
    b.update(extra)
    st, j = post("/v1/chat/completions", b)
    if st != 200: return st, None, None
    m = j["choices"][0]["message"]
    return st, m.get("content") or "", m.get("reasoning_content") or ""

def run(check, f):
    try: f()
    except Exception as e: say(False, check, "raised %r" % e)

def gen(extra, msg=REP, n=80):
    """the whole generated text (reply and reasoning): Inkling cannot switch thinking off, so with 80 tokens its reply
    can be empty and only the reasoning shows what the sampler did"""
    st, c, r = chat(extra, msg=msg, n=n)
    return st, (None if st != 200 else c + "\n--reasoning--\n" + r)

def ollama(opts):
    st, j = post("/api/chat", {"model": "m", "stream": False, "think": False, "messages": [{"role": "user", "content": REP}],
                               "options": dict({"temperature": 0, "num_predict": 80}, **opts)})
    m = (j.get("message") or {}) if st == 200 else {}
    return st, (None if st != 200 else (m.get("content") or "") + "\n--thinking--\n" + (m.get("thinking") or ""))

def penalties():
    st, base = gen({})
    say(st == 200 and bool(base and base.strip("\n-reasoning")), "base", "status %s%s" % (st, "" if base and base.strip("\n-reasoning") else ", empty reply and reasoning"))
    if st != 200: return
    st, t = gen({"presence_penalty": 0, "frequency_penalty": 0, "repeat_penalty": 1})
    say(st == 200 and t == base, "neutral-same", "status %s, %s" % (st, "same text" if t == base else "text differs: %r" % t))
    st, pb = gen({}, msg=PRES)
    st, t = gen({"presence_penalty": 2}, msg=PRES)
    say(st == 200 and t != pb, "presence-applies", "status %s, %s" % (st, "text differs" if t != pb else "same text as without it"))
    st, t = gen({"frequency_penalty": 1.5})
    say(st == 200 and t != base, "frequency-applies", "status %s, %s" % (st, "text differs" if t != base else "same text as without it"))
    st, t = gen({"repeat_penalty": 2.0, "repeat_last_n": -1})   # Agnes is sure enough to keep its reply at 1.5
    say(st == 200 and t != base, "repeat-applies", "status %s, %s" % (st, "text differs" if t != base else "same text as without it"))
    st, t2 = gen({"repeat_penalty": 2.0, "repeat_last_n": -1})
    say(st == 200 and t2 == t, "repeat-deterministic", "same text twice" if t2 == t else "differs between two identical requests")
    for bad, v in (("presence_penalty", 3), ("frequency_penalty", -2.5), ("repeat_penalty", 0)):
        st, _, _ = chat({bad: v}, n=4)
        say(st == 400, "bad-%s" % bad, "status %s for %s=%s" % (st, bad, v))
    st0, o0 = ollama({}); st, ot = ollama({"frequency_penalty": 1.5})
    say(st0 == 200 and st == 200 and ot != o0, "ollama-options", "status %s, %s" % (st, "applied" if ot != o0 else "same text as without it"))

def effort():
    Q = "What is 17 * 23? Answer with the number."
    for e in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        st, c, r = chat({"reasoning_effort": e}, msg=Q, n=48, think=None)
        want = e != "none"
        say(st == 200 and (len(r) > 0) == want, "effort-%s" % e, "status %s, reasoning %s (want %s)" % (st, "yes" if r else "no", "yes" if want else "no"))
    st, _, r = chat({"reasoning_effort": 0}, msg=Q, n=64, think=None)
    say(st == 200 and not r, "effort-number-0", "status %s, reasoning %s (want no)" % (st, "yes" if r else "no"))
    st, _, r = chat({"reasoning_effort": 0.5}, msg=Q, n=64, think=None)
    say(st == 200 and bool(r), "effort-number-0.5", "status %s, reasoning %s (want yes)" % (st, "yes" if r else "no"))
    for v in ("turbo", 3):
        st, _, _ = chat({"reasoning_effort": v}, msg=Q, n=4, think=None)
        say(st == 400, "effort-bad-%s" % v, "status %s" % st)
    st, _, _ = chat({"reasoning_effort": "low"}, msg=Q, n=4, think=False)
    say(st == 400, "effort-conflict-off", "status %s" % st)
    st, _, _ = chat({"reasoning_effort": "none", "enable_thinking": True}, msg=Q, n=4, think=None)
    say(st == 400, "effort-conflict-on", "status %s" % st)
    st, c, r = chat({"reasoning_effort": "high"}, msg=Q, n=48, think=True)
    say(st == 200 and len(r) > 0, "effort-agrees", "status %s, reasoning %s" % (st, "yes" if r else "no"))
    st, j = post("/api/chat", {"model": "m", "stream": False, "think": "medium", "messages": [{"role": "user", "content": Q}],
                               "options": {"temperature": 0, "num_predict": 48}})
    th = (j.get("message") or {}).get("thinking") if st == 200 else ""
    say(st == 200 and bool(th), "ollama-think-medium", "status %s, thinking %s" % (st, "yes" if th else "no"))

run("penalties", penalties)
if not name.startswith("inkling"): run("effort", effort)
