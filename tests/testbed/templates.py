#!/usr/bin/env python3
"""--chat-template-file, --chat-template and --chat-template-kwargs (PR 95) on the CPU test server. No GPU. A few seconds."""
import json, secrets, subprocess, sys, tempfile
from pathlib import Path
from harness import Server

T = "TEMPLATE-MARK note={{ note|default('none') }}\n{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
bad = 0


def check(name, ok, seen=""):
    global bad
    bad += not ok
    print(("PASS  " if ok else "FAIL  ") + name + ("" if ok else ": %r" % (seen,)), flush=True)


def ask(s, **extra):
    """one chat request: its status and the prompt the model saw"""
    k = "K" + secrets.token_hex(6)
    s.engine.say(k, "Fine.")
    st, body = s.raw("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": k}], "max_tokens": 16, **extra})[:2]
    log = s.engine.log(k)
    return st, (log[0]["prompt"] if log else str(body)[:300])


def server(*args, env=None):
    return Server(slots=2, args=args, env=env)


with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "t.jinja"; f.write_text(T)
    s = server()
    try:
        st, own = ask(s); check("no option: the model's own template", st == 200 and "TEMPLATE-MARK" not in own, own)
        st, p = ask(s, chat_template_kwargs=None); check("template settings null: as if not given", st == 200, (st, p))
        st, p = ask(s, chat_template_kwargs=[1]); check("template settings not an object: 400", st == 400, (st, p))
    finally: s.stop()
    s = server("--chat-template-file", str(f), "--chat-template-kwargs", '{"note": "server"}')
    try:
        st, p = ask(s); check("a file, with the server's setting", st == 200 and "TEMPLATE-MARK note=server" in p, (st, p))
        st, p = ask(s, chat_template_kwargs={"note": "request"}); check("the request's setting wins", st == 200 and "note=request" in p, (st, p))
    finally: s.stop()
    s = server(env={"G9_CHAT_TEMPLATE": T})
    try: st, p = ask(s); check("inline, from the environment", st == 200 and "TEMPLATE-MARK note=none" in p, (st, p))
    finally: s.stop()
    s = server("--chat-template-kwargs", '{"reasoning_effort": "high"}')
    try:
        st, on = ask(s); check("the server's effort turns thinking on", st == 200, (st, on))
        st, off = ask(s, chat_template_kwargs={"enable_thinking": False}); check("a request may still turn thinking off", st == 200 and off[-40:] != on[-40:], (st, off))
        st, p = ask(s, enable_thinking=False); check("the same with the plain field", st == 200, (st, p))
        st, p = ask(s, enable_thinking=False, reasoning_effort="high"); check("a request that contradicts itself: 400", st == 400, (st, p))
    finally: s.stop()
    for name, args in (("a missing file", ("--chat-template-file", d + "/none.jinja")), ("settings that are no JSON", ("--chat-template-kwargs", "{x")), ("settings that are a list", ("--chat-template-kwargs", "[1]")),
                       ("enable_thinking as text", ("--chat-template-kwargs", '{"enable_thinking": "yes"}'))):
        try: server(*args).stop(); check(name + " stops the start", False, "it started")
        except SystemExit as e: check(name + " stops the start", "stopped at start" in str(e), str(e)[:300])
GL = "/mnt/models/glimmer/Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
if Path(GL).is_file():   # Glimmer has a renderer of its own: the server's settings hold there too
    def prompts(args, *asks):
        s = Server(model=GL, slots=2, args=args)
        try: return [ask(s, **a) for a in asks]
        finally: s.stop()
    (_, plain), (_, off), (_, high), (st, _) = prompts((), {}, {"enable_thinking": False}, {"reasoning_effort": "high"}, {"chat_template_kwargs": [1]})
    check("Glimmer: template settings not an object: 400", st == 400, st)
    (_, a), (_, b) = prompts(("--chat-template-kwargs", '{"enable_thinking": false}'), {}, {"enable_thinking": True})
    check("Glimmer: the server turns thinking off", len(a) == len(off) and len(a) != len(plain), a[-200:]); check("Glimmer: a request turns it on again", len(b) == len(plain), b[-200:])
    (_, a), (_, b), (_, c) = prompts(("--chat-template-kwargs", '{"reasoning_effort": "high"}'), {}, {"enable_thinking": False}, {"reasoning_effort": "low"})
    check("Glimmer: the server's effort", a.count("strength: 256") == 1 == high.count("strength: 256"), a[:300]); check("Glimmer: thinking off beats the server's effort", len(b) == len(off), b[-200:]); check("Glimmer: a request's effort wins", "strength: 8." in c, c[:300])
else: print("SKIP  Glimmer's settings: no Glimmer file here")
print("OK" if not bad else "FAILED: %d" % bad)
sys.exit(bool(bad))
